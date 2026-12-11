"""Saved link labels survive roundtrips and become real, layout-neutral PDF links."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from book_pipeline.config import digest, fingerprint, load_config, read, save, executable
from book_pipeline.ingestion.source import SourceIndex, load_source, materialize_source, source_hyperlinks
from book_pipeline.publishing.external_links import external_url, external_link_tex
from book_pipeline.publishing.latex import Renderer, write_project
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.reviewed_styles import validate_reviewed_styles
from book_pipeline.publishing.text_corrections import validate_corrections


class SourceHyperlinkTests(unittest.TestCase):
    target = 'https://example.org/a_b?q=100%25&label=$x~y#part_2'
    other = 'https://example.org/another'

    def fixture(self, root):
        pdf = root/'source.pdf'; origin = root/'source'; origin.mkdir()
        with pymupdf.open() as document:
            document.new_page(width=500, height=700); document.save(pdf)
        box = [.15, .2, .8, .3]
        link = lambda text, url=self.target: dict(type='hyperlink', url=url, content=text)
        save(origin/'middle_json.json', dict(schema='docvortex.middle', schema_version='2.0',
            pages=[dict(page_idx=0, blocks=[
                dict(index=0, type='text', bbox=box, content=[
                    dict(type='text', content='Read '), link([
                        dict(type='text', content='the notebook', source_text_runs=[
                            dict(start=0, end=3, color=[.2, .4, .6], method='native_span_ink_v1')]),
                        dict(type='equation_inline', content='x_1'), ' and examples']),
                    dict(type='text', content=' before continuing.')]),
                dict(index=1, type='aside_text', bbox=[.01, .4, .13, .5], content=[
                    link([dict(type='text', content='笔记本1.2 扩散编码器', bbox=None)], self.other)]),
                dict(index=2, type='text', bbox=[.15, .55, .8, .6], content=[
                    link('A literal label and a second label.'),
                    dict(type='text', content=' This is ordinary prose.')])])]))
        save(origin/'manifest.json', dict(input_sha256=digest(pdf), mineru_version='fixture'))
        return pdf, origin, SourceIndex(load_source(pdf, origin))

    def test_inheritance_preserves_offsets_roles_geometry_and_review_bindings(self):
        with tempfile.TemporaryDirectory() as name:
            _, origin, index = self.fixture(Path(name))
            before = deepcopy(index.source); stamp = fingerprint(index.source)
            links = source_hyperlinks(index)
            self.assertEqual(len(links), 5)
            self.assertNotIn('p000001-b000000-s0000', links)
            self.assertNotIn('p000001-b000000-s0004', links)
            note = index.atoms[index.ids['p000001-b000001-s0000']]
            self.assertEqual(note['role'], 'aside_text')
            self.assertEqual(note['bbox'], [.01, .4, .13, .5])
            self.assertEqual(links[note['id']], self.other)
            validate_corrections(index, dict(source_sha256=stamp, items=[]))
            validate_reviewed_styles(index, dict(source_sha256=stamp, evidence='source glyphs', runs=[]))
            self.assertEqual(index.source, before)
            self.assertNotIn('source_url', note)
            middle = read(origin/'middle_json.json')
            middle['pages'][0]['blocks'][0]['content'][1]['url'] = self.other
            save(origin/'middle_json.json', middle)
            self.assertEqual(source_hyperlinks(index), {})

    def test_changed_leaves_and_filtered_sources_do_not_borrow_links(self):
        with tempfile.TemporaryDirectory() as name:
            _, _, index = self.fixture(Path(name))
            linked = 'p000001-b000000-s0001'
            subset = SourceIndex({**index.source, 'atoms':[index.atoms[index.ids[linked]]]})
            self.assertEqual(source_hyperlinks(subset), {linked:self.target})
            subset.atoms[0] = dict(subset.atoms[0], content='different label')
            self.assertEqual(source_hyperlinks(subset), {})
            self.assertEqual(source_hyperlinks(SourceIndex(dict(atoms=[]))), {})

    def test_materialization_keeps_nested_links_math_and_captions_twice(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); pdf, origin, index = self.fixture(root)
            # Caption wrappers change semantic ownership, not the link target.
            d = read(origin/'middle_json.json')
            block = d['pages'][0]['blocks'][0]
            block['type'] = 'image'
            block['content'] = [dict(type='image_caption', content=block['content'])]
            save(origin/'middle_json.json', d); index = SourceIndex(load_source(pdf, origin))
            meaning = lambda i: [(a['kind'], a['role'], a['content'], a['bbox'],
                                 source_hyperlinks(i).get(a['id'])) for a in i.atoms]
            before = meaning(index)
            for dest in [root/'saved', root/'saved-again']:
                index = SourceIndex(load_source(pdf, materialize_source(index, dest)))
                self.assertEqual(meaning(index), before)

    def test_formula_corrected_view_keeps_unmodified_link_provenance(self):
        from book_pipeline.ingestion.formula_bands import apply_formula_corrections, METHOD
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); pdf, _, index = self.fixture(root)
            links = source_hyperlinks(index)
            corrected = apply_formula_corrections(index, dict(status='complete', method=METHOD,
                source={k:index.source[k] for k in ('input_sha256', 'mineru_sha256')}, records=[], usage={}))
            self.assertNotEqual(corrected.source['mineru_sha256'], index.source['mineru_sha256'])
            self.assertEqual(source_hyperlinks(corrected), links)
            saved = SourceIndex(load_source(pdf, materialize_source(corrected, root/'corrected')))
            self.assertEqual(source_hyperlinks(saved), links)
            corrected.atoms[corrected.ids[next(iter(links))]]['content'] = 'edited label'
            self.assertEqual(set(source_hyperlinks(corrected)), set(links)-{next(iter(links))})

    def test_only_literal_web_destinations_reach_tex(self):
        for value in [None, {}, 'javascript:alert(1)', 'file:///tmp/x', 'https://',
                      'https://example.org/a\nnext', 'https://example.org:bad/x', 'https://[bad/x']:
            with self.subTest(value=value):self.assertIsNone(external_url(value))
        self.assertEqual(external_url(self.target), self.target)
        self.assertEqual(external_url(r'https://example.org/{x}\input'),
                         'https://example.org/%7Bx%7D%5Cinput')
        self.assertNotIn(r'\input', external_link_tex(external_url(r'https://example.org/{x}\input'), 'Label'))

    def test_internal_reference_and_footnote_targets_are_not_nested(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); _, _, index = self.fixture(root)
            atom = index.atoms[index.ids['p000001-b000002-s0000']]
            ref = dict(atom=atom['id'], start_offset=2, end_offset=15,
                       text=atom['content'][2:15], target='chapter')
            renderer = Renderer(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[]),
                                [], [ref], root/'project')
            renderer.footnote_markers[atom['id']].append(dict(start=22, end=23, tex='FOOTNOTE'))
            value = renderer.text_fragment(atom, 0, atom['length'])
            self.assertIn(r'\BookLink{chapter}{literal label}', value)
            self.assertIn('FOOTNOTE', value)
            self.assertFalse(any(row['start'] < 15 and 2 < row['end']
                                 or row['start'] < 23 and 22 < row['end']
                                 for row in renderer.rendered_external_links))

    def test_compiled_destinations_ink_and_geometry_match_unlinked_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); _, _, index = self.fixture(root)
            snapshots = []; targets = []
            cfg = load_config(); tools = {t:executable(t) for t in ('xelatex', 'latexmk')}
            for linked in [False, True]:
                directory = root/str(linked)
                decisions = dict(corrections=[], joins=[], exclusions=[], bold_spans=[])
                with patch('book_pipeline.ingestion.source.source_hyperlinks',
                           return_value=source_hyperlinks(index) if linked else {}):
                    audit = write_project(index, decisions, [], [], dict(title='链接验证'), cfg,
                                          directory, sample_mode=True)
                result = compile_project(directory, tools)
                self.assertTrue(result['success'], result.get('log_tail'))
                with pymupdf.open(directory/'main.pdf') as pdf:
                    targets.append({link['uri'] for page in pdf for link in page.get_links() if 'uri' in link})
                    snapshots.append([(page.get_text(), page.get_pixmap().samples) for page in pdf])
                self.assertEqual(bool(audit['external_links']), linked)
            self.assertEqual(targets, [set(), {self.target, self.other}])
            self.assertEqual(snapshots[0], snapshots[1])
