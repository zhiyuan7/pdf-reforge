from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.structure.recognized_headings import recognized_heading_registry


class NativeHeadingLevelTests(unittest.TestCase):
    def source(self, root, *, second_size=12, candidate_size=12,
               candidate_font='hebo', next_chapter=False, broad=False):
        path = root/'original.pdf'
        specs = [('Chapter 4 Models', 18, 'hebo'), ('4.1 First topic', 12, 'hebo'),
                 ('4.2 Second topic', second_size, 'hebo')]
        if next_chapter:
            specs.append(('Chapter 5 Different models', 18, 'hebo'))
        specs.append(('Further reading', candidate_size, candidate_font))
        atoms = []
        with pymupdf.open() as pdf:
            for n, (text, size, font) in enumerate(specs):
                p = pdf.new_page(width=500, height=700)
                p.insert_text((70, 180), text, fontsize=size, fontname=font)
                spans = [s for b in p.get_text('dict')['blocks'] for l in b['lines'] for s in l['spans']]
                b = spans[0]['bbox']
                box = [v/(500 if k%2==0 else 700) for k,v in enumerate(b)]
                if broad and n == len(specs)-1:
                    p.insert_text((70, 196), 'Ordinary prose must remain ordinary.', fontsize=10)
                    box[3] = .3
                atoms.append(dict(id=str(n), group=str(n), page=n, kind='text', role='paragraph_title',
                    block_type='paragraph_title', content=text, length=len(text), bbox=box))
            pdf.save(path)
        # The translated label need not resemble the native English heading.
        atoms[-1].update(content='补充阅读', length=4)
        return SourceIndex(dict(source_pdf=str(path), atoms=atoms))

    def test_unnumbered_peer_uses_numbered_section_depth_from_native_style(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name)); before = deepcopy(index.source)
            rows = recognized_heading_registry(index, running_headers=[])
            self.assertEqual([r['heading_level'] for r in rows], [1, 2, 2, 2])
            self.assertEqual(rows[-1]['kind'], 'section')
            self.assertEqual(len(rows[-1]['native_level_evidence']['witnesses']), 2)
            self.assertEqual(index.source, before)

    def test_ambiguous_style_missing_peers_and_broad_boxes_abstain(self):
        for options in [dict(second_size=11), dict(candidate_size=11),
                        dict(candidate_font='heit'), dict(next_chapter=True), dict(broad=True)]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as name:
                rows = recognized_heading_registry(self.source(Path(name), **options), running_headers=[])
                self.assertEqual(rows[-1]['heading_level'], 3)
                self.assertNotIn('native_level_evidence', rows[-1])

    def test_missing_or_scanned_pdf_cannot_establish_hierarchy(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name)); path = Path(index.source['source_pdf'])
            path.unlink()
            self.assertEqual(recognized_heading_registry(index, running_headers=[])[-1]['heading_level'], 3)
            with pymupdf.open() as pdf:
                for _ in index.atoms:
                    pdf.new_page(width=500, height=700)
                pdf.save(path)
            self.assertEqual(recognized_heading_registry(index, running_headers=[])[-1]['heading_level'], 3)

    def test_same_native_style_at_multiple_numbered_depths_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name))
            index.atoms[2].update(content='4.2.1 Nested topic', length=18)
            rows = recognized_heading_registry(SourceIndex(index.source), running_headers=[])
            self.assertEqual([r['heading_level'] for r in rows], [1, 2, 3, 3])
            self.assertNotIn('native_level_evidence', rows[-1])
