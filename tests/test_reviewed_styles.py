from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from book_pipeline.config import fingerprint
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import Renderer
from book_pipeline.publishing.reviewed_styles import validate_reviewed_styles, apply_reviewed_styles


class ReviewedStyleTests(unittest.TestCase):
    def test_plain_colored_term_keeps_serif_font_and_only_the_reviewed_occurrence(self):
        import pymupdf
        from book_pipeline.config import load_config, executable
        from book_pipeline.publishing.latex import write_project
        from book_pipeline.publishing.compiler import compile_project
        text='使用置换矩阵混合变量，置换矩阵随后冻结。'
        index=SourceIndex(dict(atoms=[dict(id='a',group='g',page=0,kind='text',
            role='text',block_type='text',content=text,length=len(text))],source_page_count=1))
        review=dict(source_sha256=fingerprint(index.source),evidence='original colored regular term',
            runs=[dict(atom='a',quote='置换矩阵',occurrence=0,bold=False,italic=False,color='3E7C94')])
        before=deepcopy(index.source);styles=validate_reviewed_styles(index,review)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                source_styles=styles),[],[],dict(title='原色术语',author=''),load_config(),root,sample_mode=True)
            result=compile_project(root,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'main.pdf') as pdf:
                spans=[s for b in pdf[0].get_text('dict')['blocks'] for line in b.get('lines',[]) for s in line['spans']]
                blue,=[s for s in spans if s['color']==0x3E7C94]
                self.assertEqual(blue['text'],'置换矩阵')
                self.assertIn('NotoSerifCJK',blue['font']);self.assertFalse(blue['flags'] & (2|16))
                self.assertTrue(any(s['color']==0 and '置换矩阵' in s['text'] for s in spans))
                self.assertIn(text,''.join(pdf[0].get_text().split()))
        self.assertEqual(index.source,before)
        conflict=deepcopy(review)
        conflict['runs'].append(dict(conflict['runs'][0],bold=True))
        with self.assertRaisesRegex(ValueError,'unambiguous'):
            validate_reviewed_styles(index,conflict)

    def test_reviewed_color_is_exact_bounded_and_rejects_conflicting_ink(self):
        index, review = self.translated_term_review()
        review['runs'][0]['color'] = '3e7c94'
        styles = validate_reviewed_styles(index, review)
        self.assertEqual(styles['a'][0]['color'], '3E7C94')
        with tempfile.TemporaryDirectory() as name:
            renderer = Renderer(index, dict(corrections=[], joins=[], exclusions=[],
                bold_spans=[], source_styles=styles), [], [], Path(name))
            tex = ''.join(renderer.render())
        self.assertIn(r'\color[HTML]{3E7C94}', tex)
        self.assertEqual(index.atoms[0]['content'], '生成模型或GM是一种模型。')
        for color in ['red', '12345', r'000000}\input{x}', None]:
            bad = deepcopy(review); bad['runs'][0]['color'] = color
            with self.assertRaisesRegex(ValueError, 'hexadecimal'):
                validate_reviewed_styles(index, bad)
        bad = deepcopy(review)
        bad['runs'].append(dict(bad['runs'][0], quote='模型', color='FFFFFF'))
        with self.assertRaisesRegex(ValueError, 'unambiguous'):
            validate_reviewed_styles(index, bad)

    def test_visual_review_replaces_false_bold_only_inside_exact_reviewed_quote(self):
        text='Humidity and Wind are attributes.'
        auto=[dict(start=0,end=len(text),quote=text,italic=True,bold=True)]
        review=[dict(start=13,end=17,quote='Wind',italic=True,bold=False,evidence='source.png')]
        before=deepcopy(auto)
        runs=apply_reviewed_styles(text,auto,review)
        self.assertEqual([r['quote'] for r in runs],['Humidity and ','Wind',' are attributes.'])
        self.assertEqual([r['bold'] for r in runs],[True,False,True])
        self.assertEqual(auto,before)
        self.assertEqual(runs[1]['evidence'],'source.png')

    def setUp(self):
        self.index = SourceIndex(dict(atoms=[dict(id='a', group='g', page=0,
            kind='text', role='text', block_type='text', content='例 2.3 设 x 为实数。', length=14)]))
        self.review = dict(source_sha256=fingerprint(self.index.source), evidence='review.md: source crop',
            runs=[dict(atom='a', quote='例 2.3', occurrence=0, bold=True, italic=False)])

    def test_exact_style_keeps_source_and_surrounding_text(self):
        before = deepcopy(self.index.source)
        styles = validate_reviewed_styles(self.index, self.review)
        with tempfile.TemporaryDirectory() as name:
            renderer = Renderer(self.index, dict(corrections=[], joins=[], exclusions=[],
                bold_spans=[], source_styles=styles), [], [], Path(name))
            value = renderer.text_fragment(self.index.atoms[0], 0, 14)
        self.assertIn(r'{\bfseries 例 2.3}', value)
        self.assertTrue(value.endswith(' 设 x 为实数。'))
        self.assertEqual(self.index.source, before)

    def test_stale_source_missing_evidence_math_and_wrong_quotes_fail(self):
        for changes in (dict(source_sha256='stale'), dict(evidence=''), dict(runs=None),
                        dict(runs=[dict(self.review['runs'][0], quote='例 2.4')]),
                        dict(runs=[dict(self.review['runs'][0], atom='missing')])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_reviewed_styles(self.index, {**self.review, **changes})
        self.index.atoms[0]['kind'] = 'math'
        self.review['source_sha256'] = fingerprint(self.index.source)
        with self.assertRaises(ValueError):
            validate_reviewed_styles(self.index, self.review)

    def test_text_edits_must_not_overlap_style(self):
        row = dict(atom='a', start_offset=2, end_offset=3)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            validate_reviewed_styles(self.index, self.review, [row])
        self.assertTrue(validate_reviewed_styles(self.index, self.review,
            [dict(row, start_offset=7, end_offset=8)]))

    def translated_term_review(self):
        text = '生成模型或GM是一种模型。'
        index = SourceIndex(dict(atoms=[dict(self.index.atoms[0], content=text, length=len(text))],
                                 source_page_count=1))
        review = dict(source_sha256=fingerprint(index.source), evidence='reviewed original italic definition',
            runs=[dict(atom='a', quote='生成模型', occurrence=0, italic=False, bold=False,
                       cjk_family='calligraphic'),
                  dict(atom='a', quote='GM', occurrence=0, italic=True, bold=False)])
        return index, review

    def test_reviewed_translation_uses_chinese_emphasis_and_latin_italics(self):
        import pymupdf
        from book_pipeline.config import load_config, executable
        from book_pipeline.publishing.latex import write_project
        from book_pipeline.publishing.compiler import compile_project
        index, review = self.translated_term_review()
        before = deepcopy(index.source)
        styles = validate_reviewed_styles(index, review)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                source_styles=styles), [], [], dict(title='Emphasis', author=''),
                load_config(), root, sample_mode=True)
            result = compile_project(root, {t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            with pymupdf.open(root/'main.pdf') as pdf:
                spans = [s for b in pdf[0].get_text('dict')['blocks'] for l in b.get('lines', [])
                         for s in l['spans']]
                self.assertIn('FandolKai', next(s for s in spans if '生成模型' in s['text'])['font'])
                self.assertTrue(next(s for s in spans if 'GM' in s['text'])['flags'] & 2)
                ordinary = next(s for s in spans if '是一种模型' in s['text'])
                self.assertIn('NotoSerifCJK', ordinary['font'])
                self.assertFalse(ordinary['flags'] & 2)
                self.assertIn(index.atoms[0]['content'], ''.join(pdf[0].get_text().split()))
        self.assertEqual(index.source, before)

    def test_chinese_family_requires_bound_review_and_rejects_conflicts(self):
        from book_pipeline.publishing.raster_styles import style_ranges
        index, review = self.translated_term_review()
        items = [dict(atom='a', text=index.atoms[0]['content'])]
        with self.assertRaisesRegex(ValueError, 'reviewed Chinese'):
            style_ranges(dict(runs=review['runs'], uncertain_atoms=[]), items)
        for change in [dict(quote='GM'), dict(quote='生成模型或GM'), dict(italic=True),
                       dict(cjk_family='serif'), dict(cjk_family='sans')]:
            bad = deepcopy(review); bad['runs'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_reviewed_styles(index, bad)
        bad = deepcopy(review)
        bad['runs'].append(dict(bad['runs'][0], quote='模型', cjk_family='sans', bold=True))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            validate_reviewed_styles(index, bad)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            validate_reviewed_styles(index, review, [dict(atom='a', start_offset=0, end_offset=2)])
        review['source_sha256'] = 'stale'
        with self.assertRaisesRegex(ValueError, 'do not match'):
            validate_reviewed_styles(index, review)

    def test_nested_emphasis_preserves_the_word_boundary_after_bold(self):
        import pymupdf
        from book_pipeline.config import load_config, executable
        from book_pipeline.publishing.latex import write_project
        from book_pipeline.publishing.compiler import compile_project
        text = 'The key term if it is valid.'
        atom = dict(self.index.atoms[0], content=text, length=len(text))
        index = SourceIndex(dict(atoms=[atom], source_page_count=1))
        review = dict(source_sha256=fingerprint(index.source), evidence='synthetic-font-review',
            runs=[dict(atom='a', quote=text, occurrence=0, italic=True, bold=False),
                  dict(atom='a', quote='key term', occurrence=0, italic=True, bold=True)])
        styles = validate_reviewed_styles(index, review)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                source_styles=styles), [], [], dict(title='Nested emphasis', author=''),
                load_config(), root, sample_mode=True)
            compiled = compile_project(root, {t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(compiled['success'], compiled['log_tail'])
            with pymupdf.open(root/'main.pdf') as pdf:
                self.assertTrue(pdf[0].search_for('term if it'))
                self.assertNotIn('termif', pdf[0].get_text())
