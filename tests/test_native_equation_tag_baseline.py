from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_math_rows import native_bottom_aligned_tag


class NativeEquationTagBaselineTests(unittest.TestCase):
    def source(self, root, defect=None):
        path = root/'source.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            for n in range(3):
                x = 170 if defect == 'staggered' and n == 1 else 120
                y = 100 if defect == 'same_baseline' else 100+20*n
                page.insert_text((x, y), '= 1', fontsize=11)
            label = '(5.8)' if defect == 'wrong_number' else '(4.2)'
            page.insert_text((340, 120 if defect == 'centered' else 100 if defect == 'top' else 140),
                             label, fontsize=7 if defect == 'small_number' else 11)
            if defect == 'duplicate': page.insert_text((400, 140), label, fontsize=11)
            if defect == 'extra': page.insert_text((220, 120), '= 2', fontsize=11)
            if defect == 'script': page.insert_text((180, 106), '= 1', fontsize=7)
            pdf.save(path)
        content = r'\begin{aligned}x&=1\\y&=2\\z&=3\end{aligned}\tag{4.2}'
        atom = dict(id='eq', group='eq', page=0, kind='display_math', role='equation',
                    block_type='equation', extraction_method='native', content=content,
                    length=len(content), bbox=[.1,.1,.9,.25])
        return path, atom

    def test_exact_last_row_number_keeps_every_source_byte(self):
        with tempfile.TemporaryDirectory() as name:
            path, atom = self.source(Path(name)); before = deepcopy(atom)
            result = native_bottom_aligned_tag(atom, atom['content'], path)
            self.assertIsNotNone(result)
            self.assertEqual(result['content'].replace(r'\begin{aligned}[b]', r'\begin{aligned}'),
                             atom['content'])
            self.assertEqual(result['native_tag_baseline'], result['native_relation_baselines'][-1][1])
            self.assertEqual(atom, before)

    def test_ambiguous_geometry_and_nonfinal_numbers_abstain(self):
        for defect in ('staggered', 'same_baseline', 'centered', 'top', 'wrong_number',
                       'small_number', 'duplicate', 'extra'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name), defect)
                self.assertIsNone(native_bottom_aligned_tag(atom, atom['content'], path))

    def test_edits_scans_nested_and_unbalanced_displays_abstain(self):
        for defect in ('edited', 'scan', 'missing', 'recovery', 'unbalanced', 'nested',
                       'multiple_tags', 'existing_position', 'row_spacing', 'comment'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name)); content = atom['content']
                if defect == 'edited': content += ' '
                if defect == 'scan': atom['extraction_method'] = 'ocr'
                if defect == 'missing': path.unlink()
                if defect == 'recovery': atom['recovery_issue'] = 'unreviewed'
                changes = dict(unbalanced=content.replace('x&=1', 'x&={1'),
                    nested=content.replace('x&=1', r'x&=\begin{matrix}1\end{matrix}'),
                    multiple_tags=content+r'\tag{5}',
                    existing_position=content.replace('{aligned}', '{aligned}[t]', 1),
                    row_spacing=content.replace(r'\\y', r'\\[2pt]y'),
                    comment=content.replace('x&=1', 'x&=1%'))
                if defect in changes: atom['content'] = content = changes[defect]
                self.assertIsNone(native_bottom_aligned_tag(atom, content, path))

    def array_content(self):
        return (r'\begin{array}{r c l}x&=&1\\&=&\left[\begin{array}{c}1\\2\end{array}\right]'
                r'\\&=&\left[\begin{array}{c}3\\4\end{array}\right]\end{array}\tag{4.2}')

    def test_outer_array_rows_exclude_inner_matrix_breaks(self):
        with tempfile.TemporaryDirectory() as name:
            path, atom = self.source(Path(name)); atom['content'] = self.array_content()
            result = native_bottom_aligned_tag(atom, atom['content'], path)
            self.assertIsNotNone(result)
            self.assertEqual(len(result['native_relation_baselines']), 3)
            self.assertEqual(result['environment'], 'array')
            self.assertEqual(result['content'].replace(r'\begin{array}[b]', r'\begin{array}', 1),
                             atom['content'])
            for bad in [atom['content'].replace('{r c l}', '{l l l}', 1),
                        atom['content'].replace('{c}1', '{cc}1&2'),
                        atom['content'].replace('{c}1', '{c}1=2'),
                        atom['content'].replace(r'\end{array}\right]', r'\end{matrix}\right]', 1),
                        atom['content'].replace(r'\\&=&', r'\\[2pt]&=&', 1),
                        atom['content'].replace(r'\begin{array}{c}', r'\begin{matrix}', 1)]:
                atom['content'] = bad
                self.assertIsNone(native_bottom_aligned_tag(atom, bad, path), bad)

    def test_reviewed_ocr_still_requires_live_exact_tag_and_rows(self):
        for defect in (None, 'wrong_number', 'extra', 'centered'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name), defect)
                atom['extraction_method'] = 'ocr'
                self.assertIsNone(native_bottom_aligned_tag(atom, atom['content'], path))
                result = native_bottom_aligned_tag(atom, atom['content'], path, reviewed=True)
                self.assertEqual(result is not None, defect is None)
                if defect is None:
                    with pymupdf.open() as pdf:
                        pdf.new_page(width=500, height=700); pdf.save(Path(name)/'blank.pdf')
                    self.assertIsNone(native_bottom_aligned_tag(atom, atom['content'],
                                                               Path(name)/'blank.pdf', reviewed=True))

    def test_aligned_subscript_equality_is_not_an_outer_relation(self):
        with tempfile.TemporaryDirectory() as name:
            path, atom = self.source(Path(name), 'script')
            atom['content'] = atom['content'].replace('x&=1', r'x&=\sum_{i=1}^{3}i')
            result = native_bottom_aligned_tag(atom, atom['content'], path)
            self.assertIsNotNone(result)
            self.assertEqual(len(result['native_relation_baselines']), 3)

    def test_compiled_number_shares_last_relation_baseline(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path, atom = self.source(root)
            index = SourceIndex(dict(atoms=[atom], source_pdf=str(path), source_page_count=1))
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[]),
                                  [], [], dict(title='Number baseline', author=''),
                                  load_config(), root/'latex', sample_mode=True)
            result = compile_project(root/'latex', {t:executable(t) for t in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                spans = [s for b in pdf[0].get_text('dict')['blocks']
                         for line in b.get('lines', []) for s in line['spans']]
                equals = [s for s in spans if s['text'].strip() == '=']
                number = [s for s in spans if '(4.2)' in s['text']]
                self.assertEqual(len(equals), 3)
                self.assertEqual(len(number), 1)
                self.assertLess(abs(number[0]['origin'][1]-equals[-1]['origin'][1]), .5)
                self.assertIn('source-eq', pdf.resolve_names())

    def test_only_number_moves_and_prose_stays_put_even_when_formula_is_resized(self):
        for layout in ('aligned', 'wide', 'array'):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as name:
                root = Path(name); path, atom = self.source(root)
                if layout == 'wide':
                    atom['content'] = atom['content'].replace('x&=1', 'x&=' + '+'.join(['x']*90))
                elif layout == 'array':
                    atom['content'] = self.array_content()
                atom['length'] = len(atom['content'])
                def prose(identifier, text, box):
                    return dict(id=identifier, group=identifier, page=0, kind='text',
                                role='text', block_type='text', extraction_method='native',
                                content=text, length=len(text), bbox=box)
                index = SourceIndex(dict(atoms=[
                    prose('intro', 'Before the equation.', [.1,.02,.9,.06]), atom,
                    prose('after', 'Following paragraph.', [.1,.3,.9,.34])],
                    source_pdf=str(path), source_page_count=1))
                decisions = dict(corrections=[], joins=[], exclusions=[], bold_spans=[])
                for enabled in (False, True):
                    directory = root/('after' if enabled else 'before')
                    arguments = (index, decisions, [], [], dict(title='Tag position', author=''),
                                 load_config(), directory)
                    if enabled:
                        write_project(*arguments, sample_mode=True)
                    else:
                        with patch('book_pipeline.publishing.native_math_rows.native_bottom_aligned_tag',
                                   return_value=None):
                            write_project(*arguments, sample_mode=True)
                    result = compile_project(directory, {t:executable(t) for t in ('xelatex', 'latexmk')})
                    self.assertTrue(result['success'], result['log_tail'])
                    self.assertEqual(result['warnings'], [])
                with pymupdf.open(root/'before/main.pdf') as before, pymupdf.open(root/'after/main.pdf') as after:
                    self.assertEqual(len(before), len(after))
                    for old, new in zip(before, after):
                        words = lambda p:[w[:5] for w in p.get_text('words') if w[4] != '(4.2)']
                        old_words, new_words = words(old), words(new)
                        self.assertEqual([w[4] for w in old_words], [w[4] for w in new_words])
                        for a, b in zip(old_words, new_words):
                            for x, y in zip(a[:4], b[:4]):
                                # PDF transform serialization can round a
                                # resized glyph by a few ten-thousandths pt.
                                self.assertAlmostEqual(x, y, delta=.01)
                    old_number = before[0].search_for('(4.2)')[0]
                    new_number = after[0].search_for('(4.2)')[0]
                    self.assertGreater(new_number.y0, old_number.y0 + 1)
                    if layout == 'array':
                        spans = [s for b in after[0].get_text('dict')['blocks']
                                 for line in b.get('lines', []) for s in line['spans']]
                        equals = [s for s in spans if s['text'].strip() == '=']
                        number = next(s for s in spans if '(4.2)' in s['text'])
                        self.assertEqual(len(equals), 3)
                        self.assertLess(abs(number['origin'][1]-equals[-1]['origin'][1]), .5)


if __name__ == '__main__':
    unittest.main()
