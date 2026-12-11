"""Native mathematical Latin glyphs must remain visible to prose review."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_script_review import (
    _tex_latin_counts, native_literal_latin_issues, native_script_issues)


class LiteralLatinMathReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex = executable('xelatex')
        if not tex:
            raise unittest.SkipTest('XeTeX unavailable')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath,bm}
\begin{document}
The dataset $\mathcal{D}$ and test $y$ for $f[x,\mathcal{D}]$.
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=root, check=True, capture_output=True, timeout=90)
        cls.pdf = root/'source.pdf'

    def index(self, text='数据集D和测试y', formula=r'f[x,\mathcal{D}]', role='paragraph'):
        atoms = [dict(id='a', group='g', page=0, kind='text', role=role,
                      content=text, length=len(text), bbox=[.05,.05,.95,.95])]
        if formula:
            atoms.append(dict(id='b', group='g', page=0, kind='math', role=role,
                              content=formula, length=len(formula), bbox=[.05,.05,.95,.95]))
        return SourceIndex(dict(source_pdf=str(self.pdf), atoms=atoms))

    def test_whole_group_counts_include_existing_math_and_do_not_mutate(self):
        index = self.index(); before = deepcopy(index.source)
        rows = native_script_issues(index)
        self.assertEqual({r['token'] for r in rows}, {'D', 'y'})
        dataset = next(r for r in rows if r['token'] == 'D')
        self.assertEqual((dataset['reason'], dataset['literal_count'],
                          dataset['existing_math_count'], dataset['native_count']),
                         ('possible_literal_latin_math', 1, 1, 2))
        self.assertEqual({g['font'] for g in dataset['original_glyphs']}, {'CMSY10'})
        self.assertTrue(all('replacement' not in r for r in rows))
        self.assertEqual(index.source, before)

    def test_count_mismatch_and_embedded_word_letters_abstain(self):
        for text, formula in [('数据集DD和testy', r'f[x,\mathcal{D}]'),
                              ('数据集D', ''), ('数据集D', r'D+D')]:
            self.assertEqual(native_literal_latin_issues(self.index(text, formula)), [])

    def test_unknown_macros_and_corrected_values_cannot_borrow_counts(self):
        self.assertEqual(native_literal_latin_issues(self.index(formula=r'\custom{D}')), [])
        index = self.index(text='数据集D')
        correction = dict(atom='a', start_offset=3, end_offset=4, replacement='')
        self.assertEqual(native_literal_latin_issues(index, [correction]), [])

    def test_code_missing_pdf_and_geometry_are_not_math_evidence(self):
        for role in ['code', 'image_body', 'header', 'footer']:
            self.assertEqual(native_literal_latin_issues(self.index(role=role)), [])
        index = self.index()
        for atom in index.atoms:
            atom['bbox'] = [.7,.7,.9,.9]
        self.assertEqual(native_literal_latin_issues(index), [])
        index.source['source_pdf'] = str(self.pdf.parent/'missing.pdf')
        self.assertEqual(native_literal_latin_issues(index), [])

    def test_tex_labels_comments_and_command_names_are_not_variables(self):
        self.assertEqual(_tex_latin_counts(
            r'\operatorname{Pr}[\mathcal{D}]+y+\text{data {D}}\tag{D}'+'% D\n'),
            {'D': 1, 'y': 1})
        for formula in [r'\custom{D}', r'\mathcal D', '{D', 'D}']:
            self.assertIsNone(_tex_latin_counts(formula))

    def test_determinant_operator_keeps_whole_paragraph_matrix_counts(self):
        # A standard determinant operator must not suppress a separate
        # flattened matrix in the same paragraph or contribute d/e/t letters.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
Every square matrix $\mathbf{A}$ has determinant
$|\mathbf{A}|$ or $\det[\mathbf{A}]$.
\end{document}''')
            subprocess.run([executable('xelatex'), '-interaction=batchmode',
                            '-halt-on-error', 'source.tex'], cwd=root, check=True,
                           capture_output=True, timeout=90)
            formula = r'|\mathbf{A}|+\det[\mathbf{A}]'
            index = self.index(text='每个方阵 A 的行列式', formula=formula)
            index.source['source_pdf'] = str(root/'source.pdf')
            before = deepcopy(index.source)
            row, = native_literal_latin_issues(index)
            self.assertEqual((row['token'], row['literal_count'],
                              row['existing_math_count'], row['native_count']),
                             ('A', 1, 2, 3))
            self.assertEqual(_tex_latin_counts(formula), {'A': 2})
            self.assertEqual(index.source, before)
            index.atoms[1]['content'] += r'+\unknown{A}'
            self.assertEqual(native_literal_latin_issues(index), [])
            index.atoms[1]['content'] = formula+r'+\mathbf{A}'
            self.assertEqual(native_literal_latin_issues(index), [])

    def test_explicit_math_ellipses_do_not_hide_literal_variables(self):
        # A trajectory's ellipsis must not discard the whole paragraph's
        # font/count evidence for a separate flattened time index.
        for dots in (r'\ldots', r'\cdots'):
            with self.subTest(dots=dots):
                index = self.index(formula=r'f[x,\mathcal{D}]+' + dots)
                before = deepcopy(index.source)
                rows = native_literal_latin_issues(index)
                self.assertEqual({r['token'] for r in rows}, {'D', 'y'})
                self.assertEqual(index.source, before)
                self.assertEqual(_tex_latin_counts('s_1,s_2,' + dots), {'s': 2})
                self.assertIsNone(_tex_latin_counts(dots + r'+\unknown{t}'))

    def test_standalone_bold_roman_vectors_include_existing_math_counts(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
The spaces $\mathbf{z}$ and $\mathbf{x}$; $\mathbf{x}$ again.
\textbf{Test} is prose.
\end{document}''')
            subprocess.run([executable('xelatex'), '-interaction=batchmode',
                            '-halt-on-error', 'source.tex'], cwd=root, check=True,
                           capture_output=True, timeout=90)
            index = self.index(text='潜在空间z与数据空间x及普通词T', formula=r'\mathbf{x}')
            index.source['source_pdf'] = str(root/'source.pdf')
            before = deepcopy(index.source)
            rows = native_literal_latin_issues(index)
            self.assertEqual({r['token'] for r in rows}, {'z', 'x'})
            x = next(r for r in rows if r['token'] == 'x')
            self.assertEqual((x['literal_count'], x['existing_math_count'],
                              x['native_count']), (1, 1, 2))
            self.assertTrue(all(g['font'] == 'CMBX10' for r in rows
                                for g in r['original_glyphs']))
            self.assertEqual(index.source, before)
            index.atoms[0]['content'] += '、额外x'
            self.assertEqual({r['token'] for r in native_literal_latin_issues(index)}, {'z'})

    def test_real_spaces_keep_blackboard_and_dimension_evidence(self):
        # A protected real-space formula used to discard the whole group,
        # hiding its remaining flattened blackboard and dimension symbols.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath,amssymb}
\begin{document}
The set $\mathbb{R}$ and space $\mathbb{R}^D$, of dimension $D$.
All $x\in\mathbb{R}$ and $\forall\{1,\ldots,K\}$.
\end{document}''')
            subprocess.run([executable('xelatex'), '-interaction=batchmode',
                            '-halt-on-error', 'source.tex'], cwd=root, check=True,
                           capture_output=True, timeout=90)
            formula = r'\mathbb{R}^D+x\in\mathbb{R}+\forall\{1,\ldots,K\}'
            index = self.index(text='实数集R与D维空间', formula=formula)
            index.source['source_pdf'] = str(root/'source.pdf')
            before = deepcopy(index.source)
            rows = native_literal_latin_issues(index)
            self.assertEqual({r['token'] for r in rows}, {'R', 'D'})
            real = next(r for r in rows if r['token'] == 'R')
            self.assertEqual((real['literal_count'], real['existing_math_count'],
                              real['native_count']), (1, 2, 3))
            self.assertEqual({g['font'] for g in real['original_glyphs']}, {'MSBM10'})
            self.assertEqual(index.source, before)
            for unsupported in [r'\mathbb R', r'\unknown{R}']:
                index.atoms[1]['content'] = formula + unsupported
                self.assertEqual(native_literal_latin_issues(index), [])
            index.atoms[1]['content'] = formula
            index.atoms[0]['content'] += '、另一个R'
            self.assertEqual({r['token'] for r in native_literal_latin_issues(index)}, {'D'})

    def test_connected_bold_product_does_not_hide_a_separate_literal_matrix(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
The transformation $\mathbf{A}\mathbf{z}$ uses $\mathbf{A}$.
\textbf{Test} remains prose.
\end{document}''')
            subprocess.run([executable('xelatex'), '-interaction=batchmode',
                            '-halt-on-error', 'source.tex'], cwd=root, check=True,
                           capture_output=True, timeout=90)
            index = self.index(text='矩阵A及普通词T', formula=r'\mathbf{A}\mathbf{z}')
            index.source['source_pdf'] = str(root/'source.pdf')
            before = deepcopy(index.source)
            rows = native_literal_latin_issues(index)
            self.assertEqual({r['token'] for r in rows}, {'A'})
            self.assertEqual((rows[0]['literal_count'], rows[0]['existing_math_count'],
                              rows[0]['native_count']), (1, 1, 2))
            self.assertEqual(index.source, before)
            # A hidden label, scalar formula or unknown macro cannot justify
            # interpreting a joined bold word as the protected bold product.
            for formula in [r'Az',
                            r'\mathbf{A}\mathbf{z}+\unknown{t}',
                            r'\mathbf{A}+\mathbf{z}']:
                index.atoms[1]['content'] = formula
                self.assertEqual(native_literal_latin_issues(index), [])
            index.atoms[1]['content'] = r'\text{\mathbf{A}\mathbf{z}}'
            rows = native_literal_latin_issues(index)
            self.assertEqual([(r['token'], r['existing_math_count'], r['native_count'])
                              for r in rows], [('A', 0, 1)])


    def test_grouped_bold_factors_preserve_separate_literal_letter_evidence(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
The product $\mathbf{Ax}$ uses $\mathbf{A}$ and $\mathbf{x}$.
\textbf{Test} and \textbf{AI} remain prose.
\end{document}''')
            subprocess.run([executable('xelatex'), '-interaction=batchmode',
                            '-halt-on-error', 'source.tex'], cwd=root, check=True,
                           capture_output=True, timeout=90)
            for formula in [r'\mathbf{Ax}', r'\mathbf { A x }']:
                with self.subTest(formula=formula):
                    index = self.index(text='矩阵A与向量x，普通词T和AI', formula=formula)
                    index.source['source_pdf'] = str(root/'source.pdf')
                    before = deepcopy(index.source)
                    rows = native_literal_latin_issues(index)
                    self.assertEqual({r['token'] for r in rows}, {'A', 'x'})
                    self.assertTrue(all((r['literal_count'], r['existing_math_count'],
                                         r['native_count']) == (1, 1, 2) for r in rows))
                    self.assertEqual(index.source, before)
                    # Hidden labels, scalars and unrelated bold groups cannot
                    # supply the connected mathematical glyphs' counts.
                    for unsupported in [r'Ax', r'\mathbf{Ax}+\unknown{z}']:
                        index.atoms[1]['content'] = unsupported
                        self.assertEqual(native_literal_latin_issues(index), [])
                    for hidden in [r'\text{\mathbf{Ax}}', r'\mathbf{Test}']:
                        index.atoms[1]['content'] = hidden
                        self.assertTrue(all((r['existing_math_count'], r['native_count'])
                                            == (0, 1) for r in native_literal_latin_issues(index)))
                    index.atoms[1]['content'] = formula
                    correction = dict(atom='a', start_offset=2, end_offset=3, replacement='')
                    self.assertEqual({r['token'] for r in native_literal_latin_issues(
                        index, [correction])}, {'x'})


if __name__ == '__main__':
    unittest.main()
