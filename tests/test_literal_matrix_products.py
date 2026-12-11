"""Flattened matrix products need full native paragraph evidence, not word guesses."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_script_review import native_literal_latin_issues


class LiteralMatrixProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex = executable('xelatex')
        if not tex:
            raise unittest.SkipTest('XeTeX unavailable')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
The matrix $\mathbf{A}$ uses $\mathbf{AB}$ with $\mathbf{A}$ and $\mathbf{B}$.
\newpage
The matrix $\mathbf{A}$ uses $\mathbf{Ax}$.
\newpage
The matrix $\mathbf{A}$ and \textbf{AI} remain separate.
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=root, check=True, capture_output=True, timeout=90)
        cls.pdf = root/'source.pdf'

    def index(self, text='乘积AB与矩阵A和B', formula=r'\mathbf{A}', page=0):
        atoms = [dict(id='a', group='g', page=page, kind='text', role='paragraph',
                      content=text, length=len(text), bbox=[.05,.05,.95,.95]),
                 dict(id='b', group='g', page=page, kind='math', role='paragraph',
                      content=formula, length=len(formula), bbox=[.05,.05,.95,.95])]
        return SourceIndex(dict(source_pdf=str(self.pdf), atoms=atoms))

    def products(self, index, corrections=()):
        return [r for r in native_literal_latin_issues(index, corrections)
                if r.get('reason') == 'possible_literal_latin_product']

    def test_matrix_product_counts_include_literal_factors_and_protected_math(self):
        index = self.index(); before = deepcopy(index.source)
        row, = self.products(index)
        self.assertEqual(row['token'], 'AB')
        self.assertEqual(row['factor_counts'], {
            'A': dict(literal=2, existing_math=1, native=3),
            'B': dict(literal=2, existing_math=0, native=2)})
        self.assertTrue(all(g['font'] == 'CMBX10' for g in row['original_glyphs']))
        self.assertNotIn('replacement', row)
        self.assertEqual(index.source, before)

    def test_matrix_vector_product_can_be_the_only_literal_token(self):
        row, = self.products(self.index('乘积Ax', page=1))
        self.assertEqual(row['token'], 'Ax')
        self.assertEqual(row['factor_counts']['x'], dict(literal=1, existing_math=0, native=1))

    def test_acronyms_scalars_labels_and_unknown_tex_do_not_supply_evidence(self):
        self.assertEqual(self.products(self.index('普通AI', page=2)), [])
        for formula in ['A', r'\text{\mathbf{A}}', r'\mathbf{A}+\custom{x}']:
            self.assertEqual(self.products(self.index(formula=formula)), [])
        self.assertEqual(self.products(self.index('English AB with A and B')), [])
        self.assertEqual(self.products(self.index('词语ABTest以及A和B')), [])

    def test_count_conflicts_corrections_and_missing_geometry_abstain(self):
        self.assertEqual(self.products(self.index('乘积AB与A和B以及A')), [])
        index = self.index()
        self.assertEqual(self.products(index, [dict(atom='a', start_offset=2,
            end_offset=4, replacement='')]), [])
        for a in index.atoms:
            a['bbox'] = [.7,.7,.9,.9]
        self.assertEqual(self.products(index), [])
        index = self.index()
        index.atoms[0]['role'] = 'code'
        self.assertEqual(self.products(index), [])


if __name__ == '__main__':
    unittest.main()
