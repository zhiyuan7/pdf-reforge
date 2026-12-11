"""Prose serialization must not hide a native mathematical parameter."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_script_review import native_script_issues


class LiteralGreekMathReviewTests(unittest.TestCase):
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
The parameters $\boldsymbol{\phi}$ of the model $f[x,\phi]$.
\newpage
The mapping $\mathbf{y}=\boldsymbol{\phi}_0+\mathbf{\Phi z}$, with $\Phi$.
\newpage
The scalar $\Gamma$ is separate from prose.
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=root, check=True, capture_output=True, timeout=90)
        cls.pdf = root/'source.pdf'

    def index(self, text='模型参数ϕ', formula=r'f[x,\phi]', role='paragraph'):
        atoms = [dict(id='a', group='g', page=0, kind='text', role=role,
                      content=text, length=len(text), bbox=[.05,.05,.95,.95])]
        if formula:
            atoms.append(dict(id='b', group='g', page=0, kind='math', role=role,
                              content=formula, length=len(formula), bbox=[.05,.05,.95,.95]))
        return SourceIndex(dict(source_pdf=str(self.pdf), atoms=atoms))

    def test_literal_parameter_accounts_for_existing_math_without_mutation(self):
        index = self.index(); before = deepcopy(index.source)
        row, = native_script_issues(index)
        self.assertEqual((row['reason'], row['atom'], row['token']),
                         ('possible_literal_greek_math', 'a', 'ϕ'))
        self.assertEqual((row['literal_count'], row['existing_math_count'],
                          row['native_count'], row['native_bold_count']), (1,1,2,1))
        # Mixed native weights cannot locate which translated occurrence is bold.
        self.assertNotIn('replacement', row)
        self.assertEqual(index.source, before)

    def test_counts_include_all_literal_and_math_occurrences(self):
        row, = native_script_issues(self.index(text='参数ϕ与ϕ', formula=''))
        self.assertEqual((row['literal_count'], row['existing_math_count']), (2,0))
        for index in [self.index(formula=''), self.index(text='参数ϕ与ϕ'),
                      self.index(formula=r'\phi+\phi'), self.index(text='模型参数φ')]:
            self.assertEqual(native_script_issues(index), [])

    def test_corrections_and_unknown_tex_styles_cannot_borrow_math_counts(self):
        index = self.index()
        correction = dict(atom='a', start_offset=4, end_offset=5, replacement='')
        self.assertEqual(native_script_issues(index, [correction]), [])
        self.assertEqual(native_script_issues(self.index(formula=r'\symbf{\phi}')), [])

    def test_group_geometry_and_prose_roles_are_required(self):
        for role in ['code', 'image_body', 'header', 'footer']:
            self.assertEqual(native_script_issues(self.index(role=role)), [])
        index = self.index()
        for a in index.atoms:
            a['bbox'] = [.7,.7,.9,.9]
        self.assertEqual(native_script_issues(index), [])
        index = self.index(); index.source['source_pdf'] = str(self.pdf.parent/'absent.pdf')
        self.assertEqual(native_script_issues(index), [])

    def test_margin_prose_can_report_bare_greek_without_a_script_pair(self):
        row, = native_script_issues(self.index(role='aside_text'))
        self.assertEqual(row['reason'], 'possible_literal_greek_math')

    def test_upright_capital_with_bold_product_and_existing_scalar(self):
        index = self.index(text='或简写为Φz', formula=r'\Phi', role='paragraph')
        for atom in index.atoms:
            atom['page'] = 1
        before = deepcopy(index.source)
        row, = [r for r in native_script_issues(index)
                if r.get('reason') == 'possible_literal_greek_math']
        self.assertEqual((row['token'], row['literal_count'], row['existing_math_count'],
                          row['native_count'], row['native_bold_count']), ('Φ', 1, 1, 2, 1))
        self.assertEqual({g['font'] for g in row['original_glyphs']}, {'CMR10', 'CMBX10'})
        self.assertNotIn('replacement', row)
        self.assertEqual(index.source, before)
        self.assertEqual([r for r in native_script_issues(index, [dict(atom='a', start_offset=4,
            end_offset=5, replacement='')]) if r.get('reason') == 'possible_literal_greek_math'], [])
        self.assertEqual([r for r in native_script_issues(self.capital_index('或简写为Φz', '', 1))
                          if r.get('reason') == 'possible_literal_greek_math'], [])

    def capital_index(self, text='标量Γ', formula='', page=2):
        index = self.index(text=text, formula=formula)
        for atom in index.atoms:
            atom['page'] = page
        return index

    def test_upright_scalar_requires_complete_counts_geometry_and_prose(self):
        row, = native_script_issues(self.capital_index())
        self.assertEqual((row['token'], row['native_count'], row['native_bold_count']),
                         ('Γ', 1, 0))
        for index in [self.capital_index('标量Γ与Γ'), self.capital_index(formula=r'\Gamma'),
                      self.capital_index('English Γ')]:
            self.assertEqual(native_script_issues(index), [])
        index = self.capital_index(); index.atoms[0]['bbox'] = [.7,.7,.9,.9]
        self.assertEqual(native_script_issues(index), [])
        index = self.capital_index(); index.atoms[0]['role'] = 'code'
        self.assertEqual(native_script_issues(index), [])


if __name__ == '__main__':
    unittest.main()
