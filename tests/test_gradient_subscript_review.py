"""Native baselines distinguish a gradient operand from a second subscript."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues


class GradientSubscriptReviewTests(unittest.TestCase):
    def setUp(self):
        tex = executable('xelatex')
        if not tex:
            self.skipTest('XeTeX unavailable')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
$\nabla_{\mathbf{a}}\mathbf{b}$\newpage
$\nabla_{\mathbf{a}\mathbf{b}}$\newpage
$\nabla_{\mathbf{a}}\mathbf{b}+\nabla_{\mathbf{a}}\mathbf{b}$
\end{document}''')
        subprocess.run([tex, '-interaction=nonstopmode', '-halt-on-error', 'source.tex'],
                       cwd=self.root, check=True, stdout=subprocess.DEVNULL)

    def index(self, formula=r'\nabla_{\mathbf{a}\mathbf{b}}', page=0, **changes):
        atom = dict(id='a', group='g', page=page, kind='math', role='text',
                    content=formula, length=len(formula), bbox=[0, 0, 1, .9])
        atom.update(changes)
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'), atoms=[atom]))

    def test_native_baseline_operand_is_reported_without_rewriting(self):
        index = self.index(); before = deepcopy(index.source)
        row, = native_formula_issues(index)
        self.assertEqual(row['reason'], 'possible_gradient_operand_inside_subscript')
        self.assertEqual((row['subscript'], row['baseline_operand']), ('a', 'b'))
        self.assertEqual([g['symbol'] for g in row['native_glyphs']], ['∇', 'a', 'b'])
        self.assertEqual(index.source, before)
        fixed = r'\nabla_{\mathbf{a}}\mathbf{b}'
        edits = [dict(atom='a', start_offset=0, end_offset=len(before['atoms'][0]['content']),
                      replacement=fixed)]
        self.assertEqual(native_formula_issues(index, edits), [])
        self.assertEqual(native_formula_issues(self.index(fixed)), [])
        self.assertEqual(index.source, before)

    def test_genuine_two_vector_subscript_and_multiple_nablas_abstain(self):
        self.assertEqual(native_formula_issues(self.index(page=1)), [])
        self.assertEqual(native_formula_issues(self.index(page=2)), [])
        self.assertEqual(native_formula_issues(self.index(bbox=[0, .6, 1, .9])), [])

    def test_other_formulas_and_opaque_roles_do_not_establish_the_boundary(self):
        for value in [r'\nabla_{\mathbf{a}}\mathbf{b}',
                      r'\nabla_{\mathbf{b}\mathbf{a}}',
                      r'\nabla_{\mathbf{a}\mathbf{a}}',
                      r'\nabla_{ab}', r'\nabla_{\boldsymbol{a}\boldsymbol{b}}',
                      r'\nabla_{\mathbf{a}\mathbf{b}}f',
                      r'\nabla_{\mathbf{a}\mathbf{b}',
                      r'\\nabla_{\mathbf{a}\mathbf{b}}']:
            self.assertFalse(any(row['reason'] == 'possible_gradient_operand_inside_subscript'
                                 for row in native_formula_issues(self.index(value))), value)
        for role in ['code_body', 'header', 'image_body']:
            self.assertEqual(native_formula_issues(self.index(role=role)), [])

    def test_unrecognized_fonts_and_missing_geometry_abstain(self):
        from book_pipeline.publishing.native_formula_review import _gradient_subscript_operand_mismatch
        with pymupdf.open(self.root/'source.pdf') as pdf:
            page = pdf[0]
            spans = [s for b in page.get_text('rawdict')['blocks']
                     for line in b.get('lines', []) for s in line['spans']]
            formula = self.index().atoms[0]['content']
            self.assertIsNotNone(_gradient_subscript_operand_mismatch(formula, spans, page.rect))
            for font in ['CMBX7', 'CMBX10', 'CMSY10']:
                altered = [{**s, 'font': 'Unknown'} if s['font'] == font else s for s in spans]
                self.assertIsNone(_gradient_subscript_operand_mismatch(formula, altered, page.rect))
            self.assertIsNone(_gradient_subscript_operand_mismatch(formula, [], page.rect))
