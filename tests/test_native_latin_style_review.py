"""A compiled formula can still change regular functions into vectors."""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import subprocess
import tempfile
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues
from book_pipeline.publishing.native_latin_style_review import (
    tex_latin_styles, native_latin_style_mismatches)
from book_pipeline.publishing.environment import executable


class NativeLatinStyleReviewTests(unittest.TestCase):
    def test_sans_letters_have_their_own_style_and_require_known_complete_ink(self):
        formula = r'\mathsf{u}+{\textstyle\mathrm{u}}'
        self.assertEqual(tex_latin_styles(formula), Counter({
            ('u', 'sans_upright'):1, ('u', 'upright'):1}))
        spans = [dict(font=font, chars=[dict(c='u', bbox=(x,20,x+5,30))])
                 for font,x in [('ABCDEF+CMSS10',10),('LMRoman10-Regular',20)]]
        before = deepcopy(spans); clip = pymupdf.Rect(0,0,100,100)
        self.assertEqual(native_latin_style_mismatches(formula, spans, clip), ([], []))
        rows, _ = native_latin_style_mismatches(r'\mathrm{u}+\mathrm{u}', spans, clip)
        self.assertEqual(rows[0]['native_styles'], {'sans_upright':1, 'upright':1})
        for value in [r'\mathsf u', r'\mathsf{\mathbf{u}}', r'\boldsymbol{\mathsf{u}}']:
            self.assertIsNone(tex_latin_styles(value))
        for font in ['UnknownSans', 'LMSans10-Bold', 'CMSSI10']:
            unknown = [{**spans[0], 'font':font}, spans[1]]
            self.assertEqual(native_latin_style_mismatches(formula, unknown, clip), ([], []))
        self.assertEqual(spans, before)

    def test_matrix_rows_keep_scalar_function_and_vector_styles(self):
        formula = (r'a[\boldsymbol{\phi}^T\begin{bmatrix}'
                   r'\mathbf{u}_i\\\mathbf{v}_j\end{bmatrix}]')
        self.assertEqual(tex_latin_styles(formula), Counter({
            ('a', 'italic'):1, ('T', 'italic'):1,
            ('u', 'bold_upright'):1, ('i', 'italic'):1,
            ('v', 'bold_upright'):1, ('j', 'italic'):1}))
        spans = [dict(font='LMRoman10-Regular', chars=[
            dict(c='a', bbox=(10,20,15,30))])]
        rows, _ = native_latin_style_mismatches(formula, spans,
                                               pymupdf.Rect(0,0,100,100))
        self.assertEqual([r['symbol'] for r in rows], ['a'])
        self.assertEqual(native_latin_style_mismatches(
            formula.replace('a[', r'\mathrm{a}['), spans,
            pymupdf.Rect(0,0,100,100)), ([], []))
        for value in [r'\begin{bmatrix}x\end{aligned}',
                      r'\begin{bmatrix}x', r'x\end{bmatrix}',
                      r'\begin{bmatrix}\unknown{x}\end{bmatrix}']:
            self.assertIsNone(tex_latin_styles(value))

    def test_split_optimization_operator_counts_parameters_and_abstains_on_extra_math(self):
        for operator in [r'\arg\max', r'\arg \min']:
            self.assertEqual(tex_latin_styles(
                r'\underset{\mathbf{f}[x]}{'+operator+r'}\mathbf{z}_i'),
                Counter({('f','bold_upright'):1,('x','italic'):1,
                         ('z','bold_upright'):1,('i','italic'):1}))
        for operator in [r'\arg',r'\arg\sup',r'\arg\max+x',
                         r'\arg\maxim',r'\max\arg',r'\arg\unknown']:
            self.assertIsNone(tex_latin_styles(r'\underset{x}{'+operator+'}z'))

    def test_tex_tracks_styles_but_excludes_labels_operators_greek_and_comments(self):
        self.assertEqual(tex_latin_styles(
            r'\begin{aligned}\hat{\boldsymbol{\phi}}&=\operatorname{sig}[\mathrm{f}[\mathbf{x}_i]]'
            r'\\ L[\theta]&=\log[\mathbf{g}[z_j]]\end{aligned}\tag{15.5}'+'% f\n'),
            Counter({('f','upright'):1,('x','bold_upright'):1,('i','italic'):1,
                     ('L','italic'):1,('g','bold_upright'):1,('z','italic'):1,('j','italic'):1}))
        self.assertEqual(tex_latin_styles(r'\boldsymbol{f}+\bm{g}+\mathit{x}+\mathnormal{y}'),
            Counter({('f','bold_italic'):1,('g','bold_italic'):1,('x','italic'):1,('y','italic'):1}))
        self.assertEqual(tex_latin_styles(r'\text{f}+\operatorname{sig}+\tag{L}'), {})

    def test_unknown_and_ambiguous_tex_abstains(self):
        for formula in [r'\symbf{f}',r'\mathbf f',r'\mathbf{f',r'f}',
                        r'\mathbf{\mathrm{f}}',r'\begin{array}{c}f\end{array}',
                        r'\foo{f}',r'\def\f{f}',
                        r'\underset{x}{x_i}', r'\underset x{\mathrm{argmin}}',
                        r'\underset{\symbf{x}}{\mathrm{argmin}}',
                        r'\underset{x}{\mathsf{argmin}}']:
            with self.subTest(formula=formula): self.assertIsNone(tex_latin_styles(formula))

    def spans(self):
        return [dict(font=font,chars=[dict(c=c,bbox=(10+10*n,20,15+10*n,30))
                                    for n,c in enumerate(text)])
                for text,font in [('f','LMRoman10-Regular'),('f','ABCDEF+CMR10'),
                                  ('f','CMBX10'),('sig','LMRoman10-Regular')]]

    def test_mixed_occurrences_need_complete_counts_and_expose_original_fonts(self):
        spans=self.spans(); before=deepcopy(spans);clip=pymupdf.Rect(0,0,100,100)
        rows,glyphs=native_latin_style_mismatches(r'f+\mathbf{f}+\mathbf{f}',spans,clip)
        self.assertEqual(rows,[dict(symbol='f',native_count=3,tex_count=3,
            native_styles={'upright':2,'bold_upright':1},
            tex_styles={'italic':1,'bold_upright':2})])
        self.assertEqual([r['font'] for r in glyphs],
                         ['LMRoman10-Regular','ABCDEF+CMR10','CMBX10'])
        self.assertEqual(native_latin_style_mismatches(
            r'\mathrm{f}+\mathrm{f}+\mathbf{f}',spans,clip),([],[]))
        for formula, evidence in [(r'f+f',spans), (r'f+f+f',spans+[dict(
                font='Unknown',chars=[dict(c='f',bbox=(50,20,55,30))])]),
                (r'f+f+f',[{**s,'font':'Times-Roman'} for s in spans])]:
            self.assertEqual(native_latin_style_mismatches(formula,evidence,clip),([],[]))
        self.assertEqual(native_latin_style_mismatches(r'f+f+f',spans,pymupdf.Rect(13,0,100,100)),([],[]))
        self.assertEqual(spans,before)

    def test_actual_display_reports_candidate_without_rewriting_or_using_inline_box(self):
        tex=executable('xelatex')
        if not tex: self.skipTest('XeTeX unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}\[\mathrm{f}[x]+\mathbf{f}[x]+\mathrm{f}[x]\]\end{document}''')
            subprocess.run([tex,'-interaction=batchmode','-halt-on-error','source.tex'],
                           cwd=root,check=True,capture_output=True,timeout=90)
            index=SourceIndex(dict(source_pdf=str(root/'source.pdf'),atoms=[dict(
                id='a',page=0,group='g',kind='display_math',role='equation',
                bbox=[.05,.05,.95,.95],length=1,
                content=r'f[x]+\mathbf{f}[x]+\mathbf{f}[x]')]))
            before=deepcopy(index.source)
            row,=native_formula_issues(index)
            self.assertEqual(row['reason'],'possible_latin_math_style_mismatch')
            self.assertEqual([r['symbol'] for r in row['style_mismatches']],['f'])
            self.assertEqual([r['font'] for r in row['native_glyphs']],['CMR10','CMBX10','CMR10'])
            self.assertEqual(index.source,before)
            index.atoms[0]['content']=r'\mathrm{f}[x]+\mathbf{f}[x]+\mathrm{f}[x]'
            self.assertEqual(native_formula_issues(index),[])
            index.atoms[0].update(content='f',kind='math')
            self.assertEqual(native_formula_issues(index),[])

    def test_real_optimization_preserves_scalar_and_vector_evidence(self):
        tex=executable('xelatex')
        if not tex: self.skipTest('XeTeX unavailable')
        correct=(r'\underset{\boldsymbol{\phi}}{\mathrm{argmin}}'
                 r'\left[\mathrm{f}[z_i,\boldsymbol{\phi}]+\mathbf{f}[\mathbf{z}_i]\right]')
        wrong=correct.replace(r'\mathrm{f}[z_i',r'\mathbf{f}[\mathbf{z}_i')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'source.tex').write_text(r'\documentclass{article}\usepackage{amsmath}'
                r'\begin{document}\['+correct+r'\]\end{document}')
            subprocess.run([tex,'-interaction=batchmode','-halt-on-error','source.tex'],
                           cwd=root,check=True,capture_output=True,timeout=90)
            index=SourceIndex(dict(source_pdf=str(root/'source.pdf'),atoms=[dict(
                id='a',page=0,group='g',kind='display_math',role='equation',
                bbox=[.05,.05,.95,.95],length=len(wrong),content=wrong)]))
            before=deepcopy(index.source)
            row,=native_formula_issues(index)
            self.assertEqual(row['reason'],'possible_latin_math_style_mismatch')
            self.assertEqual({r['symbol'] for r in row['style_mismatches']},{'f','z'})
            self.assertEqual(index.source,before)
            index.atoms[0]['content']=correct
            self.assertEqual(native_formula_issues(index),[])
            # The parameter remains math; the operator's letters are hidden.
            self.assertEqual(tex_latin_styles(r'\underset{\mathbf{z}_j}{\operatorname{argmax}}f[z_j]'),
                Counter({('z','bold_upright'):1,('j','italic'):2,
                         ('f','italic'):1,('z','italic'):1}))


if __name__=='__main__': unittest.main()
