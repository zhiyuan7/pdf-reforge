"""Missing function arguments beneath min/max require independent geometry."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues
from book_pipeline.publishing.optimization_domains import (
    _domain, missing_domain_arguments, cropped_domain_arguments)


class OptimizationDomainTests(unittest.TestCase):
    def spans(self):
        def span(text, font, size, x, y):
            return dict(font=font, size=size, color=0, chars=[dict(
                c=c, origin=(x+4*n,y), bbox=(x+4*n,y-size,x+4*n+3,y))
                for n,c in enumerate(text)])
        return [span('= max','CMR10',10,40,50),
                span('f','LMRoman10-Regular',10,43,60),
                span('[','CMR7',7,47,60),span('x','CMBX7',7,51,60),
                span(']','CMR7',7,55,60)]

    def test_complete_known_domain_and_incomplete_tex_are_review_only(self):
        spans=self.spans();before=deepcopy(spans)
        row,=missing_domain_arguments(r'\max_{f} Q[f]',spans,pymupdf.Rect(0,0,100,100))
        self.assertEqual(row['native_argument_text'],'[x]')
        self.assertEqual(row['tex_subscript'],'f')
        self.assertEqual(spans,before)
        for formula in [r'\max_{\mathrm{f}[\mathbf{x}]} Q[f]',
                        r'\min_{f} Q[f]',r'\max Q[f]',r'\max_f Q[f]',
                        r'\max_{\unknown{f}} Q[f]',r'\max_{f[} Q[f]',
                        r'\max_{f} Q[f]+\max_{g} Q[g]',r'\text{\max_{f}}']:
            with self.subTest(formula=formula):
                self.assertEqual(missing_domain_arguments(formula,spans,pymupdf.Rect(0,0,100,100)),[])

    def test_cropped_ambiguous_unknown_or_non_script_geometry_abstains(self):
        for defect in ['crop','font','color','large','baseline','side','duplicate','empty']:
            spans=self.spans();clip=pymupdf.Rect(0,0,100,100)
            if defect=='crop':clip=pymupdf.Rect(0,0,56,100)
            if defect=='font':spans[3]['font']='Unknown'
            if defect=='color':spans[3]['color']=123
            if defect=='large':spans[2]['size']=10
            if defect=='baseline':spans[4]['chars'][0]['origin']=(63,70)
            if defect=='side':
                for s in spans[1:]:
                    for c in s['chars']:
                        c['origin']=(c['origin'][0]+30,c['origin'][1])
                        c['bbox']=tuple(v+(30 if n%2==0 else 0) for n,v in enumerate(c['bbox']))
            if defect=='duplicate':spans.append(deepcopy(spans[0]))
            if defect=='empty':spans.pop(3)
            with self.subTest(defect=defect):
                self.assertEqual(missing_domain_arguments(r'\max_{f} Q[f]',spans,clip),[])

    def test_nested_font_subscript_parser_keeps_function_arguments(self):
        self.assertEqual(_domain(r'\min_{\pi[\bullet,\bullet]} X')[0:2],
                         ('min',r'\pi[\bullet,\bullet]'))
        self.assertEqual(_domain(r'\max\limits_{\mathrm{f}[\mathbf{x}]} X')[2]['['],1)
        for formula in [r'\min_{\pi',r'\min_{f]} X',r'\max_{\text{f}} X',
                        r'\max_{\input{secret}} X',r'\max_{f% bad} X']:
            self.assertIsNone(_domain(formula))

    def test_cropped_arguments_are_reported_separately_without_expanding_source(self):
        spans=self.spans();clip=pymupdf.Rect(0,0,100,51);before=tuple(clip)
        self.assertEqual(missing_domain_arguments(r'\max_{f} Q[f]',spans,clip),[])
        row,=cropped_domain_arguments(r'\max_{f} Q[f]',spans,clip)
        self.assertEqual(row['native_argument_text'],'[x]')
        self.assertEqual(tuple(clip),before)
        self.assertEqual(cropped_domain_arguments(r'\max_{f[x]} Q[f]',spans,clip),[])
        self.assertEqual(cropped_domain_arguments(r'\max_{f} Q[f]',spans,
                                                 pymupdf.Rect(0,0,100,48)),[])
        spans[3]['font']='Unknown'
        self.assertEqual(cropped_domain_arguments(r'\max_{f} Q[f]',spans,clip),[])

    def test_compiled_native_domains_corrected_text_and_inline_exclusion(self):
        tex=executable('xelatex')
        if not tex:self.skipTest('XeTeX unavailable')
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
\[ Q = \min_{\pi[\bullet,\bullet]} \pi(x,y) \]
\newpage
\[ Q = \max_{\mathrm{f}[\mathbf{x}]} \mathrm{f}[\mathbf{x}] \]
\end{document}''')
            subprocess.run([tex,'-interaction=batchmode','-halt-on-error','source.tex'],
                           cwd=root,check=True,capture_output=True,timeout=90)
            originals=[r'Q=\min_{\pi} \pi(x,y)',r'Q=\max_{\mathrm{f}} \mathrm{f}[\mathbf{x}]']
            fixed=[r'Q=\min_{\pi[\bullet,\bullet]} \pi(x,y)',
                   r'Q=\max_{\mathrm{f}[\mathbf{x}]} \mathrm{f}[\mathbf{x}]']
            index=SourceIndex(dict(source_pdf=str(root/'source.pdf'),atoms=[dict(
                id=f'a{n}',group=f'g{n}',page=n,kind='display_math',role='equation',
                bbox=[.05,.05,.95,.95],length=len(f),content=f)
                for n,f in enumerate(originals)]))
            before=deepcopy(index.source)
            rows=[r for r in native_formula_issues(index)
                  if r['reason']=='possible_missing_optimization_domain_arguments']
            self.assertEqual([(r['page'],r['domains'][0]['native_argument_text']) for r in rows],
                             [(1,'[•,•]'),(2,'[x]')])
            edits=[dict(atom=f'a{n}',start_offset=0,end_offset=len(f),replacement=fixed[n])
                   for n,f in enumerate(originals)]
            self.assertFalse(any(r['reason']=='possible_missing_optimization_domain_arguments'
                                 for r in native_formula_issues(index,edits)))
            self.assertEqual(index.source,before)
            for atom in index.atoms:atom['kind']='math'
            self.assertFalse(any(r['reason']=='possible_missing_optimization_domain_arguments'
                                 for r in native_formula_issues(index)))


if __name__=='__main__':unittest.main()
