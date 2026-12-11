"""Multi-letter function ink must not disappear behind single-letter counts."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
import pymupdf

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues
from book_pipeline.publishing.native_latin_style_review import native_named_function_styles


class NamedFunctionStyleTests(unittest.TestCase):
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
\[\mathbf{Blend}[\mathbf{X}] = \mathbf{Map}_1[\mathbf{X}] +
\mathbf{Map}_{H}[\mathbf{X}] + \operatorname{Score}[\mathbf{X}].\]
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=root, check=True, capture_output=True, timeout=90)
        cls.pdf = root/'source.pdf'
        with pymupdf.open(cls.pdf) as pdf:
            page = pdf[0]
            cls.rect = page.rect
            blocks = page.get_text('rawdict')['blocks']
            cls.spans = [s for b in blocks for l in b.get('lines',[]) for s in l['spans']]
            cls.clip = pymupdf.Rect(blocks[0]['bbox']) + (-1,-1,1,1)
        cls.formula = (r'\mathrm{Blend}[\mathbf{X}] = \text{Map}_1[\mathbf{X}] + '
                       r'\operatorname{Map}_{H}[\mathbf{X}] + \mathbf{Score}[\mathbf{X}].')

    def test_complete_names_and_repeated_heads_report_style_counts_without_mutation(self):
        spans = deepcopy(self.spans);before = deepcopy(spans)
        rows = native_named_function_styles(self.formula, spans, self.clip)
        self.assertEqual({r['name'] for r in rows}, {'Blend','Map','Score'})
        row = next(r for r in rows if r['name']=='Map')
        self.assertEqual(row['native_styles'], {'bold_upright':2})
        self.assertEqual(row['tex_styles'], {'upright':2})
        self.assertEqual(len(row['native_glyphs']),6)
        self.assertEqual(spans,before)
        self.assertTrue(all('replacement' not in r for r in rows))

    def test_matching_functions_unknown_tex_nested_fonts_counts_and_clipping_abstain(self):
        matching = self.formula.replace(r'\mathrm{Blend}',r'\mathbf{Blend}').replace(
            r'\text{Map}',r'\mathbf{Map}').replace(r'\operatorname{Map}',r'\mathbf{Map}').replace(
            r'\mathbf{Score}',r'\operatorname{Score}')
        self.assertEqual(native_named_function_styles(matching,self.spans,self.clip),[])
        self.assertEqual(native_named_function_styles(
            '% '+self.formula+'\n'+matching,self.spans,self.clip),[])
        self.assertEqual(native_named_function_styles(
            '% '+self.formula,self.spans,self.clip),[])
        for formula in [r'\unknown{Blend}[X]', r'\mathbf{\text{Blend}}[X]',
                        r'\mathrm{Map}[X]', r'\mathrm{Absent}[X]', r'Blend[X]',
                        r'\mathrm{Map}', r'\mathrm{Bl}[X]']:
            with self.subTest(formula=formula):
                self.assertEqual(native_named_function_styles(formula,self.spans,self.clip),[])
        self.assertEqual(native_named_function_styles(self.formula,self.spans,
                         pymupdf.Rect(0,0,10,10)),[])
        spans=deepcopy(self.spans)
        for s in spans:s['font']='UnknownMath'
        self.assertEqual(native_named_function_styles(self.formula,spans,self.clip),[])

    def test_display_integration_keeps_source_and_excludes_inline_boxes(self):
        box=[self.clip.x0/self.rect.width,self.clip.y0/self.rect.height,
             self.clip.x1/self.rect.width,self.clip.y1/self.rect.height]
        atom=dict(id='a',group='g',page=0,kind='display_math',role='equation',
                  block_type='equation',content=self.formula,length=len(self.formula),bbox=box)
        index=SourceIndex(dict(source_pdf=str(self.pdf),atoms=[atom]))
        before=deepcopy(index.source)
        rows=[r for r in native_formula_issues(index)
              if r['reason']=='possible_named_function_style_mismatch']
        self.assertEqual(len(rows),1)
        self.assertEqual({r['name'] for r in rows[0]['style_mismatches']}, {'Blend','Map','Score'})
        self.assertEqual(index.source,before)
        index.atoms[0].update(kind='math',role='text',block_type='text')
        self.assertFalse(any(r['reason']=='possible_named_function_style_mismatch'
                             for r in native_formula_issues(index)))


if __name__=='__main__':unittest.main()
