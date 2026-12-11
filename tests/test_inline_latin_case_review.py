"""Case corruption must not disappear behind unequal exact-letter counts."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues
from book_pipeline.publishing.native_latin_style_review import native_latin_case_mismatches

class InlineLatinCaseReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex = executable('xelatex')
        if not tex: raise unittest.SkipTest('XeTeX unavailable')
        cls.temp = tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        (cls.root/'source.tex').write_text(r'''\documentclass{article}
\begin{document}$o_t,Pr(o_t|s_t),s_1,o_1,\ldots,o_3,s_3$\end{document}''')
        subprocess.run([tex,'-interaction=batchmode','-halt-on-error','source.tex'],
                       cwd=cls.root,check=True,capture_output=True,timeout=90)

    def index(self, formula=r'O_t,Pr(o_t|s_t),s_1,o_1,\ldots,o_3,s_3', text='观测序列'):
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'),atoms=[
            dict(id=str(n),group='g',page=0,role='text',kind=kind,content=value,
                 length=len(value),bbox=[0,0,1,1])
            for n,(kind,value) in enumerate([('text',text),('math',formula)])]))

    def candidates(self,index,corrections=()):
        return [r for r in native_formula_issues(index,corrections)
                if r['reason']=='possible_inline_latin_math_case_mismatch']

    def test_complete_native_group_reports_case_without_mutation(self):
        index=self.index();before=deepcopy(index.source)
        row,=self.candidates(index)
        self.assertEqual(row['case_mismatches'],[dict(letter='o',native_cases={'o':4},
                         tex_cases={'o':3,'O':1},native_count=4,tex_count=4)])
        self.assertEqual(len(row['native_glyphs']),4)
        self.assertEqual(index.source,before)
        self.assertEqual(self.candidates(self.index(formula=r'o_t,Pr(o_t|s_t),s_1,o_1,\ldots,o_3,s_3')),[])

    def test_missing_counts_unknown_tex_and_different_boxes_abstain(self):
        for formula in [r'O_t,Pr(o_t|s_t),s_1,\ldots,o_3,s_3',r'\unknown{O_t}']:
            self.assertEqual(self.candidates(self.index(formula)),[])
        index=self.index();index.atoms[1]['bbox']=[.1,.1,.9,.9]
        self.assertEqual(self.candidates(SourceIndex(index.source)),[])

    def test_either_literal_case_and_validated_correction_block_ambiguity(self):
        for text in ['观测o','观测O']:
            self.assertEqual(self.candidates(self.index(text=text)),[])
        index=self.index()
        edits=[dict(atom='1',start_offset=0,end_offset=1,expected='O',replacement='o')]
        self.assertEqual(self.candidates(index,edits),[])

    def test_unknown_native_font_blocks_the_whole_case_pair(self):
        spans=[dict(font='CMMI10',chars=[dict(c='o',bbox=[1,1,2,2])]),
               dict(font='Unknown',chars=[dict(c='O',bbox=[3,1,4,2])])]
        self.assertEqual(native_latin_case_mismatches('OO',spans,pymupdf.Rect(0,0,10,10)),([],[]))

    def test_roman_article_cannot_supply_a_missing_uppercase_math_letter(self):
        spans=[dict(font='CMBX10',chars=[dict(c='A',bbox=[1,1,2,2])]),
               dict(font='LMRoman10-Regular',chars=[dict(c='a',bbox=[3,1,4,2])])]
        self.assertEqual(native_latin_case_mismatches('AA',spans,pymupdf.Rect(0,0,10,10)),([],[]))

if __name__=='__main__': unittest.main()
