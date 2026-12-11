"""A missing function prefix needs complete live native call counts."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_operator_review import native_missing_call_prefix_issues
from book_pipeline.publishing.native_script_review import native_script_issues


class MissingInlineCallPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex=executable('xelatex')
        if not tex:raise unittest.SkipTest('XeTeX unavailable')
        cls.temp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.temp.cleanup)
        cls.root=Path(cls.temp.name)
        (cls.root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
A model predicts $Pr(t_n|t_1)$ and computes $Pr(t_1,t_2)$.
Ordinary Word(a) is prose.
\end{document}''')
        subprocess.run([tex,'-interaction=batchmode','-halt-on-error','source.tex'],
                       cwd=cls.root,check=True,capture_output=True,timeout=90)
        with pymupdf.open(cls.root/'source.pdf') as doc:
            p=doc[0];b=p.get_text('blocks')[0][:4]
            cls.box=[b[0]/p.rect.width-.002,b[1]/p.rect.height-.002,
                     b[2]/p.rect.width+.002,b[3]/p.rect.height+.002]

    def index(self, second=r'(t_1,t_2)'):
        atoms=[]
        for n,(kind,text) in enumerate([('text','模型预测Pr'),('math',r'(t_n|t_1)'),
                                       ('text','并计算'),('math',second),('text','。普通Word(a)。')]):
            atoms.append(dict(id=f'a{n}',group='g',page=0,kind=kind,role='text',
                              block_type='text',content=text,length=len(text),bbox=self.box))
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'),atoms=atoms))

    def test_complete_native_counts_report_deficit_without_assigning_occurrence(self):
        i=self.index();before=deepcopy(i.source)
        row,=native_missing_call_prefix_issues(i)
        self.assertEqual((row['token'],row['native_call_count'],row['saved_call_count']),('Pr',2,1))
        self.assertEqual(row['reason'],'possible_missing_inline_call_prefix')
        self.assertNotIn('replacement',row);self.assertEqual(i.source,before)
        self.assertIn(row,native_script_issues(i))

    def test_restored_supported_prefixes_and_editorial_corrections_abstain(self):
        for formula in [r'Pr(t_1,t_2)',r'\mathit{Pr}(t_1,t_2)',r'\mathrm{Pr}\left(t_1,t_2\right)',
                        r'\operatorname{Pr}(t_1,t_2)',r'P r ( t_1 , t_2 )',
                        r'\mathbf{Pr}(t_1,t_2)',r'\mathrm{P}\mathit{r}(t_1,t_2)',
                        r'\boldsymbol{\mathrm{Pr}}(t_1,t_2)']:
            with self.subTest(formula=formula):
                self.assertEqual(native_missing_call_prefix_issues(self.index(formula)),[])
        i=self.index()
        correction=dict(atom='a3',start_offset=0,end_offset=len(i.atoms[3]['content']),replacement=r'Pr(t_1,t_2)')
        self.assertEqual(native_missing_call_prefix_issues(i,[correction]),[])

    def test_incomplete_ambiguous_or_nonprose_groups_abstain(self):
        for defect in ['missing','box','disjoint','role','panel','recovery','hidden','no_math','no_chinese']:
            with self.subTest(defect=defect):
                i=self.index()
                if defect=='missing':i.source['source_pdf']='/no/such/file.pdf'
                elif defect=='box':
                    for a in i.atoms:a['bbox']=[.01,.01,.02,.02]
                elif defect=='disjoint':i.atoms[3]['bbox']=[.01,.01,.02,.02]
                elif defect=='role':i.atoms[3]['role']='code'
                elif defect=='panel':i.atoms[3]['source_panel']=True
                elif defect=='recovery':i.atoms[3]['recovery_issue']='uncertain'
                elif defect=='hidden':i.atoms[2]['content']+=r'\text{Pr(t)}'
                elif defect=='no_math':
                    for a in i.atoms:a['kind']='text'
                elif defect=='no_chinese':
                    for a in i.atoms:
                        if a['kind']=='text':a['content']='words'
                self.assertEqual(native_missing_call_prefix_issues(i),[])


if __name__=='__main__':unittest.main()
