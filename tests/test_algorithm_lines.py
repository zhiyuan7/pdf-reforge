from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import load_config, executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.algorithm_lines import algorithm_line_rows, algorithm_heading_keep_lines
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class AlgorithmLineTests(unittest.TestCase):
    def test_only_complete_unindented_algorithm_preambles_protect_source_breaks(self):
        for title,inp,out in [('Algorithm 7.3: sample','Input: data','Output: result'),
                              ('算法 7.3：采样','输入：数据','输出：结果')]:
            atoms=[dict(kind='text',content=title+'\n'+inp),dict(kind='math',content='x\n+y'),
                   dict(kind='text',content='\n'+out+'\nfirst step\nnext step')]
            self.assertEqual(algorithm_heading_keep_lines(atoms),{0,1,2})
            for broken in [' '+title+'\n'+inp+'\n'+out+'\nstep',
                           title+'\n'+inp+'\n\n'+out+'\nstep',
                           title+'\n'+inp+'\nstep\n'+out,
                           title+'\n'+inp+'\n'+out+'\n',
                           'Explain '+title+'\n'+inp+'\n'+out+'\nstep']:
                self.assertEqual(algorithm_heading_keep_lines([dict(kind='text',content=broken)]),set())

    def source(self):
        specs=[('a','text','Algorithm: sampling\nInput: data\nrepeat\n    '),
               ('m','math',r'x_i=\sqrt{\alpha_t}z_i'),
               ('b','text','  // Draw sample\n    Accumulate loss\nuntil converged')]
        atoms=[dict(id=i,group='algorithm',page=0,kind=k,role='algorithm_body',
                    block_type='code',content=t,length=len(t),bbox=[.1,.2,.9,.5]) for i,k,t in specs]
        return SourceIndex(dict(atoms=atoms,source_page_count=1))

    def test_requires_explicit_complete_unclaimed_algorithm_group(self):
        for defect in ('none','prose','different_page','edited','claimed','excluded','native_code'):
            with self.subTest(defect=defect):
                index=self.source();changed=[];registry=[];excluded=[];native=[]
                if defect=='prose':index.atoms[0]['role']='text'
                if defect=='different_page':index.atoms[1]['page']=1
                if defect=='edited':changed=['m']
                if defect=='claimed':registry=[dict(lo=0,hi=1)]
                if defect=='excluded':excluded=[dict(lo=0,hi=1)]
                if defect=='native_code':native=['a']
                before=deepcopy(index.source)
                self.assertEqual(len(algorithm_line_rows(index,registry,excluded,changed,native)),int(defect=='none'))
                self.assertEqual(index.source,before)

    def test_compiled_algorithm_retains_lines_indentation_math_and_all_destinations(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source()
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Algorithm',author=''),load_config(),root,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(root,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(root/'main.pdf') as pdf:
                self.assertEqual(len(pdf),1);page=pdf[0]
                repeat=page.search_for('repeat')[0];body=page.search_for('Accumulate')[0]
                end=page.search_for('until converged')[0]
                self.assertGreater(body.x0,repeat.x0+5)
                self.assertGreater(body.y0,repeat.y1)
                self.assertGreater(end.y0,body.y1)
                self.assertAlmostEqual(end.x0,repeat.x0,delta=2)
                self.assertEqual({'source-a','source-m','source-b'} & set(pdf.resolve_names()),
                                 {'source-a','source-m','source-b'})
                math_spans=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[])
                            for s in l['spans'] if 'Math' in s['font'] or 'NewTX' in s['font']]
                self.assertTrue(math_spans)
                self.assertTrue(any(d.get('fill') and min(d['fill'])>.9 for d in page.get_drawings()))

    def test_compiled_second_algorithm_title_fields_and_first_step_share_a_page(self):
        text=('Algorithm 1: first\nInput: data\nOutput: result\n'
              'FirstAction\nSecondAction\nThirdAction\n\n'
              'Algorithm 2: second\nInput: model\nOutput: sample\n'
              'DrawLatent\nIterateModel\nReturnSample')
        source=SourceIndex(dict(atoms=[dict(id='code',group='code',page=0,kind='text',
            role='algorithm_body',block_type='code',content=text,length=len(text),bbox=[.1,.2,.9,.8])]))
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            audit=write_project(source,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Algorithm break',author=''),load_config(),root,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            path=root/'main.tex';tex=path.read_text().replace(r'\begin{document}',
                r'\begin{document}\vspace*{\dimexpr\textheight-130pt\relax}')
            path.write_text(tex)
            result=compile_project(root,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(root/'main.pdf') as pdf:
                def page_of(word):
                    pages=[n for n,p in enumerate(pdf) if p.search_for(word)]
                    self.assertEqual(len(pages),1,(word,pages));return pages[0]
                self.assertGreater(page_of('Algorithm 2'),page_of('FirstAction'))
                self.assertEqual({page_of(s) for s in ['Algorithm 2','Input: model','Output: sample','DrawLatent']},{page_of('Algorithm 2')})
