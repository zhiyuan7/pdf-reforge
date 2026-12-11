from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from tests import test_cross_figure_prose as fixtures


class CrossFigureInlineMathTests(unittest.TestCase):
    def test_moved_inline_atoms_and_math_boundary_remain_one_paragraph(self):
        for math_boundary in [False,True]:
            with self.subTest(math_boundary=math_boundary),TemporaryDirectory() as name:
                root=Path(name);index=fixtures.CrossFigureProseTests().source(root)
                left=dict(index.atoms[0],content='The value ',length=10)
                right=next(a for a in index.atoms if a['id']=='right')
                moved=[dict(right,id='right',content='is ',length=3),
                       dict(right,id='inline',kind='math',content='x',length=1),
                       dict(right,id='tail',content=' and stays inline.',length=18)]
                lefts=[left]
                if math_boundary:lefts.append(dict(left,id='left-math',kind='math',content='y',length=1))
                atoms=[]
                for a in index.atoms:
                    atoms.extend(lefts if a['id']=='left' else moved if a['id']=='right' else [a])
                index=SourceIndex({**index.source,'atoms':atoms});project=root/'latex'
                cfg=load_config();cfg['float_assets']=True
                audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                    reviewed_cross_figure_pages=[1,2,3]),[],[],dict(title='Inline continuation',author=''),
                    cfg,project,sample_mode=True)
                self.assertTrue(audit['coverage_complete'])
                self.assertEqual(len([r for r in audit['source_order_layout'] if r['method']=='native_sentence_across_figures']),1)
                result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
                self.assertTrue(result['success'],result['log_tail'])
                self.assertEqual(result['warnings'],[])
                with pymupdf.open(project/'main.pdf') as pdf:
                    names=pdf.resolve_names();p=pdf[names['source-left']['page']]
                    self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                    self.assertAlmostEqual(p.search_for('The value')[0].y0,p.search_for('and stays inline.')[0].y0,delta=1)


if __name__=='__main__':unittest.main()
