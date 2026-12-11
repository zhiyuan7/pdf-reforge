from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.figure_queue import prose_figure_breaks
from book_pipeline.publishing.latex import write_project


class ProseFigureQueueTests(unittest.TestCase):
    def fixture(self):
        atoms=[]
        for key,page,kind,role,text,box in [
            ('first',0,'image','image_body','',[.15,.18,.78,.74]),
            ('cap1',0,'text','image_caption','图1 前一幅完整图像。',[.15,.76,.78,.86]),
            ('footer',0,'text','footer','页脚',[.15,.9,.78,.92]),
            ('second',1,'image','image_body','',[.15,.16,.78,.4]),
            ('cap2',1,'text','image_caption','图2 后一幅完整图像及其说明。',[.15,.42,.78,.49]),
            ('prose',1,'text','text','根据上述方法，使用这些子图训练网络参数，再执行推理。',[.15,.6,.78,.69]),
        ]:
            atoms.append(dict(id=key,group=key,page=page,kind=kind,role=role,
                block_type='image' if kind=='image' else role,content=text,
                length=max(1,len(text)),bbox=box,extraction_method='native'))
        index=SourceIndex(dict(atoms=atoms,source_page_count=2))
        span=lambda k:index.prefix[index.ids[k]:index.ids[k]+2]
        return index,dict(floats=dict(first=(span('first')[0],span('cap1')[1],'figure'),
            second=(span('second')[0],span('cap2')[1],'figure')),
            followers=[dict(method='reviewed_source_figure_before_prose',
                lo=span('second')[0],hi=span('cap2')[1],following='prose')],
            exclusions=[dict(zip(('lo','hi'),span('footer')),reason='source_marginal')],pages=[1,2])

    def test_complete_consecutive_figures_preserve_source_and_bind_explanation(self):
        index,kw=self.fixture();before=deepcopy(index.source)
        row,=prose_figure_breaks(index,**kw)
        self.assertEqual(row['group'],'second')
        self.assertEqual(row['previous_group'],'first')
        self.assertEqual(row['following'],'prose')
        self.assertEqual(index.source,before)

    def test_unknown_ink_missing_proof_scope_geometry_and_edits_abstain(self):
        for defect in ('scope','proof','cross_page_proof','footer','heading','same_page',
                       'table','caption','big_figure','short_previous','long_prose',
                       'tall_prose','ocr_prose','recovery','panel','missing_box'):
            with self.subTest(defect=defect):
                index,kw=self.fixture();a={v['id']:v for v in index.atoms}
                if defect=='scope':kw['pages']=[2]
                if defect=='proof':kw['followers']=[]
                if defect=='cross_page_proof':kw['followers'][0]['method']='reviewed_source_figure_before_next_page_prose'
                if defect=='footer':kw['exclusions']=[]
                if defect=='heading':kw['barriers']=[index.prefix[index.ids['prose']]]
                if defect=='same_page':
                    for v in index.atoms:v['page']=1
                if defect=='table':kw['floats']['first']=(*kw['floats']['first'][:2],'table')
                if defect=='caption':a['cap2']['role']='text'
                if defect=='big_figure':a['second']['bbox'][1]=.01
                if defect=='short_previous':a['cap1']['bbox'][3]=.5;a['first']['bbox'][3]=.48
                if defect=='long_prose':a['prose']['content']='长段落'*300
                if defect=='tall_prose':a['prose']['bbox'][3]=.9
                if defect=='ocr_prose':a['prose']['extraction_method']='ocr'
                if defect=='recovery':a['second']['recovery_issue']='uncertain'
                if defect=='panel':a['prose']['source_panel']={'id':'panel'}
                if defect=='missing_box':a['cap2']['bbox']=None
                self.assertEqual(prose_figure_breaks(index,**kw),[])

    def test_edits_to_either_complete_figure_or_explanation_abstain(self):
        for key in ('first','cap1','second','cap2','prose'):
            with self.subTest(atom=key):
                index,kw=self.fixture();kw['changed']=[key]
                self.assertEqual(prose_figure_breaks(index,**kw),[])

    def test_pdf_keeps_last_figure_caption_and_explanation_on_one_page(self):
        with TemporaryDirectory() as name:
            root=Path(name);index,kw=self.fixture()
            for a in index.atoms:
                if a['kind']!='image':continue
                asset=root/(a['id']+'.png')
                pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.Rect(0,0,300,
                    350 if a['id']=='first' else 180),0)
                pix.clear_with(235);pix.save(asset);a['asset']=str(asset)
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=kw['exclusions'],
                bold_spans=[],reviewed_figure_order_pages=[1,2],
                reviewed_prose_figure_queue_pages=[1,2]),[],[],dict(title='图后说明',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            row,=[r for r in audit['source_order_layout'] if r['method']=='reviewed_figure_queue_before_prose']
            self.assertEqual(row['group'],'second')
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                targets=[names['source-'+key] for key in ('second','cap2','prose')]
                self.assertEqual(len({r['page'] for r in targets}),1)
                self.assertLess(names['source-first']['page'],targets[0]['page'])
                points=[pymupdf.Point(r['to'])*pdf[r['page']].transformation_matrix for r in targets]
                self.assertLess(points[0].y,points[1].y)
                self.assertLess(points[1].y,points[2].y)
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())


if __name__=='__main__':unittest.main()
