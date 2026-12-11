from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.figure_queue import captured_formula_figure_breaks
from book_pipeline.publishing.latex import write_project


class CapturedFormulaFigureQueueTests(unittest.TestCase):
    def fixture(self):
        atoms=[]
        for key, page, kind, role, text in [
            ('first',0,'image','image_body',''),
            ('caption1',0,'text','image_caption','图1 原有图注'),
            ('footer',0,'text','footer','页脚'),
            ('header',1,'text','header','页眉'),
            ('second',1,'image','image_body',''),
            ('caption2',1,'text','image_caption','图2 原有图注'),
            ('continuation',1,'text','text','跨页续句保持在原段。'),
            ('intro',1,'text','text','我们用如下公式定义这个完整的函数：'),
            ('note',1,'text','aside_text','习题3.1'),
            ('formula',1,'display_math','equation','L=x^2'),
        ]:
            atoms.append(dict(id=key,group=key,page=page,kind=kind,role=role,
                block_type=role,content=text,length=max(1,len(text)),bbox=[.15,.2,.8,.4]))
        index=SourceIndex(dict(atoms=atoms))
        def span(key):
            n=index.ids[key];return index.prefix[n:n+2]
        return index, dict(
            floats=dict(first=(*span('first')[:1],span('caption1')[1],'figure'),
                        second=(*span('second')[:1],span('caption2')[1],'figure')),
            wrapped=[dict(method='explicit_geometric_side_note',page=2,
                lo=span('intro')[0],hi=span('formula')[1],main_range=span('intro'),
                note_ranges=[span('note')],following_range=span('formula'))],
            exclusions=[dict(zip(('lo','hi'),span(k))) for k in ('footer','header')],
            continuations=[dict(method='native_sentence_across_figures',
                moved_range=span('continuation'))], pages=[1,2])

    def test_drains_prior_figure_before_last_figure_and_captured_definition(self):
        index,kw=self.fixture();before=deepcopy(index.source)
        row,=captured_formula_figure_breaks(index,**kw)
        self.assertEqual(row['group'],'second')
        self.assertEqual(row['previous_group'],'first')
        self.assertEqual(row['following_range'],kw['wrapped'][0]['main_range'])
        self.assertEqual(index.source,before)

    def test_unknown_prose_scope_structure_and_edits_preserve_existing_flow(self):
        for defect in ('scope','unknown_continuation','unknown_footer','heading',
                       'no_formula','no_note','wrong_page','noncolon','same_page',
                       'table','caption_body','edited','recovery','panel','missing_box'):
            with self.subTest(defect=defect):
                index,kw=self.fixture()
                if defect=='scope':kw['pages']=[2]
                if defect=='unknown_continuation':kw['continuations']=[]
                if defect=='unknown_footer':kw['exclusions']=kw['exclusions'][1:]
                if defect=='heading':kw['barriers']=[index.prefix[index.ids['intro']]]
                if defect=='no_formula':kw['wrapped'][0].pop('following_range')
                if defect=='no_note':kw['wrapped'][0]['note_ranges']=[]
                if defect=='wrong_page':kw['wrapped'][0]['page']=3
                if defect=='noncolon':index.atoms[index.ids['intro']]['content']='这是一个独立的段落。'
                if defect=='same_page':
                    for atom in index.atoms:atom['page']=1
                if defect=='table':kw['floats']['first']=(*kw['floats']['first'][:2],'table')
                if defect=='caption_body':index.atoms[index.ids['caption2']]['role']='text'
                if defect=='edited':kw['changed']=['formula']
                if defect=='recovery':index.atoms[index.ids['second']]['recovery_issue']='ambiguous'
                if defect=='panel':index.atoms[index.ids['second']]['source_panel']={'id':'panel'}
                if defect=='missing_box':index.atoms[index.ids['second']]['bbox']=None
                self.assertEqual(captured_formula_figure_breaks(index,**kw),[])

    def test_changed_figure_caption_or_definition_cannot_trigger_new_break(self):
        for key in ('first','caption1','second','caption2','intro','note','formula'):
            with self.subTest(atom=key):
                index,kw=self.fixture();kw['changed']=[key]
                self.assertEqual(captured_formula_figure_breaks(index,**kw),[])

    def test_pdf_keeps_final_figure_caption_and_noted_formula_on_one_text_page(self):
        with TemporaryDirectory() as name:
            root=Path(name);atoms=[]
            for key,page,kind,role,text,box in [
                ('body',0,'text','text','这里说明完整的模型背景和训练条件。'*50,[.15,.1,.78,.4]),
                ('first',0,'image','image_body','',[.15,.42,.78,.88]),
                ('cap1',0,'text','image_caption','图1 前一幅完整图像。',[.15,.9,.78,.94]),
                ('second',1,'image','image_body','',[.15,.15,.78,.42]),
                ('cap2',1,'text','image_caption','图2 后一幅完整图像及其独立说明。',[.15,.44,.78,.48]),
                ('intro',1,'text','text','我们在这里定义完整的目标函数，并用如下公式表示：',[.15,.6,.78,.65]),
                ('note',1,'text','aside_text','习题3.1',[.82,.62,.94,.65]),
                ('formula',1,'display_math','equation',r'L[x]=x^2\tag{3.1}',[.3,.67,.78,.72]),
            ]:
                atom=dict(id=key,group=key,page=page,kind=kind,role=role,
                    block_type='image' if kind=='image' else role,content=text,
                    length=max(1,len(text)),bbox=box,extraction_method='native')
                if kind=='image':
                    asset=root/(key+'.png')
                    pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.Rect(0,0,300,350 if key=='first' else 180),0)
                    pix.clear_with(235);pix.save(asset);atom['asset']=str(asset)
                atoms.append(atom)
            index=SourceIndex(dict(atoms=atoms,source_page_count=2))
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_figure_order_pages=[1,2]),[],[],dict(title='连续图与公式',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            row,=[r for r in audit['source_order_layout']
                   if r['method']=='reviewed_figure_queue_before_captured_formula']
            self.assertEqual(row['group'],'second')
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                targets=[names['source-'+key] for key in ('second','cap2','intro','note','formula')]
                self.assertEqual(len({r['page'] for r in targets}),1)
                page=pdf[targets[0]['page']]
                text=page.get_text()
                self.assertEqual(text.count('后一幅完整图像'),1)
                self.assertEqual(text.count('完整的目标函数'),1)
                self.assertEqual(text.count('习题3.1'),1)
                self.assertLess(names['source-first']['page'],targets[0]['page'])


if __name__=='__main__':unittest.main()
