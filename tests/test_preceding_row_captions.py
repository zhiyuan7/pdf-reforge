from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.stacked_figures import preceding_row_captions, stacked_figure_floats


class PrecedingRowCaptionTests(unittest.TestCase):
    def test_translated_preceding_caption_is_searchable_and_keeps_its_upper_figure(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);source=root/'source.pdf';asset=root/'asset.png'
            specs=[('upper0','upper0','image','image_body','',[.1,.15,.4,.25]),
                   ('upper1','upper1','image','image_body','',[.42,.15,.72,.25]),
                   ('cap','lower0','text','image_caption','图2.1 中文前图完整译注：',[.15,.28,.68,.34]),
                   ('math','lower0','math','image_caption','s_t',[.15,.28,.68,.34]),
                   ('tail','lower0','text','image_caption','为当前状态。',[.15,.28,.68,.34]),
                   ('panel','lower0','text','image_caption','a)',[.08,.39,.1,.405]),
                   ('lower0','lower0','image','image_body','',[.1,.4,.4,.5]),
                   ('lower1','lower1','image','image_body','',[.42,.4,.72,.5]),
                   ('cap2','lower1','text','image_caption','图2.2 中文后图独立译注。',[.15,.53,.68,.58])]
            with pymupdf.open() as pdf:
                page=pdf.new_page(width=500,height=700)
                for _,_,kind,_,_,box in specs:
                    if kind=='image':page.draw_rect(pymupdf.Rect(*(v*(500 if i%2==0 else 700) for i,v in enumerate(box))))
                page.insert_text((75,210),'Figure 2.1 Original caption must remain outside the lower crop.')
                page.insert_text((40,282),'a)')
                pdf.save(source);page.get_pixmap().save(asset)
            atoms=[dict(id=key,group=group,page=0,kind=kind,role=role,block_type='image',
                        content=text,length=max(1,len(text)),bbox=box,asset=str(asset),extraction_method='ocr')
                   for key,group,kind,role,text,box in specs]
            index=SourceIndex(dict(atoms=atoms,source_pdf=str(source),source_page_count=1,
                                   translation=dict(provider='deepseek',target_language='zh')))
            before=deepcopy(index.source)
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Translated preceding caption',author=''),
                {**load_config(),'float_assets':True},root/'latex',sample_mode=True)
            self.assertEqual(index.source,before)
            rows=[r for r in audit['source_order_layout'] if r['method']=='horizontal_source_image_row']
            lower=next(r for r in rows if 'lower0' in r['images'])
            self.assertEqual(lower['preceding_caption_members'],['cap','math','tail'])
            self.assertNotIn('cap',lower['members']);self.assertIn('panel',lower['members'])
            self.assertGreater(lower['bbox'][1],.34)
            moved=next(r for r in audit['source_order_layout'] if r['method']=='preceding_image_row_caption')
            self.assertEqual(moved['captions'],['cap','math','tail'])
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('中文前图完整译注'),1)
                self.assertEqual(text.count('中文后图独立译注'),1)
                self.assertTrue(all('source-'+a['id'] in pdf.resolve_names() for a in atoms))

    def test_recovered_equation_and_panel_labels_do_not_block_caption_ownership(self):
        index,floats,rows=self.source()
        index.atoms[3].update(kind='display_math',role='equation',content='G')
        # The complete recovered row owns the equation at its source position.
        moved,changes=preceding_row_captions(index,floats,rows)
        self.assertEqual(changes[0]['captions'],['cap1'])
        self.assertEqual(moved['g2'][1],index.prefix[5])

    def source(self):
        atoms = []
        for n, box in enumerate(([.1,.2,.4,.3],[.42,.2,.72,.3],
                                 [.1,.31,.4,.41],[.42,.31,.72,.41])):
            atoms.append(dict(id=f'i{n}', group=f'g{n}', page=0, kind='image',
                role='image_body', block_type='image', content='', length=1,
                extraction_method='ocr', bbox=box))
        for key, kind, role, text, box in [
                ('cap1','text','image_caption','Figure 2.1 Shared upper panels.',[.15,.43,.68,.47]),
                ('next','image','image_body','',[.1,.51,.72,.68]),
                ('cap2','text','image_caption','Figure 2.2 Independent lower figure.',[.15,.70,.68,.74])]:
            atoms.append(dict(id=key,group='mixed',page=0,kind=kind,role=role,
                block_type='image',content=text,length=max(1,len(text)),
                extraction_method='ocr',bbox=box))
        index=SourceIndex(dict(atoms=atoms,source_page_count=1))
        floats={'g0':(0,2,'figure'),'g2':(2,4,'figure'),
                'mixed':(4,index.prefix[-1],'figure')}
        rows={f'i{n}':dict(members=[f'i{n}',f'i{n+1}'],
                 bbox=[.1,.2+n*.055,.72,.3+n*.055]) for n in (0,2)}
        return index,floats,rows

    def test_caption_prefix_moves_then_complete_rows_share_one_float(self):
        index,floats,rows=self.source(); before=deepcopy(index.source)
        result,changes=preceding_row_captions(index,floats,rows)
        self.assertEqual(changes[0]['captions'],['cap1'])
        self.assertEqual(result['mixed'][0],index.prefix[5])
        self.assertEqual(result['g2'][1],index.prefix[5])
        stacks=stacked_figure_floats(index,result,image_rows=rows)
        self.assertEqual(len(stacks),1)
        self.assertEqual(stacks[0]['images'],['i0','i1','i2','i3'])
        self.assertEqual(stacks[0]['hi'],index.prefix[5])
        self.assertEqual(index.source,before)
        self.assertEqual(floats['mixed'][0],4)

    def test_ambiguous_or_unowned_prefix_stays_in_original_group(self):
        for defect in ('page','above','overlap','column','gap','body','recovery','panel',
                       'missing','no_row','barrier','skip','prose_between','row_caption','closer_to_next'):
            with self.subTest(defect=defect):
                index,floats,rows=self.source(); cap=index.atoms[4];barriers=[];skipped=[]
                if defect=='page':cap['page']=1
                if defect=='above':cap['bbox']=[.15,.1,.68,.15]
                if defect=='overlap':cap['bbox']=[.15,.49,.68,.54]
                if defect=='column':cap['bbox']=[.8,.43,.99,.47]
                if defect=='gap':cap['bbox']=[.15,.495,.68,.50]
                if defect=='body':cap['role']='text'
                if defect=='recovery':cap['recovery_issue']='unreviewed'
                if defect=='panel':cap['source_panel']='panel'
                if defect=='missing':cap['bbox']=None
                if defect=='no_row':rows={}
                if defect=='barrier':barriers=[4]
                if defect=='skip':skipped=[(4,5,'excluded')]
                if defect=='prose_between':floats['g2']=(2,3,'figure')
                if defect=='row_caption':index.atoms[3]['kind']='text'
                if defect=='closer_to_next':cap['bbox']=[.15,.465,.68,.50]
                result,changes=preceding_row_captions(index,floats,rows,barriers,skipped)
                self.assertEqual(result,floats);self.assertEqual(changes,[])

    def test_compiled_figures_keep_distinct_captions_and_all_source_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index,_,_=self.source();source=root/'source.pdf';asset=root/'image.png'
            pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.IRect(0,0,200,70),False)
            pix.clear_with(160);pix.save(asset)
            with pymupdf.open() as pdf:
                page=pdf.new_page(width=500,height=700)
                for a in index.atoms:
                    if a['kind']=='image':
                        a['asset']=str(asset)
                        page.insert_image(pymupdf.Rect(*(v*(500 if n%2==0 else 700)
                            for n,v in enumerate(a['bbox']))),filename=str(asset))
                pdf.save(source)
            index.source['source_pdf']=str(source)
            cfg=load_config();cfg['float_assets']=True
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Caption ownership',author=''),cfg,root/'latex',sample_mode=True)
            tex=''.join(p.read_text() for p in (root/'latex/chapters').glob('*.tex'))
            self.assertEqual(tex.count(r'\begin{figure}'),2)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(all('source-'+a['id'] in names for a in index.atoms))
                text=''.join(p.get_text() for p in pdf)
                for label in ('Shared upper panels.','Independent lower figure.'):
                    self.assertEqual(text.count(label),1)
                floats=[r for r in audit['source_order_layout'] if r['method']=='deferred_asset_float']
                self.assertEqual(len(floats),2)
                self.assertEqual(floats[0]['hi'],index.prefix[5])
                self.assertEqual(floats[1]['lo'],index.prefix[5])
