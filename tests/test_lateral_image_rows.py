"""A complete side caption must not be baked into a shared multi-panel crop."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.image_rows import reviewed_lateral_row_caption
from book_pipeline.publishing.latex import write_project


class LateralImageRowTests(unittest.TestCase):
    def source(self, root, left=True, bold=True):
        path=root/'source.pdf';asset=root/'image.png'
        c=[.1,.2,.4,.4] if left else [.65,.2,.95,.4]
        images=([.45,.2,.66,.42],[.67,.2,.76,.42]) if left else ([.1,.2,.31,.42],[.32,.2,.41,.42])
        # Right-caption geometry needs the same bounded gutter as the left.
        if not left:c=[.46,.2,.76,.4]
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            p.insert_text((c[0]*600+2,170),'Figure A.7',fontname='hebo' if bold else 'helv',fontsize=10)
            p.insert_text((c[0]*600+2,190),'Original caption should stay searchable.',fontsize=9)
            for b in images:p.draw_rect(pymupdf.Rect([v*d for v,d in zip(b,[600,800]*2)]),fill=(.8,.5,.3))
            p.get_pixmap().save(asset);pdf.save(path)
        def atom(key,kind,role,text,box,group):return dict(id=key,kind=kind,role=role,content=text,
            length=max(1,len(text)),bbox=list(box),group=group,page=0,block_type='image',
            asset=str(asset),extraction_method='ocr')
        atoms=[atom('first','image','image_body','',images[0],'g0'),
               atom('cap','text','image_caption','图A.7 完整中文侧置图注。',c,'g1'),
               atom('math','math','image_caption',r'P(x)',c,'g1'),
               atom('tail','text','image_caption','概率分布。',c,'g1'),
               atom('second','image','image_body','',images[1],'g1')]
        return SourceIndex(dict(source_pdf=str(path),source_page_count=1,atoms=atoms,
            translation=dict(provider='deepseek',target_language='zh')))

    def test_caption_proof_requires_review_geometry_original_label_and_no_conflicts(self):
        for defect in ['scope','bold','number','overlap','edit','semantic','other_prose','noncontiguous','missing','exclusion','intervening','foreign_ink']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                i=self.source(Path(name),bold=defect!='bold');atoms=i.atoms
                if defect=='number':atoms[1]['content']='图A.8 错误编号。'
                if defect=='overlap':
                    for a in atoms[1:4]:a['bbox'][2]=.5
                if defect=='other_prose':atoms[2]['role']='text'
                if defect=='noncontiguous':atoms[1],atoms[0]=atoms[0],atoms[1];i=SourceIndex({**i.source,'atoms':atoms})
                if defect=='missing':i.source['source_pdf']='absent.pdf'
                if defect in {'intervening','foreign_ink'}:
                    other=dict(atoms[1],id='other',group='other',role='text',content='Independent prose.',
                        bbox=[.5,.25,.6,.35] if defect=='foreign_ink' else [.8,.6,.9,.7])
                    new=deepcopy(atoms);new.insert(1,other);i=SourceIndex({**i.source,'atoms':new})
                rows=reviewed_lateral_row_caption(i,[a for a in i.atoms if a['kind']=='image'],[a for a in i.atoms if a['id']!='other'],
                    registry=[dict(lo=0,hi=i.prefix[-1],kind='example')] if defect=='semantic' else [],
                    changed=['cap'] if defect=='edit' else [],
                    exclusions=[dict(lo=1,hi=2)] if defect=='exclusion' else [],pages=[] if defect=='scope' else [1])
                self.assertIsNone(rows)

    def test_compiled_caption_is_searchable_beside_complete_panels_with_single_anchors(self):
        for left in [True,False]:
            with self.subTest(left=left),tempfile.TemporaryDirectory() as name:
                root=Path(name);i=self.source(root,left);before=deepcopy(i.source)
                audit=write_project(i,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                    reviewed_figure_order_pages=[1]),[],[],dict(title='图注复核',author=''),
                    {**load_config(),'float_assets':True},root/'latex',sample_mode=True)
                row=next(r for r in audit['source_order_layout'] if r['method']=='horizontal_source_image_row')
                self.assertEqual(row['lateral_caption']['members'],['cap','math','tail'])
                self.assertEqual(row['raster_members'],['first','second']);self.assertEqual(i.source,before)
                if left:self.assertGreater(row['bbox'][0],.4)
                else:self.assertLess(row['bbox'][2],.46)
                result=compile_project(root/'latex',{t:executable(t) for t in ['xelatex','latexmk']})
                self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
                with pymupdf.open(root/'latex/main.pdf') as pdf:
                    names=pdf.resolve_names();self.assertEqual(len({names['source-'+a['id']]['page'] for a in i.atoms}),1)
                    p=pdf[names['source-cap']['page']];cap=p.search_for('完整中文侧置图注')[0]
                    image=p.get_image_info()[0]['bbox']
                    self.assertLess(cap.x1,image[0]) if left else self.assertGreater(cap.x0,image[2])
                    self.assertLess(cap.y0,image[3]);self.assertEqual(''.join(p.get_text() for p in pdf).count('完整中文侧置图注'),1)
                    tex=''.join(p.read_text() for p in (root/'latex/chapters').glob('*.tex'))
                    for a in i.atoms:self.assertEqual(tex.count('source-'+a['id']+'}'),1)

    def test_formula_introduction_passes_only_the_complete_proved_lateral_row(self):
        from book_pipeline.publishing.image_rows import recover_horizontal_images
        from book_pipeline.publishing.formula_flow import formula_flow_rows
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);base=self.source(root);path=root/'two-page.pdf'
            with pymupdf.open() as pdf, pymupdf.open(base.source['source_pdf']) as figure:
                p=pdf.new_page(width=600,height=800)
                p.insert_text((60,660),'This density must satisfy:',fontsize=10)
                pdf.insert_pdf(figure);pdf.save(path)
            intro=dict(id='intro',group='intro',kind='text',role='text',block_type='text',
                content='这个密度必须满足：',length=9,bbox=[.1,.8,.8,.84],page=0,extraction_method='native')
            atoms=deepcopy(base.atoms)
            for a in atoms:a['page']=1
            eq=dict(intro,id='eq',group='eq',kind='display_math',role='equation',
                block_type='equation',content='a=1',length=3,bbox=[.3,.46,.8,.5],page=1)
            i=SourceIndex({**base.source,'source_pdf':str(path),'atoms':[intro,*atoms,eq],'source_page_count':2})
            before=deepcopy(i.source)
            recovered=recover_horizontal_images(i,[],root/'recovered',reviewed_pages=[2])
            row,=formula_flow_rows(i,pages=[1,2],image_rows=recovered.values())
            self.assertEqual(row['prefix_atoms'],['intro']);self.assertEqual(row['following'],'eq')
            self.assertEqual(set(row['figures']),{'first','second'});self.assertEqual(i.source,before)
            self.assertEqual(formula_flow_rows(i,pages=[1,2]),[])
            for kwargs in [dict(pages=[2]),dict(pages=[1,2],changed=['cap']),
                           dict(pages=[1,2],registry=[dict(lo=0,hi=i.prefix[1],kind='theorem')])]:
                self.assertEqual(formula_flow_rows(i,image_rows=recovered.values(),**kwargs),[])
            project=root/'latex'
            audit=write_project(i,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_formula_flow_pages=[1,2],reviewed_figure_order_pages=[2]),[],[],
                dict(title='整页分页复核',author=''),{**load_config(),'float_assets':True},
                project,sample_mode=True)
            chapter=next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\noindent Padding\\par\\vspace*{\\dimexpr\\textheight-230pt\\relax}\n\\suppressfloats[t]\n'+chapter.read_text())
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            flow=next(r for r in audit['source_order_layout'] if r['method']=='reviewed_formula_unit_after_figure')
            self.assertTrue(flow['complete_lateral_formula_group'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();page=names['source-intro']['page']
                self.assertEqual({names['source-'+a['id']]['page'] for a in i.atoms},{page})
                self.assertGreater(page,0)
                body=pdf[page];image=body.get_image_info()[0]['bbox']
                intro_box=body.search_for('这个密度必须满足')[0]
                self.assertLess(image[3],intro_box.y0)
                from unicodedata import normalize
                equation_glyphs=[c for t in body.get_texttrace() for c in t['chars']
                    if normalize('NFKC',chr(c[0]))=='a']
                self.assertEqual(len(equation_glyphs),1)
                self.assertLess(intro_box.y1,equation_glyphs[0][3][1])
                self.assertEqual(''.join(p.get_text() for p in pdf).count('这个密度必须满足'),1)
                tex=chapter.read_text()
                for a in i.atoms:self.assertEqual(tex.count('source-'+a['id']+'}'),1)
