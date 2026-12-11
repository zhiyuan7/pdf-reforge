from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.image_rows import detect_image_rows,recover_horizontal_images
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.config import load_config,executable


class ReviewedStackedPanelTests(unittest.TestCase):
    def source(self,root):
        path=root/'original.pdf';atoms=[]
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            for n,(top,bottom) in enumerate([(140,280),(300,430)]):
                group=str(n);label=chr(97+n)+')'
                page.draw_rect((80,top+10,400,bottom),fill=(.2,.5,.8))
                page.insert_text((80,top+5),label,fontsize=10)
                image=root/f'image-{n}.png';page.get_pixmap(clip=pymupdf.Rect(75,top-8,405,bottom)).save(image)
                atoms.extend([dict(id='label'+group,group=group,page=0,kind='text',role='image_caption',block_type='image',content=label,length=2,bbox=[.15,(top-8)/700,.19,(top+6)/700],extraction_method='ocr'),dict(id='image'+group,group=group,page=0,kind='image',role='image_body',block_type='image',content='',length=1,bbox=[.15,(top-8)/700,.81,bottom/700],asset=str(image),extraction_method='ocr')])
            pdf.save(path)
        text='图3.2 两行面板共用一条完整的中文图注。'
        atoms.append(dict(id='caption',group='1',page=0,kind='text',role='image_caption',block_type='image',content=text,length=len(text),bbox=[.2,.62,.8,.66],extraction_method='ocr'))
        return SourceIndex(dict(source_pdf=str(path),source_page_count=1,atoms=atoms,translation=dict(provider='deepseek')))

    def test_reviewed_crop_keeps_panels_once_and_caption_searchable(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);i=self.source(root);before=deepcopy(i.source)
            self.assertEqual(detect_image_rows(i),[])
            rows=detect_image_rows(i,reviewed_pages=[1]);self.assertEqual(len(rows),1)
            self.assertTrue(rows[0]['reviewed_panel_stack'])
            audit=write_project(i,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],reviewed_figure_order_pages=[1]),[],[],dict(title='Panels',author=''),{**load_config(),'float_assets':True},root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                self.assertEqual(len(pdf),1)
                self.assertEqual(sum(len(p.get_image_info()) for p in pdf),1)
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('完整的中文图注'),1)
                self.assertNotIn('a)',text);self.assertNotIn('b)',text)
                self.assertTrue(all('source-'+a['id'] in pdf.resolve_names() for a in i.atoms))
            self.assertTrue(audit['coverage_complete']);self.assertEqual(i.source,before)

    def test_ambiguous_or_unreviewed_pages_keep_original_objects(self):
        for defect in ['unreviewed','body','separate_caption','gap','duplicate','unknown','edited','registry']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                root=Path(name);i=self.source(root);atoms=i.atoms
                if defect=='body':atoms[0]['role']='text'
                if defect=='separate_caption':atoms.insert(2,dict(atoms[-1],id='another-caption',group='0',bbox=[.2,.4,.8,.42]))
                if defect=='gap':atoms[3]['bbox'][1]=.54
                if defect=='duplicate':atoms[2]['content']='a)'
                if defect=='unknown':atoms[0]['recovery_issue']='unreviewed'
                i=SourceIndex(i.source)
                registry=[dict(kind='theorem',lo=0,hi=i.prefix[-1])] if defect=='registry' else []
                rows=recover_horizontal_images(i,registry,root/'latex',['label0'] if defect=='edited' else [],reviewed_pages=[] if defect=='unreviewed' else [1])
                self.assertFalse(any(r.get('reviewed_panel_stack') for r in rows.values()))
