"""An OCR prose role cannot separate a proven lateral caption from its figure."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_lateral import side_caption_rows


class LateralProseCaptionTests(unittest.TestCase):
    def source(self, root, *, caption_first=False, bold=True, label='Figure 3.8'):
        source=root/'source.pdf';asset=root/'image.png'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            p.draw_rect((60,160,270,280),fill=(.8,.9,.9))
            p.insert_text((310,170),label,fontname='hebo' if bold else 'helv',fontsize=10)
            p.insert_text((310,185),'Complete original caption.',fontsize=10)
            p.insert_text((310,200),'It includes the explanation.',fontsize=10)
            p.get_pixmap(clip=(60,160,270,280)).save(asset);pdf.save(source)
        image=dict(id='image',group='image',kind='image',role='image_body',block_type='image',
            content='',length=1,asset=str(asset),page=0,bbox=[.1,.2,.45,.35],extraction_method='ocr')
        caption=dict(id='caption',group='caption',kind='text',role='text',block_type='text',
            content='图3.8 完整中文图注。',length=len('图3.8 完整中文图注。'),page=0,
            bbox=[.515,.2,.86,.27],extraction_method='ocr')
        return SourceIndex(dict(source_pdf=str(source),source_page_count=1,
            atoms=[caption,image] if caption_first else [image,caption]))

    def test_both_serialization_orders_retain_atoms_and_lateral_owner(self):
        for first in [False,True]:
            with self.subTest(first=first),tempfile.TemporaryDirectory() as name:
                i=self.source(Path(name),caption_first=first);before=deepcopy(i.source)
                row,=side_caption_rows(i,pages=[1])
                self.assertEqual(row['caption_atoms'],['caption'])
                self.assertEqual(row['source_label'],'Figure 3.8')
                self.assertEqual((row['lo'],row['hi']),(0,i.prefix[-1]))
                self.assertEqual(i.source,before)

    def test_review_live_label_geometry_ownership_and_edits_are_required(self):
        for defect in ['scope','bold','number','mention','missing','role','heading','edit',
                       'overlap','distant','page','unknown','intervening','ambiguous']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                i=self.source(Path(name),bold=defect!='bold',
                    label='Figure 3.9' if defect=='number' else 'See figure 3.8' if defect=='mention' else 'Figure 3.8')
                image,caption=i.atoms
                if defect=='missing':i.source['source_pdf']='absent.pdf'
                if defect=='role':caption['role']='aside_text'
                if defect=='overlap':caption['bbox'][0]=.4
                if defect=='distant':caption['bbox'][0]=.7
                if defect=='page':caption['page']=1
                if defect=='unknown':caption['recovery_issue']='unverified'
                if defect=='intervening':
                    other=dict(caption,id='other',group='other',content='Independent body.',length=17)
                    i=SourceIndex({**i.source,'atoms':[image,other,caption]})
                if defect=='ambiguous':
                    other=dict(image,id='other',group='other')
                    i=SourceIndex({**i.source,'atoms':[image,caption,other]})
                rows=side_caption_rows(i,pages=[] if defect=='scope' else [1],
                    registry=[dict(lo=0,hi=1,kind='section')] if defect=='heading' else [],
                    changed=['caption'] if defect=='edit' else [])
                self.assertEqual(rows,[])

    def test_compiled_prose_caption_is_a_single_searchable_lateral_unit(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);i=self.source(root,caption_first=True);project=root/'latex'
            audit=write_project(i,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_figure_order_pages=[1]),[],[],dict(title='图文归属',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();self.assertEqual(names['source-image']['page'],names['source-caption']['page'])
                p=pdf[names['source-image']['page']];image=p.get_image_info()[0]['bbox'];caption=p.search_for('完整中文图注')[0]
                self.assertGreater(caption.x0,image[2]);self.assertLess(caption.y0,image[3])
                self.assertEqual(''.join(p.get_text() for p in pdf).count('完整中文图注'),1)
