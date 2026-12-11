"""Reviewed OCR fallback boxes retain vector ink from the original page."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.figure_recovery import recover_native_vector_labels


class ReviewedOCRVectorLabelsTests(unittest.TestCase):
    def test_clipped_label_is_recovered_only_with_review_and_live_evidence(self):
        for defect in ('none', 'unreviewed', 'raster', 'edited', 'owned_text', 'unknown'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root=Path(directory);source=root/'source.pdf'
                with pymupdf.open() as pdf:
                    page=pdf.new_page(width=500,height=700)
                    if defect!='raster':
                        page.insert_text((100,450),'A native caption below the picture.')
                    # Filled glyph is bisected by the OCR image boundary.
                    page.draw_rect((197,150,203,157),fill=(0,0,0))
                    page.draw_rect((205,147,208,160),fill=(0,0,0))
                    page.draw_rect((210,162,390,310))
                    pdf.save(source)
                atom=dict(id='image',group='figure',page=0,kind='image',role='image_body',
                          block_type='image',content='',length=1,extraction_method='ocr',
                          bbox=[.4,.21,.8,.45])
                if defect=='unknown':atom['extraction_method']='other'
                atoms=[atom]
                if defect=='owned_text':
                    atoms.append(dict(atom,id='text',group='text',kind='text',role='text',
                                      content='Owned',length=5,bbox=[.39,.21,.41,.23]))
                index=SourceIndex(dict(source_pdf=str(source),atoms=atoms))
                before=deepcopy(index.source)
                result=recover_native_vector_labels(index,root/'out',
                    ['image'] if defect=='edited' else [],
                    reviewed_pages=[] if defect=='unreviewed' else [1])
                self.assertEqual(index.source,before)
                if defect!='none':
                    self.assertNotIn('image',result)
                    continue
                row=result['image'];self.assertLess(row['bbox'][0],197/500)
                self.assertGreaterEqual(row['bbox'][3],atom['bbox'][3])
                pix=pymupdf.Pixmap(row['asset']);b=row['bbox']
                x=int((198/500-b[0])/(b[2]-b[0])*pix.width)
                y=int((153/700-b[1])/(b[3]-b[1])*pix.height)
                self.assertLess(sum(pix.pixel(x,y)[:3]),100)
