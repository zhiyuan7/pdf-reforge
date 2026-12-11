from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.native_margin_images import recover_native_margin_images


class NativeMarginImageTests(unittest.TestCase):
    def sample(self, page, defect):
        page.insert_text((140,160),'The output distribution describes several predictions.',fontsize=10)
        page.insert_text((140,174),'Each prediction is modeled independently.',fontsize=10)
        color = (0,0,0) if defect == 'black' else (.2,.4,.6)
        page.insert_text((465,164),'Output signal' if defect == 'label' else 'Appendix C.2',
                         fontsize=10 if defect == 'large' else 8,color=color)
        page.insert_text((465,174),'Independence',fontsize=8,color=color)
        if defect == 'artwork':
            page.draw_rect((470,151,490,178),color=(1,0,0))
        if defect == 'raster':
            pix=pymupdf.Pixmap(pymupdf.csRGB,(0,0,10,10),False);pix.clear_with(150)
            page.insert_image((470,151,490,178),pixmap=pix)
        main = dict(index=0,type='text',bbox=[.23,.18,.74,.225],content='Output prose')
        note = dict(index=1,type='image',bbox=[.77,.19,.94,.225],
                    content=[dict(type='image_body',content='',image_path='note.png')])
        if defect == 'clipped':note['bbox'][2]=.85
        if defect == 'no_column':main['bbox'][2]=.5
        blocks=[main,note]
        if defect == 'duplicate':blocks.append(dict(index=2,type='text',bbox=note['bbox'],content='Same text'))
        return blocks

    def test_recovers_only_live_independent_colored_margin_prose(self):
        for defect in ['none','black','large','artwork','raster','clipped','no_column','duplicate','label']:
            with self.subTest(defect=defect),pymupdf.open() as d:
                p=d.new_page(width=600,height=800);blocks=self.sample(p,defect);before=deepcopy(blocks)
                result=recover_native_margin_images(p,blocks)
                self.assertEqual(blocks,before)
                self.assertEqual(result[1]['type'],'aside_text' if defect=='none' else 'image')
                if defect=='none':
                    self.assertEqual(result[1]['content'][0]['content'],'Appendix C.2\nIndependence')
                    self.assertEqual(result[1]['native_margin_image']['original_content'],before[1]['content'])
                    self.assertEqual(result[1]['native_margin_image']['column_witnesses'],[0])

    def test_empty_image_and_plain_body_crop_remain_images(self):
        with pymupdf.open() as d:
            p=d.new_page(width=600,height=800)
            blocks=[dict(index=0,type='image',bbox=[.1,.1,.8,.6],content=[])]
            self.assertEqual(recover_native_margin_images(p,blocks),blocks)

    def test_native_page_exports_translatable_note_and_keeps_original_crop(self):
        from book_pipeline.ingestion.native import native_page,spans_for
        with pymupdf.open() as d, TemporaryDirectory() as name:
            p=d.new_page(width=600,height=800);blocks=self.sample(p,'none')
            spans=spans_for(p)
            layout=dict(blocks=[dict(type=b['type'],bbox=b['bbox'],parts=[dict(
                kind='text',spans=[s['id'] for s in spans if
                    (s['bbox'][0]>.75)==(b['type']=='image')])]) for b in blocks])
            class Client:
                def ask(self,task,*args,**kwargs):
                    if task != 'native-page-layout':
                        raise AssertionError(task)
                    kwargs['validator'](layout)
                    return deepcopy(layout)
            result=native_page(p,spans,Client(),Path(name),72)
            note=result['blocks'][1]
            self.assertEqual(note['type'],'aside_text')
            self.assertEqual(note['content'][0]['content'],'Appendix C.2\nIndependence')
            crop=note['native_margin_image']['original_content'][0]['image_path']
            self.assertTrue((Path(name)/crop).is_file())


if __name__ == '__main__':
    unittest.main()
