from copy import deepcopy
import unittest
import pymupdf

from book_pipeline.ingestion.missing_margin_references import recover_missing_margin_references


class MissingMarginReferenceTests(unittest.TestCase):
    def sample(self, page, defect='none'):
        page.insert_text((140,160),'The output distribution describes several predictions.',fontsize=10)
        page.insert_text((140,174),'Each prediction is modeled independently.',fontsize=10)
        page.insert_text((465,164),'Output 7.3' if defect == 'unknown' else 'Problem 7.3',
                         fontsize=10 if defect == 'large' else 8,
                         color=(0,0,0) if defect == 'black' else (.2,.4,.6),
                         rotate=90 if defect == 'rotated' else 0)
        blocks = [dict(index=5,type='text',bbox=[.23,.18,.74,.225],content='Saved OCR prose')]
        if defect == 'owned':
            blocks.append(dict(index=9,type='aside_text',bbox=[.77,.19,.94,.225],content='Existing note'))
        if defect == 'ambiguous':
            blocks.append(dict(index=9,type='text',bbox=blocks[0]['bbox'],content='Competing owner'))
        if defect == 'no_column':
            blocks[0]['bbox'][2] = .5
        if defect == 'artwork':
            page.draw_rect((470,151,490,178),color=(1,0,0))
        if defect == 'raster':
            pix=pymupdf.Pixmap(pymupdf.csRGB,(0,0,10,10),False);pix.clear_with(150)
            page.insert_image((470,151,490,178),pixmap=pix)
        return blocks

    def test_recovers_only_unique_unowned_small_colored_reference(self):
        for defect in ['none','unknown','large','black','rotated','owned','ambiguous','no_column','artwork','raster']:
            with self.subTest(defect=defect),pymupdf.open() as pdf:
                p=pdf.new_page(width=600,height=800); blocks=self.sample(p,defect); before=deepcopy(blocks)
                result=recover_missing_margin_references(p,blocks)
                self.assertEqual(blocks,before)
                if defect != 'none':
                    self.assertEqual(result,blocks)
                    continue
                self.assertEqual(len(result),2)
                note=result[0]
                self.assertEqual(note['content'][0]['content'],'Problem 7.3')
                self.assertEqual(note['native_missing_margin_reference']['owner_index'],5)
                self.assertEqual(note['index'],6)
                self.assertEqual(result[1],blocks[0])
                self.assertEqual(recover_missing_margin_references(p,result),result)

    def test_unrelated_colored_prose_and_mixed_label_are_not_added(self):
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800); blocks=self.sample(p,'unknown')
            p.insert_text((465,210),'Problem',fontsize=8,color=(.2,.4,.6))
            p.insert_text((499,210),' 7.4',fontsize=8,color=(.7,.1,.1))
            self.assertEqual(recover_missing_margin_references(p,blocks),blocks)

    def test_reference_already_embedded_in_prose_or_wrong_box_is_not_duplicated(self):
        for label in ['Problem 7.3','习题7.3']:
            for misplaced in [False,True]:
                with self.subTest(label=label,misplaced=misplaced),pymupdf.open() as pdf:
                    p=pdf.new_page(width=600,height=800); blocks=self.sample(p)
                    if misplaced:
                        blocks.append(dict(index=9,type='aside_text',bbox=[.1,.4,.2,.5],
                                           content=[dict(type='text',content=label)]))
                    else:
                        blocks[0]['content']=[dict(type='text',content='Saved prose '+label)]
                    self.assertEqual(recover_missing_margin_references(p,blocks),blocks)


if __name__ == '__main__':
    unittest.main()
