from copy import deepcopy
import unittest

import pymupdf

from book_pipeline.ingestion.reading_order import (
    order_native_single_column_blocks, order_native_body_after_leading_figure)


class NativeReadingOrderTests(unittest.TestCase):
    def figure_page(self, page):
        page.insert_text((80,105),'Figure 3.4 A complete leading illustration.',fontsize=9)
        rows=[dict(index=0,type='image',bbox=[.15,.03,.8,.1],content=[]),
              dict(index=1,type='image_caption',bbox=[.15,.13,.85,.16],
                   content=[dict(type='text',content='Figure 3.4 A caption.')])]
        for i,(y,kind,text,x) in enumerate([
                (150,'text','the number of inputs, so the model shares parameters.',80),
                (195,'paragraph_title','3.4.2 Matrix form',45),
                (230,'text','Store the inputs as columns in the matrix.',80),
                (270,'equation','V = A X',160)],2):
            page.insert_text((x,y),text,fontsize=10)
            rows.append(dict(index=i,type=kind,bbox=[x/500,(y-12)/700,.9,(y+4)/700],
                             content=[dict(type=kind,content=text)]))
        return rows

    def test_displaced_continuation_returns_before_numbered_heading_below_figure(self):
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700);rows=self.figure_page(page)
            mixed=rows[:2]+rows[3:]+[rows[2]];before=deepcopy(mixed)
            ordered=order_native_body_after_leading_figure(mixed,page)
            self.assertEqual(ordered,rows)
            self.assertTrue(all(a is b for a,b in zip(ordered,rows)))
            self.assertEqual(mixed,before)
            # The original API keeps its original column restriction. Only
            # the figure wrapper independently proves the numbered title.
            self.assertIsNone(order_native_single_column_blocks(rows[2:],page))

    def test_figure_body_order_abstains_on_layout_and_live_ink_ambiguities(self):
        for defect in ['interleaved','overlap','column','no_ink','no_caption',
                       'unnumbered','side_note','duplicate','figure_overlap']:
            with self.subTest(defect=defect),pymupdf.open() as pdf:
                page=pdf.new_page(width=500,height=700);rows=self.figure_page(page)
                if defect=='interleaved':rows.insert(3,rows.pop(0))
                if defect=='overlap':rows[2]['bbox'][3]=rows[3]['bbox'][1]+.01
                if defect=='column':rows[4]['bbox'][0]=.6
                if defect=='no_ink':rows[-1]['bbox']=[.1,.7,.9,.75]
                if defect=='no_caption':rows[1]['content']=[]
                if defect=='unnumbered':rows[3]['bbox']=[.1,.45,.9,.5]
                if defect=='side_note':rows[2]['type']='page_footnote'
                if defect=='duplicate':rows[-1]['index']=rows[0]['index']
                if defect=='figure_overlap':rows[0]['bbox'][3]=.15
                self.assertIsNone(order_native_body_after_leading_figure(rows,page))

    def blocks(self, page):
        blocks=[]
        for i, (y, role, text) in enumerate([(80, 'text', 'An introductory paragraph.'),
                (120, 'text', 'Exercise 2.3 Explain the following result:'),
                (160, 'equation', 'y = x + 1'), (200, 'text', 'Continue with this explanation.')]):
            page.insert_text((40 if role == 'text' else 100, y), text, fontsize=10)
            bounds=[40/500, (y-11)/700, 400/500, (y+4)/700]
            blocks.append(dict(index=i, type=role, bbox=bounds,
                               content=[dict(type=role, content=text)]))
        return blocks

    def test_restores_prose_and_equations_without_changing_ids_or_content(self):
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700);blocks=self.blocks(page)
            mixed=[blocks[i] for i in [2,1,3,0]];before=deepcopy(mixed)
            ordered=order_native_single_column_blocks(mixed,page)
            self.assertEqual(ordered,blocks)
            self.assertEqual(mixed,before)
            self.assertTrue(all(a is b for a,b in zip(ordered,blocks)))

    def test_overlapping_fragments_columns_missing_ink_and_images_abstain(self):
        for defect in ('overlap','column','missing_ink','image','duplicate','missing_box'):
            with self.subTest(defect=defect),pymupdf.open() as pdf:
                page=pdf.new_page(width=500,height=700);blocks=self.blocks(page)
                if defect=='overlap':blocks[0]['bbox'][3]=.2
                if defect=='column':blocks[1]['bbox'][0]=.5
                if defect=='missing_ink':blocks[2]['bbox']=[.1,.8,.8,.85]
                if defect=='image':blocks[2].update(type='image',content=[dict(type='image_body',content='')])
                if defect=='duplicate':blocks[2]['index']=blocks[0]['index']
                if defect=='missing_box':blocks[2]['bbox']=None
                self.assertIsNone(order_native_single_column_blocks(blocks,page))

    def test_empty_absorbed_blocks_and_marginal_text_are_preserved(self):
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700);blocks=self.blocks(page)
            blocks.extend([dict(index=7,type='text',bbox=[.1,.16,.5,.2],content=[]),
                dict(index=8,type='footer',bbox=[.2,.9,.8,.92],content='Source credit')])
            result=order_native_single_column_blocks(list(reversed(blocks)),page)
            self.assertIsNotNone(result)
            self.assertEqual({b['index'] for b in result},{b['index'] for b in blocks})
            self.assertEqual([b['index'] for b in result if b.get('content') and b['type']!='footer'],[0,1,2,3])
