"""Narrow outlined matrix/vector columns remain visible to crop validation."""
import unittest

import pymupdf

from book_pipeline.ingestion.native import visual_regions, validate_layout


class OutlinedMatrixRegionTests(unittest.TestCase):
    def test_narrow_vector_columns_cannot_disappear_from_image_coverage(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500,height=700)
            # A bracket and five outlined glyphs form one connected narrow
            # column, far below the ordinary figure width/area thresholds.
            # The long stem is thinner than one point, as with outlined
            # extensible TeX brackets; its corner pieces are wider.
            page.draw_rect((100,100,100.5,140),fill=(0,0,0))
            page.draw_rect((100,100,102,103),fill=(0,0,0))
            page.draw_rect((100,137,102,140),fill=(0,0,0))
            for y in range(102,137,7):
                page.draw_rect((103, y, 106, y+4),fill=(0,0,0))
            regions = visual_regions(page)
            self.assertEqual(len(regions),1)
            region = regions[0]
            self.assertLess(region[2]-region[0],.02)
            with self.assertRaisesRegex(ValueError,'Uncovered raster/vector'):
                validate_layout(dict(blocks=[dict(type='image',bbox=[.4,.2,.6,.4],parts=[])]),[],regions)
            validate_layout(dict(blocks=[dict(type='image',bbox=region,parts=[])]),[],regions)

    def test_bare_rules_sparse_marks_and_live_text_are_not_outline_columns(self):
        for defect in ('rule','sparse','live_text'):
            with self.subTest(defect=defect), pymupdf.open() as pdf:
                page = pdf.new_page(width=500,height=700)
                page.draw_rect((100,100,101.5,140),fill=(0,0,0))
                if defect != 'rule':
                    for y in ([103,132] if defect=='sparse' else range(102,137,7)):
                        page.draw_rect((103,y,106,y+4),fill=(0,0,0))
                if defect=='live_text':
                    page.insert_text((100,115),'I',fontsize=8)
                self.assertEqual(visual_regions(page),[])
