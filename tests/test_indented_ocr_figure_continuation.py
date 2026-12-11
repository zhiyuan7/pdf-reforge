"""A reviewed OCR paragraph can start in one indented line before a figure."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from tests import test_indented_page_continuation as fixtures


class IndentedOCRFigureContinuationTests(unittest.TestCase):
    def source(self, root, defect='none'):
        index = fixtures.IndentedPageContinuationTests().source(root, defect)
        atoms = deepcopy(index.atoms)
        right = atoms[-1]
        path = root/'with-figure.pdf'
        lines = ['at the same time. It predicts unknown labels.',
                 'The The model considers the training and test data']
        with pymupdf.open(index.source['source_pdf']) as pdf:
            page = pdf[1]
            page.add_redact_annot(pymupdf.Rect(0, 80, 500, 140))
            page.apply_redactions()
            for n, line in enumerate(lines):
                # Only the first line is indented in a new paragraph; the
                # second line independently witnesses the body column.
                x = right['bbox'][0]*500+(6 if defect == 'right_indent' and n == 0 else 0)
                page.insert_text((x, 280+14*n), line, fontsize=10)
            pdf.save(path)
        right['bbox'] = [right['bbox'][0], (280-10.75)/700,
                         right['bbox'][2], (280+14+3)/700]
        asset = root/'figure.png'
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 40), False)
        pix.clear_with(180)
        pix.save(asset)
        image = dict(id='image', group='figure', page=1, kind='image',
                     role='image_body', block_type='image', content='', length=1,
                     asset=str(asset), bbox=[.14, .1, .6, .24])
        caption = dict(id='caption', group='caption', page=1, kind='text',
                       role='image_caption', block_type='image_caption',
                       content='Diagram caption.', length=16, bbox=[.14, .26, .6, .29])
        if defect == 'body_barrier':
            caption.update(role='text', block_type='text')
        atoms = [*atoms[:-1], image, caption, right]
        for atom in atoms:
            atom['extraction_method'] = 'ocr'
        return SourceIndex(dict(index.source, source_pdf=str(path), atoms=atoms))

    def test_native_column_proof_and_both_ocr_page_reviews_are_required(self):
        for defect in ['none', 'no_multiline_proof', 'right_indent', 'different_column',
                       'sentence_end', 'body_barrier', 'missing_ocr_review', 'unreviewed']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index = self.source(Path(name), defect)
                before = deepcopy(index.source)
                rows = cross_figure_prose(index,
                    pages=[] if defect == 'unreviewed' else [1, 2],
                    ocr_pages=[2] if defect == 'missing_ocr_review' else [1, 2])
                self.assertEqual(len(rows), int(defect == 'none'))
                self.assertEqual(index.source, before)
                if rows:
                    self.assertEqual(rows[0]['left'], 'left')
                    self.assertEqual(rows[0]['right'], 'right')
                    self.assertEqual(rows[0]['figures'], ['image'])
                    self.assertEqual(rows[0]['source_pages'], [1, 2])


if __name__ == '__main__':
    unittest.main()
