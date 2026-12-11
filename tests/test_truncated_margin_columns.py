"""A saved short last line must not discard an independently proved sidebar."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows


class TruncatedMarginColumnTests(unittest.TestCase):
    def source(self, root, defect):
        path = root/'source.pdf'
        with pymupdf.open() as pdf:
            p = pdf.new_page(width=600, height=800)
            long = 'The exponential function ensures all these values are positive.'
            for y in [150, 164, 250]:
                p.insert_text((150, y), long, fontsize=10)
            p.insert_text((150, 264 if defect != 'leading' else 285),
                          'Their total sum equals one.', fontsize=10)
            p.insert_text((45, 258), 'Appendix B.1', fontsize=8, color=(.2,.4,.6))
            p.insert_text((45, 267), 'Exponential', fontsize=8, color=(.2,.4,.6))
            lines = [l for b in p.get_text('dict')['blocks'] for l in b.get('lines', [])]
            right = lines[0]['bbox'][2]/600
            short = next(l['bbox'][2]/600 for l in lines
                         if 'Their total' in ''.join(s['text'] for s in l['spans']))
            pdf.save(path)
        def atom(key, text, box):
            return dict(id=key,group=key,page=0,content=text,length=len(text),bbox=box,
                        kind='text',role='text',block_type='text',extraction_method='native')
        atoms = [atom('witness','同一正文栏的完整说明段落。'*5,[.25,.17,right,.215]),
                 atom('owner','指数函数保证这些值为正，而且它们的总和等于一。'*2,
                      [.25,.29875,short,.334]),
                 atom('note','附录B.1\n指数函数',[.075,.31,.18,.337])]
        if defect == 'witness':
            atoms = atoms[1:]
        if defect == 'column':
            atoms[0]['bbox'][0] = .3
        if defect == 'ocr':
            atoms[1]['extraction_method'] = 'ocr'
        if defect == 'intruder':
            atoms.append(atom('intruder','其他栏文字',[short+.01,.30,right,.32]))
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_only_reviewed_live_multiline_column_can_recover_sidebar(self):
        for defect in ['none','unreviewed','witness','column','ocr','leading',
                       'intruder','changed','excluded','missing_pdf']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index = self.source(Path(name), defect)
                before = deepcopy(index.source)
                if defect == 'missing_pdf':
                    Path(index.source['source_pdf']).unlink()
                rows = explicit_side_note_rows(index,
                    reviewed_prose_pages=[] if defect == 'unreviewed' else [1],
                    changed=['witness'] if defect == 'changed' else [],
                    exclusions=[dict(lo=0,hi=index.prefix[1])] if defect == 'excluded' else [])
                self.assertEqual(len(rows), int(defect == 'none'))
                if rows:
                    self.assertEqual(index.text(*rows[0]['note_ranges'][0]),'附录B.1\n指数函数')
                    self.assertEqual(rows[0]['main_column_evidence']['witnesses'],['witness'])
                    self.assertGreater(rows[0]['main_bbox'][2],index.atoms[1]['bbox'][2]+.03)
                self.assertEqual(index.source,before)


if __name__ == '__main__':
    unittest.main()
