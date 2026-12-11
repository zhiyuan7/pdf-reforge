from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.structure.run_in_titles import mixed_run_in_title_spans


class OverlappingRunInContinuationTests(unittest.TestCase):
    def source(self, root, defect='none'):
        path = root/'source.pdf'
        label = 'Normalization variants:'
        body = ' Several variants have been proposed'
        edge = 40+pymupdf.get_text_length(label,fontname='hebo',fontsize=10)
        right = edge+pymupdf.get_text_length(body,fontsize=10)
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            p.insert_text((40,100),label,fontname='hebo',fontsize=10)
            p.insert_text((edge,100),body,fontsize=10)
            p.insert_text((55 if defect=='indent' else 40,
                           100 if defect=='repeated_line' else 124 if defect=='paragraph' else 112),
                          '(figure 2.3). Each channel has its own statistics.',fontsize=10,
                          fontname='hebo' if defect=='bold' else 'helv')
            pdf.save(path)
        atoms=[]
        for n,text,box,role in [
                (0,'归一化的变体：已经提出了几种归一化变体'+('。' if defect=='punctuation' else ''),
                 [40/500,89/700,right/500,104/700],'paragraph_title'),
                (1,'（图2.3）。每个通道有独立的统计量。',
                 [40/500,100/700,right/500,127/700],'text')]:
            atoms.append(dict(id=str(n),group=str(n),page=0,kind='text',role=role,
                              block_type=role,content=text,length=len(text),bbox=box,
                              extraction_method='native'))
        if defect=='short': atoms[0]['bbox'][2]+=.08;atoms[1]['bbox'][2]+=.08
        if defect=='page': atoms[1]['page']=1
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_overlapping_boxes_require_live_disjoint_continuation_lines(self):
        for defect in ['none','indent','paragraph','bold','repeated_line','punctuation',
                       'short','page','changed','barrier']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),defect);before=deepcopy(index.source)
                rows=mixed_run_in_title_spans(index,
                    changed=['1'] if defect=='changed' else [],
                    barriers=[dict(lo=index.prefix[1],hi=index.prefix[1]+1)] if defect=='barrier' else [])
                if defect == 'repeated_line':
                    self.assertEqual(rows, [])
                    continue
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0].get('right'),'1' if defect=='none' else None)
                self.assertEqual(index.source,before)
