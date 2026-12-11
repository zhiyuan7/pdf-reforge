"""Short terminal continuations require independent native column evidence."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from tests import test_cross_figure_prose as fixtures


class ShortTerminalContinuationTests(unittest.TestCase):
    def source(self, root, defect='none'):
        index=fixtures.CrossFigureProseTests().source(root,stop=defect=='sentence_end')
        left,right,other=index.atoms[0],index.atoms[3],index.atoms[-1]
        path=root/'short-terminal.pdf'
        size=12 if defect=='font' else 10
        x=50 if defect=='indent' else 40
        text=right['content']
        if defect=='unfinished':text=text.rstrip('.')
        if defect=='capital':text=text[0].upper()+text[1:]
        edge=40+pymupdf.get_text_length(left['content'],fontsize=10)
        support_edge=edge-30 if defect=='wrong_column' else edge
        support_line='The model combines several smaller networks; one'+('.' if defect=='sentence_end' else '')
        if defect=='wrong_column':support_line=support_line[:-6]
        with pymupdf.open(index.source['source_pdf']) as pdf:
            page=pdf[2]
            page.add_redact_annot(pymupdf.Rect(0,240,500,400));page.apply_redactions()
            page.insert_text((x,260),text,fontsize=size)
            if defect!='missing_support':
                page.insert_text((55,370),'A new paragraph begins here.',fontsize=10)
                page.insert_text((40,382),support_line,fontsize=10)
            pdf.save(path)
        right.update(bbox=[x/500,(260-1.075*size)/700,
                     (x+pymupdf.get_text_length(text,fontsize=size))/500,(260+.3*size)/700],
                     content=text,length=len(text))
        other.update(content='A new paragraph begins here. '+support_line,
                     bbox=[.08,(370-10.75)/700,support_edge/500,385/700])
        other['length']=len(other['content'])
        return SourceIndex(dict(index.source,source_pdf=str(path)))

    def test_reviewed_short_sentence_joins_only_with_live_column_support(self):
        for defect in ['none','unreviewed','missing_support','wrong_column','indent',
                       'sentence_end','capital','unfinished','font','body_barrier']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.source(Path(name),defect)
                if defect=='body_barrier':index.atoms[2]['role']='text'
                index=SourceIndex(index.source);before=deepcopy(index.source)
                rows=cross_figure_prose(index,pages=None if defect=='unreviewed' else [1,2,3])
                self.assertEqual(len(rows),int(defect=='none'))
                self.assertEqual(index.source,before)
                if rows:
                    self.assertEqual(rows[0]['figures'],['figure'])
                    self.assertEqual(rows[0]['source_boundary'][1],
                                     'interpretationcompletesthissentence.')
