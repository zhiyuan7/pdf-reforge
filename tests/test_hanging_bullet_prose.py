from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_prose import fragmented_native_prose


class HangingBulletProseTests(unittest.TestCase):
    def source(self, root, *, second_indent=0, suffix='otherwise the result follows.'):
        path=root/'source.pdf';line='The mathematical explanation fills the source column'
        edge=60+pymupdf.get_text_length(line,fontsize=10)
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            p.insert_text((40,100),'·',fontsize=10)
            p.insert_text((60,100),line,fontsize=10)
            p.insert_text((60+second_indent,112),line,fontsize=10)
            p.insert_text((60,124),suffix,fontsize=10)
            pdf.save(path)
        atoms=[]
        for key,box,text in [('first',[40/500,89/700,edge/500,115/700],'• '+line+' '+line),
                             ('suffix',[60/500,113/700,edge/500,127/700],suffix)]:
            atoms.append(dict(id=key,group=key,page=0,kind='text',role='text',block_type='text',
                              content=text,length=len(text),bbox=box,extraction_method='native'))
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_reviewed_hanging_column_can_join_a_serialized_suffix(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            self.assertEqual(fragmented_native_prose(index),[])
            rows=fragmented_native_prose(index,reviewed_pages=[1])
            self.assertEqual([(r['left'],r['right']) for r in rows],[('first','suffix')])
            self.assertEqual(index.source,before)

    def test_new_bullet_or_unproven_indent_stays_separate(self):
        for options in [dict(second_indent=10),dict(suffix='· A new independent item.')]:
            with self.subTest(options=options), TemporaryDirectory() as name:
                index=self.source(Path(name),**options)
                self.assertEqual(fragmented_native_prose(index,reviewed_pages=[1]),[])


if __name__=='__main__':unittest.main()
