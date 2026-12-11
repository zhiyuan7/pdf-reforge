"""Run-in body boxes must not manufacture paragraph breaks after the label."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_prose import fragmented_native_prose


class RunInProseColumnTests(unittest.TestCase):
    def source(self, root, *, bold=True, indent=0, leading=12, wrap_inset=0, single_line=False,
               final='and improves predictions.'):
        source=root/'source.pdf'
        label='Methods:'
        first='The following algorithm produces an estimate'
        second='that minimizes the approximation error over the observed training data'
        font='hebo' if bold else 'helv'
        inset=40+pymupdf.get_text_length(label,fontname=font,fontsize=10)+4
        edge=(inset+pymupdf.get_text_length(first,fontsize=10) if single_line else
              40+wrap_inset+pymupdf.get_text_length(second,fontsize=10))
        last_baseline=100 if single_line else 112
        atoms=[]
        def atom(id,kind,text,box):
            return dict(id=id,group=id,page=0,kind='text',role=kind,block_type=kind,
                        content=text,length=len(text),extraction_method='native',
                        bbox=[v/(500 if k%2==0 else 700) for k,v in enumerate(box)])
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            page.insert_text((40,100),label,fontsize=10,fontname=font)
            page.insert_text((inset,100),first,fontsize=10)
            # Justify the second line to the same column edge. The serialized
            # body box still starts after the label, as in the real failure.
            if not single_line:page.insert_text((40+wrap_inset,112),second,fontsize=10)
            page.insert_text((40+indent,last_baseline+leading),final,fontsize=10)
            pdf.save(source)
        atoms.append(atom('label','paragraph_title',label,[40,89.25,inset-4,103]))
        atoms.append(atom('body','text',first if single_line else first+' '+second,[inset,89.25,edge,last_baseline+3]))
        atoms.append(atom('tail','text',final,[40+indent,last_baseline+leading-10.75,40+indent+pymupdf.get_text_length(final,fontsize=10),last_baseline+3+leading]))
        return SourceIndex(dict(source_pdf=str(source),atoms=atoms))

    def test_reviewed_run_in_uses_verified_label_edge_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            self.assertEqual(fragmented_native_prose(index),[])
            rows=fragmented_native_prose(index,reviewed_pages=[1])
            self.assertEqual([(r['left'],r['right']) for r in rows],[('body','tail')])
            self.assertEqual(index.source,before)
            # The decision uses original glyphs, including after translation.
            for a in index.atoms:
                a['content']='方法：' if a['id']=='label' else '完整中文句子'
                a['length']=len(a['content'])
            self.assertEqual(len(fragmented_native_prose(SourceIndex(index.source),reviewed_pages=[1])),1)

    def test_unproven_label_indent_leading_and_conflicts_keep_boundaries(self):
        for options,defect in [(dict(bold=False),None),(dict(indent=15),None),
                (dict(leading=24),None),(dict(wrap_inset=15),None),
                (dict(final='2. An independent list item.'),None),
                (dict(),'edit'),(dict(),'registry'),
                (dict(),'excluded'),(dict(),'ocr'),(dict(),'panel')]:
            with self.subTest(options=options,defect=defect),tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),**options);kwargs=dict(reviewed_pages=[1])
                if defect=='edit':kwargs['changed']=['body']
                if defect=='registry':kwargs['registry']=[dict(lo=0,hi=index.prefix[1])]
                if defect=='excluded':kwargs['exclusions']=[dict(lo=0,hi=index.prefix[1])]
                if defect=='ocr':index.atoms[1]['extraction_method']='ocr'
                if defect=='panel':index.atoms[1]['source_panel']={'id':'code'}
                self.assertEqual(fragmented_native_prose(index,**kwargs),[])

    def test_single_source_line_after_label_needs_actual_column_continuation(self):
        for options in [dict(),dict(indent=15),dict(leading=24),dict(bold=False),
                        dict(final='b) A separate list item.')]:
            with self.subTest(options=options),tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),single_line=True,**options)
                self.assertEqual(fragmented_native_prose(index),[])
                rows=fragmented_native_prose(index,reviewed_pages=[1])
                self.assertEqual([(r['left'],r['right']) for r in rows],
                                 [] if options else [('body','tail')])
