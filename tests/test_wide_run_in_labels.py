from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
import pymupdf
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.structure.run_in_titles import run_in_title_rows
from book_pipeline.structure.recognized_headings import recognized_heading_registry
from book_pipeline.publishing.native_prose import fragmented_native_prose


class WideRunInLabelsTests(unittest.TestCase):
    def test_split_ordinary_prose_prefix_requires_review_and_native_bold_baseline(self):
        for defect in ('none','unreviewed','plain','below','edit','barrier'):
            with self.subTest(defect=defect),TemporaryDirectory() as directory:
                path=Path(directory)/'source.pdf'; label='Alternative models:'
                edge=40+pymupdf.get_text_length(label,fontsize=10,fontname='hebo')
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,100),label,fontsize=10,fontname='helv' if defect=='plain' else 'hebo')
                    p.insert_text((edge+5,116 if defect=='below' else 100),'Ordinary prose continues.',fontsize=10)
                    pdf.save(path)
                atoms=[dict(id=id,group=id,page=0,kind='text',role='text',block_type='text',
                    content=text,length=len(text),bbox=box) for id,text,box in [
                        ('label','其他模型：',[.08,89/700,edge/500,103/700]),
                        ('body','普通正文描述其他可用的模型。',[(edge+5)/500,89/700,.9,140/700])]]
                idx=SourceIndex(dict(source_pdf=str(path),atoms=atoms)); before=deepcopy(idx.source)
                rows=run_in_title_rows(idx,reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                    changed=['body'] if defect=='edit' else [],
                    barriers=[dict(lo=0,hi=1)] if defect=='barrier' else [])
                self.assertEqual(len(rows),int(defect=='none'))
                self.assertEqual(idx.source,before)
                self.assertEqual(recognized_heading_registry(idx),[])

    def test_colon_label_box_can_include_regular_prose_on_two_source_lines(self):
        for defect in ('none','plain','bold','below','colon','edit','barrier','page'):
            with self.subTest(defect=defect),TemporaryDirectory() as directory:
                path=Path(directory)/'source.pdf'
                label='Model relationships' + ('.' if defect=='colon' else ':')
                edge=40+pymupdf.get_text_length(label,fontsize=10,fontname='hebo')
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,100),label,fontsize=10,
                                  fontname='helv' if defect=='plain' else 'hebo')
                    p.insert_text((edge+5,124 if defect=='below' else 100),
                                  'Ordinary body text.',fontsize=10,
                                  fontname='hebo' if defect=='bold' else 'helv')
                    p.insert_text((40,112),'Continue the explanation here.',fontsize=10)
                    pdf.save(path)
                def atom(id,role,text,box):
                    return dict(id=id,group=id,page=0,kind='text',role=role,block_type=role,
                        content=text,length=len(text),bbox=box,extraction_method='native')
                # The title rectangle contains body ink and the next baseline.
                idx=SourceIndex(dict(source_pdf=str(path),atoms=[
                    atom('label','paragraph_title','模型之间的关系：',[.08,89/700,.60,115/700]),
                    atom('body','text','普通正文完整解释模型之间的联系。',[.08,89/700,.95,140/700])]))
                if defect=='page':idx.atoms[1]['page']=1
                before=deepcopy(idx.source)
                rows=run_in_title_rows(idx,changed=['body'] if defect=='edit' else [],
                    barriers=[dict(lo=0,hi=1)] if defect=='barrier' else [])
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    self.assertEqual((rows[0]['left'],rows[0]['right']),('label','body'))
                    self.assertEqual(recognized_heading_registry(idx),[])
                self.assertEqual(idx.source,before)

    def test_long_label_requires_same_baseline_normal_body(self):
        for defect in ('none','below','bold'):
            with self.subTest(defect=defect),TemporaryDirectory() as directory:
                path=Path(directory)/'source.pdf';label='Increasing diversity and preventing collapse:'
                edge=40+pymupdf.get_text_length(label,fontsize=10,fontname='hebo')
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,100),label,fontsize=10,fontname='hebo')
                    p.insert_text((edge+5,116 if defect=='below' else 100),'Ordinary prose continues.',
                                  fontsize=10,fontname='hebo' if defect=='bold' else 'helv')
                    pdf.save(path)
                def atom(id,role,text,box):
                    return dict(id=id,group=id,page=0,kind='text',role=role,block_type=role,
                        content=text,length=len(text),bbox=box,extraction_method='native')
                idx=SourceIndex(dict(source_pdf=str(path),atoms=[
                    atom('label','paragraph_title','增加多样性和防止模式崩溃：',[.08,89/700,edge/500,103/700]),
                    atom('body','text','普通正文继续描述生成模型的性质。',[(edge+5)/500,89/700,.98,125/700])]))
                rows=run_in_title_rows(idx)
                self.assertEqual(len(rows),1 if defect=='none' else 0)
                if rows:self.assertEqual(recognized_heading_registry(idx),[])

    def test_citation_year_wrap_needs_review_open_parenthesis_and_original_column(self):
        for defect in ('none','closed','unreviewed','indent'):
            with self.subTest(defect=defect),TemporaryDirectory() as directory:
                path=Path(directory)/'source.pdf';text='The model produces repeated images (Smith et al.,'
                if defect=='closed':text=text.replace('(',' ')
                edge=40+pymupdf.get_text_length(text,fontsize=10)
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,100),text,fontsize=10)
                    p.insert_text((55 if defect=='indent' else 40,112),'2016). This is an important limitation.',fontsize=10)
                    pdf.save(path)
                atoms=[dict(id=str(n),group=str(n),page=0,kind='text',role='text',block_type='text',
                    content=s,length=len(s),extraction_method='native',bbox=b)
                    for n,s,b in [(0,'模型生成重复图像（Smith等，',[.08,89/700,edge/500,103/700]),
                        (1,'2016）。这是一个重要局限。',[.08,101/700,edge/500,115/700])]]
                rows=fragmented_native_prose(SourceIndex(dict(source_pdf=str(path),atoms=atoms)),
                    reviewed_pages=[] if defect=='unreviewed' else [1])
                self.assertEqual(len(rows),1 if defect=='none' else 0)
