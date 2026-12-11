from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows, include_following_display


class FormulaGapMarginTests(unittest.TestCase):
    def test_native_gap_requires_colon_small_colored_ink_and_bounded_display(self):
        for defect in ('none','unreviewed','no_colon','body_size','black','no_display','changed_note',
                       'changed_display','excluded','wrong_page','distant','intervening_prose','panel','clipped_body','extra_indent'):
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                path=Path(name)/'source.pdf'
                with pymupdf.open() as pdf:
                    page=pdf.new_page(width=500,height=700)
                    page.insert_text((110,100),'The model defines a probability function',fontsize=10)
                    page.insert_text((125 if defect=='extra_indent' else 110,112),'using the following formula'+('.' if defect=='no_colon' else ':'),fontsize=10)
                    page.insert_text((40,130),'Problem 3.1',fontsize=10 if defect=='body_size' else 8,
                                     color=(0,0,0) if defect=='black' else (.2,.4,.6))
                    pdf.save(path)
                atoms=[]
                for id,kind,role,text,box in [
                    ('main','text','text','该模型通过如下公式定义概率函数，并保留全部原始参数：',[.22,89/700,.78,115/700]),
                    ('note','text','text','习题3.1',[.08,121/700,.18,133/700]),
                    ('display','display_math','equation',r'p[x]=1',[.3,143/700,.78,163/700])]:
                    atoms.append(dict(id=id,group=id,page=0,kind=kind,role=role,block_type=role,
                        content=text,length=len(text),bbox=box,extraction_method='native'))
                if defect in {'clipped_body','extra_indent'}:atoms[0]['bbox'][3]=105/700
                if defect=='no_display':atoms[-1]['kind']='text'
                if defect=='wrong_page':atoms[-1]['page']=1
                if defect=='distant':atoms[-1]['bbox']=[.3,.5,.78,.55]
                if defect=='panel':atoms[1]['source_panel']={'id':'aside'}
                if defect=='intervening_prose':
                    extra=dict(atoms[0],id='extra',group='extra',content='Other prose',length=11)
                    atoms.insert(2,extra)
                index=SourceIndex(dict(source_pdf=str(path),atoms=atoms));before=deepcopy(index.source)
                rows=explicit_side_note_rows(index,reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                    changed=[defect.removeprefix('changed_')] if defect.startswith('changed_') else [],
                    exclusions=[dict(lo=index.prefix[1],hi=index.prefix[2])] if defect=='excluded' else [])
                self.assertEqual(len(rows),int(defect in {'none','clipped_body'}))
                if rows:
                    self.assertEqual(rows[0]['note_ranges'],[[index.prefix[1],index.prefix[2]]])
                    self.assertEqual(rows[0]['note_top_fractions'],[1.0])
                    self.assertEqual(include_following_display(index,rows)[0]['following_range'],index.prefix[2:4])
                self.assertEqual(index.source,before)
