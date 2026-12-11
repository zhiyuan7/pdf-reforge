"""A concise translated formula introduction can retain a reviewed side note."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows, include_following_display


class ShortMarginIntroductionTests(unittest.TestCase):
    def test_split_equation_and_tag_are_one_bounded_display(self):
        for defect in ('none','prose','tag_changed','tag_excluded','tag_page','tag_box','tag_panel'):
            with self.subTest(defect=defect):
                index=self.source();formula=index.atoms[-1]
                gap=dict(formula,id='gap',kind='text',content='\n',length=1)
                tag=dict(formula,id='tag',content=r'\tag{7.2}',length=9)
                if defect=='prose':gap.update(content='An explanation',length=14)
                if defect=='tag_page':tag['page']=1
                if defect=='tag_box':tag['bbox']=[.35,.27,.78,.65]
                if defect=='tag_panel':tag['source_panel']={'id':'panel'}
                index=SourceIndex(dict(atoms=[*index.atoms,gap,tag]))
                changed=['tag'] if defect=='tag_changed' else []
                barriers=[dict(lo=index.prefix[-2],hi=index.prefix[-1])] if defect=='tag_excluded' else []
                before=deepcopy(index.source)
                rows=explicit_side_note_rows(index,reviewed_prose_pages=[1],changed=changed,exclusions=barriers)
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    extended=include_following_display(index,rows,barriers,changed)
                    self.assertEqual(extended[0]['following_range'],[index.prefix[2],index.prefix[-1]])
                self.assertEqual(index.source,before)

    def source(self):
        atoms=[]
        for id,kind,role,text,box in [
            ('note','text','aside_text','习题3.2–3.3',[.04,.22,.18,.24]),
            ('intro','text','text','这里的凹函数是对数函数，因此：',[.22,.21,.78,.24]),
            ('formula','display_math','equation',r'\log[a]\geq b',[.35,.27,.78,.32])]:
            atoms.append(dict(id=id,group=id,page=0,kind=kind,role=role,block_type=role,
                              content=text,length=len(text),bbox=box,extraction_method='ocr'))
        return SourceIndex(dict(atoms=atoms))

    def test_reviewed_bounded_introduction_owns_note_and_next_display(self):
        index=self.source()
        self.assertEqual(explicit_side_note_rows(index),[])
        rows=explicit_side_note_rows(index,reviewed_prose_pages=[1])
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['main_range'],index.prefix[1:3])
        self.assertEqual(rows[0]['note_ranges'],[index.prefix[:2]])
        extended=include_following_display(index,rows)
        self.assertEqual(extended[0]['following_range'],index.prefix[2:4])

    def test_short_label_still_requires_colon_bounded_display_and_reviewed_page(self):
        for defect in ['no_colon','no_display','different_page','tall_display','changed_display',
                       'excluded_display','ambiguous_owner','tiny_label']:
            with self.subTest(defect=defect):
                index=self.source();changed=[];excluded=[]
                if defect=='no_colon':index.atoms[1]['content']=index.atoms[1]['content'][:-1]+'。'
                if defect=='no_display':index.atoms[2]['kind']='text'
                if defect=='different_page':index.atoms[2]['page']=1
                if defect=='tall_display':index.atoms[2]['bbox'][3]=.6
                if defect=='changed_display':changed=['formula']
                if defect=='excluded_display':excluded=[dict(lo=index.prefix[2],hi=index.prefix[3])]
                if defect=='tiny_label':index.atoms[1]['content']='定义：'
                if defect=='ambiguous_owner':
                    extra=deepcopy(index.atoms[1]);extra.update(id='other',group='other')
                    display=deepcopy(index.atoms[2]);display.update(id='other_formula',group='other_formula')
                    index=SourceIndex(dict(atoms=[*index.atoms,extra,display]))
                self.assertEqual(explicit_side_note_rows(index,reviewed_prose_pages=[1],
                                                        changed=changed,exclusions=excluded),[])

    def test_short_source_line_needs_an_independent_witness_for_a_wider_formula(self):
        for defect in ('none','missing','other_column','changed','excluded'):
            with self.subTest(defect=defect):
                index=self.source();index.atoms[1]['bbox'][2]=.65
                witness=deepcopy(index.atoms[1]);witness.update(id='witness',group='witness',
                    content='这是另一个完整正文段落。'*5,bbox=[.22,.5,.78,.57])
                if defect=='other_column':witness['bbox']=[.32,.5,.88,.57]
                index=SourceIndex(dict(atoms=[*index.atoms,*([witness] if defect!='missing' else [])]))
                changed=['witness'] if defect=='changed' else []
                excluded=([dict(lo=index.prefix[3],hi=index.prefix[4])] if defect=='excluded' else [])
                rows=explicit_side_note_rows(index,reviewed_prose_pages=[1],
                                            changed=changed,exclusions=excluded)
                self.assertEqual(len(rows),1 if defect=='none' else 0)
                if rows:self.assertIn('following_range',include_following_display(index,rows)[0])
