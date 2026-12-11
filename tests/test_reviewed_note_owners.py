"""Reviewed ownership resolves consolidated margin references, not geometry."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows


class ReviewedNoteOwnerTests(unittest.TestCase):
    def test_short_reviewed_condition_can_own_note_before_next_page_formula(self):
        for defect in ('none', 'no_review', 'no_page', 'no_colon', 'black', 'body_size', 'changed'):
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                path = Path(name)/'source.pdf'
                with pymupdf.open() as pdf:
                    p = pdf.new_page(width=500,height=700)
                    p.insert_text((140,600),'Provided the baseline is independent of the action:',fontsize=10)
                    p.insert_text((20,600),'Problem 7.6',fontsize=10 if defect=='body_size' else 8,
                                  color=(0,0,0) if defect=='black' else (.2,.4,.6))
                    pdf.new_page(width=500,height=700)
                    pdf.save(path)
                text = '只要基线不依赖于动作：' if defect!='no_colon' else '只要基线不依赖于动作。'
                atoms = [dict(id=key,group=key,page=0,kind='text',role=role,block_type=role,
                    content=value,length=len(value),bbox=box,extraction_method='ocr')
                    for key,role,value,box in [
                        ('note','aside_text','习题7.6',[.04,.84,.19,.86]),
                        ('condition','text',text,[.28,.84,.75,.86])]]
                index = SourceIndex(dict(source_pdf=str(path),atoms=atoms))
                before = deepcopy(index.source)
                reviews = [] if defect=='no_review' else [dict(note_group='note',main_group='condition',
                    evidence='Full original condition and small blue reference reviewed; formula follows on next page.')]
                args = dict(reviewed_prose_pages=[] if defect=='no_page' else [1],reviewed_owners=reviews,
                            changed=['condition'] if defect=='changed' else [])
                if defect not in ('none','no_review'):
                    with self.assertRaises(ValueError):
                        explicit_side_note_rows(index,**args)
                else:
                    rows = explicit_side_note_rows(index,**args)
                    self.assertEqual(len(rows),int(defect=='none'))
                    if rows:self.assertEqual(index.text(*rows[0]['main_range']),text)
                self.assertEqual(index.source,before)

    def test_reviewed_ocr_aside_cannot_use_black_or_body_sized_glyphs(self):
        for color, size in [((0, 0, 0), 8), ((.2, .4, .6), 10)]:
            with self.subTest(color=color, size=size), TemporaryDirectory() as name:
                index = self.source(Path(name), note_color=color, note_size=size)
                for atom in index.atoms:
                    atom['extraction_method'] = 'ocr'
                index.atoms[-1]['role'] = index.atoms[-1]['block_type'] = 'aside_text'
                review = dict(note_group='note', main_group='first', evidence='Reviewed')
                with self.assertRaises(ValueError):
                    explicit_side_note_rows(index, reviewed_prose_pages=[1], reviewed_owners=[review])

    def test_reviewed_ocr_aside_requires_reviewed_page_and_live_colored_ink(self):
        with TemporaryDirectory() as name:
            index = self.source(Path(name))
            for atom in index.atoms:
                atom['extraction_method'] = 'ocr'
            index.atoms[-1]['role'] = index.atoms[-1]['block_type'] = 'aside_text'
            before = deepcopy(index.source)
            review = dict(note_group='note', main_group='first', evidence='Original definition reviewed')
            self.assertEqual(explicit_side_note_rows(index, reviewed_prose_pages=[1]), [])
            rows = explicit_side_note_rows(index, reviewed_prose_pages=[1], reviewed_owners=[review])
            self.assertEqual(len(rows), 1)
            self.assertEqual(index.text(*rows[0]['main_range']), index.atoms[0]['content'])
            self.assertEqual(rows[0]['reviewed_note_owners'], [review])
            self.assertEqual(index.source, before)
            for pages in [[], [2]]:
                with self.assertRaises(ValueError):
                    explicit_side_note_rows(index, reviewed_prose_pages=pages, reviewed_owners=[review])
            Path(index.source['source_pdf']).unlink()
            with self.assertRaises(ValueError):
                explicit_side_note_rows(index, reviewed_prose_pages=[1], reviewed_owners=[review])

    def source(self, root, *, note_color=(.2,.4,.6), note_size=8):
        path=root/'source.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            for y in [154,168,182,196]:
                p.insert_text((140,y),'The complete mathematical explanation continues.',fontsize=10)
            for y,text in [(155,'Eigenvalues'),(175,'Trace'),(195,'Determinant')]:
                p.insert_text((20,y),text,fontsize=note_size,color=note_color)
            pdf.save(path)
        atoms=[]
        for key,box,text in [('first',[.28,.20,.90,.25],'The first complete explanatory paragraph. '*2),
                             ('next',[.28,.25,.90,.29],'The next independent exercise paragraph. '*2),
                             ('note',[.04,.20,.19,.285],'Eigenvalues\nTrace\nDeterminant')]:
            atoms.append(dict(id=key,group=key,page=0,kind='text',role='text',block_type='text',
                              content=text,length=len(text),bbox=box,extraction_method='native'))
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_review_can_resolve_one_consolidated_note_with_live_evidence(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            self.assertEqual(explicit_side_note_rows(index),[])
            review=dict(note_group='note',main_group='first',evidence='Original reference context reviewed')
            rows=explicit_side_note_rows(index,reviewed_owners=[review])
            self.assertEqual(len(rows),1)
            self.assertEqual(index.text(*rows[0]['main_range']),index.atoms[0]['content'])
            self.assertEqual(rows[0]['reviewed_note_owners'],[review])
            self.assertEqual(index.source,before)

    def test_review_cannot_override_missing_ink_page_barriers_or_disjoint_geometry(self):
        for defect in ['owner','page','overlap','excluded','changed','no_ink','duplicate','evidence']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index=self.source(Path(name));review=dict(note_group='note',main_group='first',evidence='Reviewed')
                reviews=[review];exclusions=[];changed=[]
                if defect=='owner':review['main_group']='missing'
                if defect=='page':index.atoms[0]['page']=1
                if defect=='overlap':index.atoms[2]['bbox'][2]=.35
                if defect=='excluded':exclusions=[dict(lo=index.prefix[0],hi=index.prefix[1])]
                if defect=='changed':changed=['note']
                if defect=='no_ink':Path(index.source['source_pdf']).unlink()
                if defect=='duplicate':reviews.append(deepcopy(review))
                if defect=='evidence':review['evidence']=''
                with self.assertRaises(ValueError):
                    explicit_side_note_rows(index,exclusions=exclusions,changed=changed,reviewed_owners=reviews)


if __name__=='__main__':unittest.main()
