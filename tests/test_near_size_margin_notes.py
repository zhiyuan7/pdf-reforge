"""Near-body-size marginal notes need independent geometric and ink evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_margin_notes import native_margin_evidence
from book_pipeline.publishing.side_notes import explicit_side_note_rows
from book_pipeline.structure.recognized_headings import recognized_heading_registry


class NearSizeMarginTests(unittest.TestCase):
    def test_explicit_ocr_aside_keeps_its_unique_stronger_overlap_owner(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name))
            for a in index.atoms:a['extraction_method']='ocr'
            index.atoms[-1]['role']=index.atoms[-1]['block_type']='aside_text'
            extra=dict(index.atoms[0],id='short',group='short',bbox=[.28,.19,.90,.206])
            index=SourceIndex({**index.source,'atoms':[extra,*index.atoms]})
            rows=explicit_side_note_rows(index,reviewed_prose_pages=[1])
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['main_range'],index.prefix[1:3])
            self.assertEqual(rows[0]['inferred_note_groups'],[])

    def test_reviewed_ocr_boxes_require_live_small_colored_ink(self):
        for defect in ('none','unreviewed','no_text','black','mixed','large','changed','excluded'):
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index=self.source(Path(name),size=10 if defect=='large' else 9,
                    color=(0,0,0) if defect=='black' else (.2,.4,.6),mixed=defect=='mixed')
                for a in index.atoms:
                    a['extraction_method']='ocr'
                    a['role']=a['block_type']='text'
                if defect=='no_text':Path(index.source['source_pdf']).unlink()
                exclusions=([dict(lo=index.prefix[1],hi=index.prefix[2])] if defect=='excluded' else [])
                rows=explicit_side_note_rows(index,exclusions=exclusions,
                    changed=['note'] if defect=='changed' else [],
                    reviewed_prose_pages=[] if defect=='unreviewed' else [1])
                self.assertEqual(len(rows),int(defect=='none'))

    def source(self, root, size=9, color=(.2,.4,.6), mixed=False):
        path=root/'source.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            p.insert_text((140,154),'The main mathematical argument continues here.',fontsize=10)
            p.insert_text((140,168),'The second line completes the explanation.',fontsize=10)
            p.insert_text((20,155),'Appendix B.2',fontsize=size,color=color)
            p.insert_text((20,165),'Coefficients',fontsize=size,color=(1,0,0) if mixed else color)
            pdf.save(path)
        atoms=[]
        for key,text,role,box in [('main','这是正文，讨论数学模型的性质。'*5,'text',[.28,.20,.90,.25]),
                                  ('note','附录B.2\n二项式系数','paragraph_title',[.04,.20,.19,.24])]:
            atoms.append(dict(id=key,group=key,page=0,kind='text',role=role,block_type=role,
                              content=text,length=len(text),bbox=box,extraction_method='native'))
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_uniform_chromatic_note_below_body_size_has_one_owner(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name))
            notes=native_margin_evidence(index)
            self.assertEqual(set(notes),{'note'})
            self.assertEqual(notes['note']['owner'],'main')
            rows=explicit_side_note_rows(index)
            self.assertEqual(len(rows),1)
            self.assertEqual(index.text(*rows[0]['note_ranges'][0]),'附录B.2\n二项式系数')
            self.assertEqual(recognized_heading_registry(index),[])

    def test_near_body_size_needs_uniform_ink_and_disjoint_unambiguous_geometry(self):
        for defect in ['black','mixed','size','ambiguous','overlap','missing']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index=self.source(Path(name),size=9.6 if defect=='size' else 9,
                                  color=(0,0,0) if defect=='black' else (.2,.4,.6),mixed=defect=='mixed')
                if defect=='ambiguous':
                    index=SourceIndex({**index.source,'atoms':[dict(index.atoms[0],id='other',group='other'),*index.atoms]})
                if defect=='overlap':index.atoms[-1]['bbox'][2]=.30
                if defect=='missing':Path(index.source['source_pdf']).unlink()
                self.assertEqual(native_margin_evidence(index),{})


if __name__=='__main__':unittest.main()
