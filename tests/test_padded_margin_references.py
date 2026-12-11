"""Padded translated reference boxes recover only from matching source ink."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.config import executable, load_config


class PaddedMarginReferenceTests(unittest.TestCase):
    def source(self, root, *, reference='Problem 7.4', color=(.2,.4,.6), size=7, duplicate=False):
        path=root/'source.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            for y in (154,168,182,196):
                p.insert_text((80,y),'The complete mathematical explanation continues here.',fontsize=10)
            p.insert_text((415,182),reference,fontsize=size,color=color)
            if duplicate:p.insert_text((415,189),reference,fontsize=size,color=color)
            pdf.save(path)
        atoms=[]
        for key,box,text in [('main',[.16,.20,.78,.29],
                'The mathematical argument ends with this sentence.\n\nFurther details appear in the cited textbook.'),
                ('note',[.736,.248,.92,.278],'习题 7.4')]:
            atoms.append(dict(id=key,group=key,page=0,kind='text',role='text',block_type='text',
                content=text,length=len(text),bbox=box,extraction_method='native'))
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_reviewed_matching_reference_repairs_geometry_without_changing_atoms(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            self.assertEqual(explicit_side_note_rows(index),[])
            rows=explicit_side_note_rows(index,reviewed_prose_pages=[1])
            self.assertEqual(len(rows),1)
            self.assertEqual(index.text(*rows[0]['main_range']),index.atoms[0]['content'])
            self.assertEqual(index.text(*rows[0]['note_ranges'][0]),'习题 7.4')
            self.assertGreater(rows[0]['note_bbox'][0],rows[0]['main_bbox'][2])
            self.assertEqual(rows[0]['note_geometry_evidence'][0]['reference'],'7.4')
            self.assertEqual(index.source,before)

    def test_identity_ink_size_review_and_structural_guards(self):
        for defect in ('identity','black','size','duplicate','unreviewed','changed','excluded','missing','ocr'):
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.source(Path(name),reference='Problem 7.5' if defect=='identity' else 'Problem 7.4',
                    color=(0,0,0) if defect=='black' else (.2,.4,.6),
                    size=10 if defect=='size' else 7,duplicate=defect=='duplicate')
                if defect=='missing':Path(index.source['source_pdf']).unlink()
                if defect=='ocr':index.atoms[-1]['extraction_method']='ocr'
                rows=explicit_side_note_rows(index,
                    reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                    changed=['note'] if defect=='changed' else [],
                    exclusions=[dict(lo=index.prefix[1],hi=index.prefix[2])] if defect=='excluded' else [])
                self.assertEqual(rows,[])

    def test_captured_owner_keeps_true_internal_paragraph_and_one_colored_reference(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_pages=[1]),[],[],dict(title='Padded reference',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();self.assertEqual(names['source-main']['page'],names['source-note']['page'])
                p=pdf[names['source-main']['page']]
                body=p.search_for('The mathematical')[0];details=p.search_for('Further details')[0]
                self.assertGreater(details.y0,body.y1)
                note=p.search_for('习题')[0]
                self.assertGreater(note.x0,body.x1)
                self.assertEqual(''.join(p.get_text().split()).count('习题7.4'),1)


if __name__=='__main__':unittest.main()
