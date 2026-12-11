"""Missing marginal geometry must be proved by live ink and reference IDs."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows, include_following_display
from book_pipeline.config import executable, load_config
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class ReviewedMarginGroupTests(unittest.TestCase):
    def atom(self, key, text, box, role='text', kind='text'):
        return dict(id=key,group=key,page=0,content=text,length=len(text),bbox=box,
                    role=role,kind=kind,block_type=role,extraction_method='native')

    def consolidated(self, root, defect='none'):
        path=root/'source.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            for y in [150,164,178,220,234,248,380,394,408]:
                p.insert_text((150,y),'Ordinary mathematical prose in the main column.',fontsize=10)
            color=(.2,.4,.6) if defect!='black' else (0,0,0)
            for y,text in [(150,'Appendix A'),(159,'Big O notation'),(220,'Appendix B.4'),
                           (229,'Matrix types'),(246,'Problem 3.2'),(394,'Problem 3.3')]:
                p.insert_text((45,y),text,fontsize=8,color=color)
            if defect=='extra':p.insert_text((45,500),'Problem 3.4',fontsize=8,color=color)
            pdf.save(path)
        atoms=[self.atom('first','这是第一个完整的数学说明段落。'*4,[.25,.17,.85,.23]),
               self.atom('second','这是第二个完整的数学说明段落。'*4,[.25,.25,.85,.32]),
               self.atom('third','这是第三个完整的数学说明段落。'*4,[.25,.46,.85,.52]),
               # The final reference is outside this corrupted source box.
               self.atom('note','附录A\n大O记号\n附录B.4\n矩阵类型\n习题3.2\n习题3.3',
                         [.075,.175,.215,.32],'page_footnote')]
        if defect=='identity':atoms[-1]['content']=atoms[-1]['content'].replace('3.3','3.5')
        if defect=='description':atoms[-1]['content']=atoms[-1]['content'].replace('大O记号','')
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_mixed_references_recover_outside_bad_box_with_literal_ranges(self):
        with TemporaryDirectory() as name:
            index=self.consolidated(Path(name));before=deepcopy(index.source)
            rows=explicit_side_note_rows(index,reviewed_prose_pages=[1])
            self.assertEqual(len(rows),3)
            self.assertEqual([len(r['note_ranges']) for r in rows],[1,2,1])
            ranges=[s for r in rows for s in r['note_ranges']]
            self.assertEqual(''.join(index.text(*s) for s in ranges),index.atoms[-1]['content'])
            self.assertEqual([r['main_range'] for r in rows],
                             [index.prefix[n:n+2] for n in range(3)])
            self.assertGreater(rows[-1]['note_bbox'][1],index.atoms[-1]['bbox'][3])
            self.assertEqual(index.source,before)

    def test_review_does_not_override_reference_identity_ink_or_source_boundaries(self):
        for defect in ['unreviewed','black','identity','extra','description','changed','excluded','ocr']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index=self.consolidated(Path(name),defect)
                if defect=='ocr':index.atoms[-1]['extraction_method']='ocr'
                rows=explicit_side_note_rows(index,
                    reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                    changed=['note'] if defect=='changed' else [],
                    exclusions=[dict(lo=index.prefix[3],hi=index.prefix[4])] if defect=='excluded' else [])
                self.assertEqual(rows,[])

    def test_split_bold_label_and_body_own_a_margin_reference_as_one_paragraph(self):
        with TemporaryDirectory() as name:
            path=Path(name)/'source.pdf'
            with pymupdf.open() as pdf:
                p=pdf.new_page(width=600,height=800)
                p.insert_text((150,150),'Beyond descent:',fontname='hebo',fontsize=10)
                p.insert_text((235,150),'New methods improve convergence.',fontsize=10)
                for y in [163,176,189]:
                    p.insert_text((150,y),'The full paragraph continues in its original column.',fontsize=10)
                p.insert_text((30,185),'Problem 3.2',fontsize=8,color=(.2,.4,.6))
                pdf.save(path)
            atoms=[self.atom('label','超越梯度下降：',[.25,.174,.385,.19],'paragraph_title'),
                   self.atom('body','许多方法可以改善收敛速度，完整段落继续说明这些方法的作用。'*3,[.392,.174,.85,.24]),
                   self.atom('note','习题3.2',[.05,.22,.16,.235],'page_footnote')]
            index=SourceIndex(dict(source_pdf=str(path),atoms=atoms));before=deepcopy(index.source)
            rows=explicit_side_note_rows(index,reviewed_prose_pages=[1])
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['main_range'],[0,index.prefix[2]])
            self.assertEqual(rows[0]['note_ranges'],[index.prefix[2:4]])
            self.assertEqual(index.source,before)
            self.assertEqual(explicit_side_note_rows(index),[])
            project=Path(name)/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_pages=[1]),[],[],dict(title='Captured run-in label',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();p=pdf[names['source-label']['page']]
                self.assertEqual(names['source-label']['page'],names['source-note']['page'])
                a,b=[pymupdf.Point(names['source-'+k]['to'])*p.transformation_matrix for k in ['label','body']]
                self.assertAlmostEqual(a.y,b.y,delta=1)
                traces=p.get_texttrace()
                strokes={(c[0],round(c[2][0],2),round(c[2][1],2))
                         for s in traces if s['type']==1 for c in s['chars']}
                def styles(text):
                    boxes=p.search_for(text);self.assertTrue(boxes)
                    return [bool(s['flags']&16) or (c[0],round(c[2][0],2),round(c[2][1],2)) in strokes
                        for s in traces if s['type']==0 for c in s['chars']
                        if any(box.contains(pymupdf.Point((c[3][0]+c[3][2])/2,(c[3][1]+c[3][3])/2)) for box in boxes)
                        and chr(c[0]).strip()]
                self.assertTrue(all(styles('超越梯度下降')))
                self.assertFalse(any(styles('许多方法可以改善收敛速度')))

    def test_tall_reference_aligned_with_final_body_line_keeps_following_display(self):
        with TemporaryDirectory() as name:
            path=Path(name)/'source.pdf'
            with pymupdf.open() as pdf:
                p=pdf.new_page(width=600,height=800)
                for y in [150,164]:p.insert_text((100,y),'Show the following matrix identity:',fontsize=10)
                for y,text in [(164,'Appendix B.4'),(174,'Permutation'),(184,'matrix')]:
                    p.insert_text((500,y),text,fontsize=8,color=(.2,.4,.6))
                p.insert_text((300,185),'Sa[XP] = Sa[X]P',fontsize=10)
                pdf.save(path)
            atoms=[self.atom('body','证明下列置换矩阵恒等式，并检查输入和输出的关系：'*3,[.1667,.174,.78,.208]),
                   self.atom('note','附录B.4\n置换矩阵',[.833,.197,.925,.232]),
                   self.atom('display',r'Sa[XP]=Sa[X]P',[.5,.22,.78,.24],'equation','display_math')]
            index=SourceIndex(dict(source_pdf=str(path),atoms=atoms))
            rows=explicit_side_note_rows(index)
            self.assertEqual(len(rows),1)
            self.assertEqual(include_following_display(index,rows)[0]['following_range'],index.prefix[2:4])

    def test_full_overlap_owner_takes_precedence_over_preceding_paragraph_tail(self):
        with TemporaryDirectory() as name:
            path=Path(name)/'source.pdf'
            with pymupdf.open() as pdf:
                p=pdf.new_page(width=600,height=800)
                for y in [150,158,177,190]:
                    p.insert_text((150,y),'Ordinary mathematical prose in the main column.',fontsize=10)
                for y,text in [(166,'Appendix B.4'),(175,'Matrices')]:
                    p.insert_text((45,y),text,fontsize=8,color=(.2,.4,.6))
                pdf.save(path)
            atoms=[self.atom('previous','The preceding paragraph has a small tail overlap. '*2,[.25,.17,.85,.202]),
                   self.atom('owner','This paragraph fully overlaps and owns the marginal reference. '*2,[.25,.205,.85,.25]),
                   self.atom('note','附录B.4\n矩阵',[.075,.198,.17,.222])]
            index=SourceIndex(dict(source_pdf=str(path),atoms=atoms))
            rows=explicit_side_note_rows(index)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['main_range'],index.prefix[1:3])
            self.assertEqual(rows[0]['note_ranges'],[index.prefix[2:4]])


if __name__=='__main__':unittest.main()
