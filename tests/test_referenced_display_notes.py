"""An exercise cited by an introduction may be printed beside its next formula."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf
from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.side_notes import explicit_side_note_rows, include_following_display


class ReferencedDisplayNoteTests(unittest.TestCase):
    def source(self, root, defect='none'):
        path=root/'original.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            p.insert_text((90,252),'The closed form follows from Problem 7.3.',fontsize=10)
            p.insert_text((90,266),'Its complete expression is given below:',fontsize=10)
            p.insert_text((100,310),'D(x,y) = 1/2 (x-y)^2 + C',fontsize=10)
            p.insert_text((493,250),'Appendix C.5',fontsize=8,color=(.2,.4,.6))
            p.insert_text((493,305),'Problem '+('7.4' if defect=='wrong_ink' else '7.3'),
                          fontsize=10 if defect=='large' else 8,
                          color=(0,0,0) if defect=='black' else (.2,.4,.6))
            pdf.save(path)
        atoms=[]
        data=[('main','text','text','The closed form follows from Problem 7.3. Its complete expression is given below:',[.15,.30,.78,.34]),
              ('display','display_math','equation',r'D(x,y)=\frac12\|x-y\|^2+C\tag{7.2}',[.16,.365,.78,.40]),
              ('appendix','text','aside_text','Appendix C.5',[.82,.30,.97,.32]),
              ('exercise','text','aside_text','Problem 7.3',[.82,.37,.97,.39])]
        for key,kind,role,text,box in data:
            atoms.append(dict(id=key,group=key,page=0,kind=kind,role=role,block_type=role,
                              content=text,length=len(text),bbox=box,extraction_method='native'))
        if defect=='no_colon':atoms[0]['content']=atoms[0]['content'][:-1]+'.'
        if defect=='unmentioned':atoms[0]['content']=atoms[0]['content'].replace('7.3','7.4')
        if defect=='outside':atoms[-1]['bbox']=[.82,.41,.97,.43]
        if defect=='overlap':atoms[-1]['bbox']=[.76,.37,.90,.39]
        if defect=='prose':atoms[-1]['role']='text'
        if defect=='long_display':atoms[1]['bbox'][3]=.65
        if defect=='no_ink':path.unlink()
        for atom in atoms:atom['length']=len(atom['content'])
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_only_reviewed_referenced_small_colored_ink_joins_bounded_display(self):
        for defect in ('none','unreviewed','no_colon','unmentioned','wrong_ink','outside',
                       'overlap','prose','long_display','no_ink','large','black','changed','barrier'):
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index=self.source(Path(name),defect);before=deepcopy(index.source)
                rows=explicit_side_note_rows(index,reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                    changed=['exercise'] if defect=='changed' else [],
                    exclusions=[dict(lo=index.prefix[1],hi=index.prefix[2])] if defect=='barrier' else [])
                extra=[r for r in rows if r.get('display_reference_evidence')]
                self.assertEqual(len(extra),int(defect=='none'))
                if extra:
                    row,=extra
                    self.assertEqual([index.text(*s) for s in row['note_ranges']],['Appendix C.5','Problem 7.3'])
                    self.assertEqual(include_following_display(index,rows)[0]['following_range'],index.prefix[1:3])
                self.assertEqual(index.source,before)

    def test_compiled_reference_stays_small_colored_beside_searchable_formula(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);cfg=load_config()
            cfg.update(float_assets=True,start_page_levels=[])
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_pages=[1]),[],[],dict(title='Reference test',author=''),cfg,project)
            row,=[r for r in audit['source_order_layout'] if r.get('display_reference_evidence')]
            self.assertEqual(len(row['note_ranges']),2)
            result=compile_project(project,{n:executable(n,cfg[n]) for n in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(names['source-exercise']['page'],names['source-display']['page'])
                self.assertTrue(all('source-'+a['id'] in names for a in index.atoms))
                page=pdf[names['source-display']['page']]
                self.assertEqual(len(page.search_for('(7.2)')),1)
                self.assertEqual(sum(p.get_text().count('Problem 7.3') for p in pdf),2)
                spans=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans']]
                note=[s for s in spans if 'Problem 7.3' in s['text'] and s['color']!=0]
                self.assertEqual(len(note),1)
                self.assertLess(note[0]['size'],9)
                number,=page.search_for('(7.2)')
                self.assertGreater(note[0]['bbox'][0],number.x1)
                self.assertLess(abs(note[0]['bbox'][1]-number.y0),28)


if __name__=='__main__':unittest.main()
