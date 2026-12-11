"""Adjacent matrices require live relation baselines and an empty gap."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.config import executable, load_config
from book_pipeline.publishing.math_rows import native_adjacent_matrix_rows
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project

DECISIONS = dict(corrections=[],joins=[],exclusions=[],bold_spans=[])

class AdjacentMatrixRowsTests(unittest.TestCase):
    def source(self, root, defect=None):
        path=root/'original.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            p.insert_text((60,100),'Compute the inverse of both matrices below.',fontsize=11)
            p.insert_text((150,300),'A = [ 1 0 ]',fontsize=11)
            p.insert_text((350,325 if defect=='baseline' else 300),'B = [ 0 1 ]',fontsize=11)
            if defect=='gap': p.insert_text((300,300),'and',fontsize=11)
            if defect!='missing_tag':p.insert_text((470,300),'(7.8)',fontsize=11)
            if defect=='extra_equals':p.insert_text((190,320),'=',fontsize=11)
            pdf.save(path)
        matrix=r'\left[\begin{array}{cc}1&0\\0&1\end{array}\right]'
        values=[('prompt','text','text',[.1,.10,.9,.15],'计算以下两个矩阵的逆：'),
                ('left','display_math','equation',[.24,.32,.44,.43],'A='+matrix),
                ('right','display_math','equation',[.57,.32,.85,.43],'B='+matrix+r'.\tag{7.8}')]
        atoms=[dict(id=k,group=k,page=0,kind=kind,role=role,block_type=role,
            bbox=box,content=text,length=len(text),extraction_method='native')
            for k,kind,role,box,text in values]
        if defect=='ocr':atoms[1]['extraction_method']='ocr'
        if defect=='page':atoms[-1]['page']=1
        if defect=='panel':atoms[1]['source_panel']={'id':'p'}
        if defect=='shared':atoms[-1]['group']='left'
        if defect=='overlap':atoms[-1]['bbox'][0]=.43
        if defect=='geometry':atoms[-1]['bbox'][1]+=.03
        if defect=='left_tag':atoms[1]['content']+=r'\tag{7.7}'
        if defect=='wrong_tag':atoms[-1]['content']=atoms[-1]['content'].replace('7.8','7.9')
        if defect=='no_matrix':atoms[-1]['content']='B=0'
        if defect=='untranscribed_tag':atoms[-1]['content']=atoms[-1]['content'].replace(r'\tag{7.8}','')
        if defect=='labelled':atoms[1]['content']=r'\text{(a)}'+atoms[1]['content']
        if defect=='no_column':atoms[0]['bbox'][2]=.5
        for a in atoms:a['length']=len(a['content'])
        return SourceIndex(dict(atoms=atoms,source_pdf=str(path),source_page_count=1))

    def test_preserves_each_source_atom_and_final_number(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            row,=native_adjacent_matrix_rows(index,DECISIONS)
            self.assertEqual([c['atom'] for c in row['cells']],['left','right'])
            self.assertEqual((row['lo'],row['hi']),(index.prefix[1],index.prefix[3]))
            self.assertEqual(index.source,before)

    def test_reviewed_ocr_labels_still_require_live_glyphs(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name),'ocr')
            self.assertEqual(native_adjacent_matrix_rows(index,DECISIONS),[])
            reviewed={**DECISIONS,'reviewed_prose_pages':[1]}
            self.assertEqual(len(native_adjacent_matrix_rows(index,reviewed)),1)
            index=self.source(Path(name),'gap')
            for a in index.atoms:a['extraction_method']='ocr'
            self.assertEqual(native_adjacent_matrix_rows(index,reviewed),[])

    def test_ambiguous_geometry_glyphs_and_boundaries_abstain(self):
        for defect in ['baseline','gap','extra_equals','missing_tag','wrong_tag','left_tag',
                       'ocr','page','panel','shared','overlap','geometry','no_matrix',
                       'no_column','untranscribed_tag','labelled','barrier','partial','skipped','edit','repair']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),defect);d=deepcopy(DECISIONS)
                if defect=='edit':d['corrections']=[dict(atom='left')]
                if defect=='repair':d['formula_repairs']={'right':'B=1'}
                barriers=[index.prefix[2]] if defect=='barrier' else [index.prefix[1]+1] if defect=='partial' else []
                skipped=[(index.prefix[2],index.prefix[3],'excluded')] if defect=='skipped' else []
                self.assertEqual(native_adjacent_matrix_rows(index,d,barriers,skipped),[])

    def test_actual_pdf_keeps_both_matrices_number_and_anchors_on_one_row(self):
        if not executable('xelatex'):self.skipTest('XeTeX unavailable')
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root)
            audit=write_project(index,DECISIONS,[],[],dict(title='矩阵同行',author=''),
                                load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(sum(v['method']=='native_adjacent_horizontal_matrix_row'
                for v in audit['source_order_layout']),1)
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                self.assertEqual(len(pdf),1);p=pdf[0]
                equals=p.search_for('=');self.assertEqual(len(equals),2)
                self.assertLess(abs(equals[0].y0-equals[1].y0),.5)
                self.assertEqual(len(p.search_for('(7.8)')),1)
                self.assertEqual(p.get_text().count('0')+p.get_text().count('1'),8)
                self.assertTrue(all('source-'+a['id'] in pdf.resolve_names() for a in index.atoms))

if __name__=='__main__':unittest.main()
