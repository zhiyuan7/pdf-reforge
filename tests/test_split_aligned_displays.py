from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_math_rows import native_aligned_display_runs, single_alignment_row


class SplitAlignedDisplayTests(unittest.TestCase):
    def source(self, root, defect=None):
        path = root/'original.pdf'
        atoms = []
        with pymupdf.open() as pdf:
            p = pdf.new_page(width=500, height=700)
            for n, body in enumerate((r'x &= 1', r'y &= 2', r'\vdots = \vdots', r'z &= 3')):
                x, y = (180 if defect=='staggered' and n==2 else 100), 120+n*20
                if defect=='same_baseline': y=120
                p.insert_text((x,y), '= 1', fontsize=11)
                if defect=='extra' and n==1:p.insert_text((240,y),'= 2',fontsize=11)
                text = (body if n==2 else r'\begin{aligned}'+body+r'\end{aligned}')
                if n==3:text+=r'\tag{4.2}'
                atoms.append(dict(id=f'a{n}',group=f'g{n}',kind='display_math',page=0,
                    role='equation',block_type='equation',extraction_method='native',
                    content=text,length=len(text),bbox=[.12,(108+n*20)/700,.7,(124+n*20)/700]))
            pdf.save(path)
        return SourceIndex(dict(atoms=atoms,source_pdf=str(path),source_page_count=1))

    def test_single_row_parser_rejects_nested_multiple_and_misplaced_relations(self):
        self.assertEqual(single_alignment_row(r'\begin{aligned} x &= y \end{aligned}\tag{1}')['body'],'x &= y')
        for text in (r'\begin{aligned}x&=1\\y&=2\end{aligned}', r'x=1=2',
                     r'\begin{aligned}x&&=1\end{aligned}', r'x<=1', r'x=1\tag{1} tail',
                     r'\begin{aligned}x&=\begin{matrix}1\end{matrix}\end{aligned}',
                     r'x={1', r'x=\text{a sentence}', r'x=1\tag{1}\tag{2}'):
            self.assertIsNone(single_alignment_row(text),text)

    def test_geometry_source_scope_and_all_mathematical_bytes_are_retained(self):
        with tempfile.TemporaryDirectory() as name:
            idx=self.source(Path(name));before=deepcopy(idx.source)
            runs=native_aligned_display_runs(idx,{})
            self.assertEqual(len(runs),1)
            self.assertEqual(runs[0]['atoms'],['a0','a1','a2','a3'])
            self.assertEqual(idx.source,before)
            for a in idx.atoms:
                row=runs[0]['alignment_rows'][a['id']]
                original=a['content'].replace(r'\begin{aligned}','').replace(r'\end{aligned}','').replace('&','').strip()
                self.assertEqual((row['body']+row['tag']).replace('&','').strip(),original)
            self.assertEqual(native_aligned_display_runs(idx,{},barriers=[idx.prefix[1],idx.prefix[2],idx.prefix[3]]),[])
            self.assertEqual(native_aligned_display_runs(idx,{},skipped=[(0,idx.prefix[-1],'excluded')]),[])
            self.assertEqual(native_aligned_display_runs(idx,dict(formula_repairs={a['id']:a['content'] for a in idx.atoms})),[])
            for a in idx.atoms:a['extraction_method']='ocr'
            self.assertEqual(native_aligned_display_runs(idx,{}),[])

    def test_ambiguous_native_relations_do_not_form_a_run(self):
        for defect in ('extra','staggered','same_baseline'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                idx=self.source(Path(name),defect)
                self.assertEqual(native_aligned_display_runs(idx,{}),[])

    def test_compiled_rows_align_and_keep_single_number_and_all_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);idx=self.source(root)
            audit=write_project(idx,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Aligned rows',author=''),load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                page=pdf[0];equals=page.search_for('=')
                self.assertEqual(len(equals),4)
                self.assertLess(max(b.x0 for b in equals)-min(b.x0 for b in equals),.2)
                self.assertTrue(all(8<b.y0-a.y0<30 for a,b in zip(equals,equals[1:])))
                self.assertEqual(page.get_text().count('(4.2)'),1)
                self.assertTrue(all('source-'+a['id'] in pdf.resolve_names() for a in idx.atoms))


if __name__=='__main__':unittest.main()
