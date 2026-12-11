"""A measured margin-note introduction must not split a native derivation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_math_rows import native_aligned_display_runs, single_alignment_row
from book_pipeline.publishing.side_notes import explicit_side_note_rows, include_following_display


class CapturedAlignedDerivationTests(unittest.TestCase):
    def source(self, root, defect=None):
        path=root/'original.pdf'
        atoms=[]
        def atom(key, text, box, kind='text', role='text'):
            return dict(id=key,group=key,content=text,length=len(text),bbox=box,
                page=0,kind=kind,role=role,block_type=role,extraction_method='native')
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            for y in (100,112,124):
                page.insert_text((75,y),'The complete model minimizes the loss function:',fontsize=10)
            page.insert_text((410,108),'Notebook 4.1',fontsize=8,color=(.2,.4,.6))
            atoms=[atom('intro','完整的数学段落解释模型的参数、损失函数以及下列最优值的定义：'*2,
                        [.15,88/700,.75,128/700]),
                   atom('note','笔记本4.1',[.82,98/700,.98,112/700])]
            for n, body in enumerate((r'z = \underset{x}{\text{argmin}} L[x]',
                                      r'= \underset{x}{\text{argmin}} \sum_i (f[x_i]-y_i)^2',
                                      r'= \underset{x}{\text{argmin}} \sum_i (a+b x_i-y_i)^2\tag{4.7}')):
                y=181+35*n
                page.insert_text((190 if defect=='staggered' and n==1 else 160,y),'= 1',fontsize=11)
                if defect=='extra_equals' and n==1:page.insert_text((250,y),'=',fontsize=11)
                atoms.append(atom(f'eq{n}',body,[.27,(y-15)/700,.75,(y+10)/700],
                                  'display_math','equation'))
            pdf.save(path)
        if defect=='ocr':atoms[3]['extraction_method']='ocr'
        if defect=='prose':atoms[3].update(kind='text',role='text')
        if defect=='missing_lhs':atoms[2]['content']=atoms[2]['content'][2:].lstrip()
        return SourceIndex(dict(atoms=atoms,source_pdf=str(path),source_page_count=1))

    def test_continuations_require_native_aligned_relations_and_keep_all_bytes(self):
        for defect in (None,'staggered','extra_equals','missing_lhs'):
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                idx=self.source(Path(name),defect);before=deepcopy(idx.source)
                runs=native_aligned_display_runs(idx,{})
                self.assertEqual(bool(runs),defect is None)
                if runs:
                    self.assertEqual(runs[0]['atoms'],['eq0','eq1','eq2'])
                    for atom in idx.atoms[2:]:
                        row=runs[0]['alignment_rows'][atom['id']]
                        self.assertEqual((row['body']+row['tag']).replace('&',''),atom['content'])
                self.assertEqual(idx.source,before)
        self.assertIsNone(single_alignment_row(r'x = \text{ordinary prose}'))

    def test_measured_note_captures_the_complete_chain_and_honors_barriers(self):
        for defect in (None,'staggered','extra_equals','ocr','prose','edited','barrier'):
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                idx=self.source(Path(name),defect);before=deepcopy(idx.source)
                rows=explicit_side_note_rows(idx)
                self.assertEqual(len(rows),1)
                barriers=[dict(lo=idx.prefix[3],hi=idx.prefix[4])] if defect=='barrier' else []
                changed=['eq1'] if defect=='edited' else []
                extended=include_following_display(idx,rows,barriers,changed)[0]
                self.assertEqual('following_alignment' in extended,defect is None)
                if defect is None:self.assertEqual(extended['following_range'],[idx.prefix[2],idx.prefix[-1]])
                else:self.assertLess(extended.get('following_range',[0,0])[1],idx.prefix[-1])
                self.assertEqual(idx.source,before)

    def test_actual_pdf_preserves_alignment_number_note_and_source_destinations(self):
        with TemporaryDirectory() as name:
            root=Path(name);idx=self.source(root)
            project=root/'latex'
            audit=write_project(idx,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Measured derivation',author=''),load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            row=next(r for r in audit['source_order_layout'] if r.get('following_alignment'))
            self.assertEqual(row['following_alignment']['atoms'],['eq0','eq1','eq2'])
            result=compile_project(project,{k:executable(k) for k in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                self.assertEqual(len(pdf),1)
                equals=pdf[0].search_for('=')
                self.assertEqual(len(equals),3)
                self.assertLess(max(b.x0 for b in equals)-min(b.x0 for b in equals),.2)
                self.assertTrue(all(10<b.y0-a.y0<55 for a,b in zip(equals,equals[1:])))
                self.assertEqual(pdf[0].get_text().count('(4.7)'),1)
                self.assertTrue(all('source-'+a['id'] in pdf.resolve_names() for a in idx.atoms))
                self.assertEqual(''.join(pdf[0].get_text().split()).count('笔记本4.1'),1)


if __name__=='__main__':unittest.main()
