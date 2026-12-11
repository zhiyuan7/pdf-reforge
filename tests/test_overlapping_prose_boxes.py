from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_prose import fragmented_native_prose


class OverlappingProseBoxesTests(unittest.TestCase):
    def test_whole_line_box_and_equal_height_suffix_partition_live_ink(self):
        for defect in ('none','missing_suffix','different_line','unreviewed','changed'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                root=Path(name);path=root/'source.pdf'
                prefix='The model is simple. '
                tail='If its matrix is invertible, the linear'
                x=40+pymupdf.get_text_length(prefix,fontsize=10)
                edge=x+pymupdf.get_text_length(tail,fontsize=10)
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,100),prefix,fontsize=10)
                    if defect!='missing_suffix':p.insert_text((x,112 if defect=='different_line' else 100),tail,fontsize=10)
                    p.insert_text((40,112),'transform can be inverted.',fontsize=10)
                    pdf.save(path)
                atoms=[dict(id=str(n),group=str(n),page=0,kind='text',role='text',block_type='text',
                    content=text,length=len(text),extraction_method='native',bbox=box)
                    for n,text,box in [(0,'模型很简单。',[40/500,89/700,edge/500,103/700]),
                        (1,'若矩阵可逆，则线性',[x/500,89/700,edge/500,103/700]),
                        (2,'变换就可逆。',[40/500,101/700,edge/500,115/700])]]
                index=SourceIndex(dict(source_pdf=str(path),atoms=atoms));before=deepcopy(index.source)
                rows=fragmented_native_prose(index,reviewed_pages=[] if defect=='unreviewed' else [1],
                    changed=['1'] if defect=='changed' else [])
                pairs={(r['left'],r['right']) for r in rows}
                if defect=='none':self.assertEqual(pairs,{('0','1'),('1','2')})
                else:self.assertNotIn(('0','1'),pairs)
                self.assertEqual(index.source,before)

    def source(self, root, *, indent=0, leading=12, actual_tail=True):
        path=root/'source.pdf'
        start='The explanation begins with several variables and continues'
        prefix='with their updated embeddings.'
        suffix=' For convergence,'
        x=40+pymupdf.get_text_length(prefix,fontsize=10)
        width=max(pymupdf.get_text_length(s,fontsize=10) for s in
                  [start,prefix+suffix,'the function must be a contraction mapping.'])
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            p.insert_text((40,100),start,fontsize=10)
            p.insert_text((40,112),prefix+(suffix if actual_tail else ''),fontsize=10)
            p.insert_text((40+indent,112+leading),'the function must be a contraction mapping.',fontsize=10)
            p.insert_text((40,112+2*leading),'This completes the explanation.',fontsize=10)
            pdf.save(path)
        atoms=[dict(id=str(n),group=str(n),page=0,kind='text',role='text',block_type='text',
                    content=s,length=len(s),extraction_method='native',bbox=b)
               for n,s,b in [(0,start+' '+prefix,[40/500,89/700,(40+width)/500,115/700]),
                             (1,suffix+' the function must be a contraction mapping. This completes the explanation.',
                              [x/500,101/700,(40+width)/500,(115+2*leading)/700])]]
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_reviewed_live_wrap_partitions_overlapping_boxes_without_changing_source(self):
        with tempfile.TemporaryDirectory() as name:
            idx=self.source(Path(name));before=deepcopy(idx.source)
            self.assertEqual(fragmented_native_prose(idx),[])
            rows=fragmented_native_prose(idx,reviewed_pages=[1])
            self.assertEqual([(r['left'],r['right'],r['boundary']) for r in rows],
                             [('0','1','same_source_baseline')])
            self.assertEqual(idx.source,before)
            for a in idx.atoms:a.update(content='校订中文段落',length=6)
            self.assertEqual(len(fragmented_native_prose(SourceIndex(idx.source),reviewed_pages=[1])),1)

    def test_geometry_alone_cannot_join_indented_spaced_or_missing_tail(self):
        for opts in [dict(indent=15),dict(leading=24),dict(actual_tail=False)]:
            with self.subTest(opts=opts),tempfile.TemporaryDirectory() as name:
                self.assertEqual(fragmented_native_prose(self.source(Path(name),**opts),reviewed_pages=[1]),[])

    def test_ocr_structure_edits_and_exclusions_still_block(self):
        for defect in ['ocr','heading','edit','exclude','registry','panel']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                idx=self.source(Path(name));registry=[];exclusions=[];changed=[]
                if defect=='ocr':idx.atoms[1]['extraction_method']='ocr'
                if defect=='heading':idx.atoms[1]['role']='paragraph_title'
                if defect=='edit':changed=['1']
                if defect=='exclude':exclusions=[dict(lo=idx.prefix[1],hi=idx.prefix[2])]
                if defect=='registry':registry=[dict(lo=idx.prefix[1],hi=idx.prefix[2])]
                if defect=='panel':idx.atoms[1]['source_panel']={'id':'panel'}
                self.assertEqual(fragmented_native_prose(idx,registry,exclusions,changed,reviewed_pages=[1]),[])

    def test_equal_left_shared_baseline_needs_live_hyphenated_word_ending(self):
        for defect in ('none','no_hyphen','no_period','lowercase','indented','unreviewed','edited','ocr'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                path=Path(name)/'source.pdf'
                previous='The model uses a nonlinear transforma'+('' if defect=='no_hyphen' else '-')
                shared=('tion ' if defect=='no_period' else 'tion. ')+('this' if defect=='lowercase' else 'This')+' formulation is efficient'
                edge=40+max(pymupdf.get_text_length(s,fontsize=10) for s in (previous,shared))
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,100),previous,fontsize=10)
                    p.insert_text((40,112),shared,fontsize=10)
                    p.insert_text((55 if defect=='indented' else 40,124),'and retains every original variable.',fontsize=10)
                    pdf.save(path)
                atoms=[dict(id=str(n),group=str(n),page=0,kind='text',role='text',block_type='text',
                    content=text,length=len(text),extraction_method='native',bbox=box)
                    for n,text,box in [(0,'模型采用非线性变换。',[40/500,89/700,edge/500,115/700]),
                        (1,'这种表述计算高效，并保留每个原始变量。',[40/500,101/700,edge/500,127/700])]]
                if defect=='ocr':atoms[1]['extraction_method']='ocr'
                index=SourceIndex(dict(source_pdf=str(path),atoms=atoms));before=deepcopy(index.source)
                rows=fragmented_native_prose(index,reviewed_pages=[] if defect=='unreviewed' else [1],
                                             changed=['1'] if defect=='edited' else [])
                self.assertEqual([(r['left'],r['right']) for r in rows],[('0','1')] if defect=='none' else [])
                self.assertEqual(index.source,before)
