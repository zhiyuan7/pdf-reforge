"""Literal example pairs must survive real pagination and preserve anchors."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_examples import native_examples, literal_example_pairs


class LiteralExamplePairTests(unittest.TestCase):
    def source(self, root):
        source=root/'source.pdf';atoms=[]
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            for n,label in enumerate(['Input: ', 'Output: ']*2):
                y=100+14*n;value=f'example value {n}.'
                page.insert_text((40,y),label,fontname='hebo',fontsize=10)
                x=40+pymupdf.get_text_length(label,fontname='hebo',fontsize=10)
                page.insert_text((x,y),value,fontsize=10)
                text=label+value
                atoms.append(dict(id=str(n),group=str(n),page=0,kind='text',role='text',
                    block_type='text',extraction_method='native',content=text,length=len(text),
                    bbox=[.08,(y-10.75)/700,.8,(y+3)/700]))
            pdf.save(source)
        return SourceIndex(dict(source_pdf=str(source),source_page_count=1,atoms=atoms))

    def test_only_repeated_alternating_complete_labels_form_pairs(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            labels=native_examples(index,pages=[1])[1]
            rows=literal_example_pairs(index,labels)
            self.assertEqual([r['atoms'] for r in rows],[['0','1'],['2','3']])
            self.assertEqual(index.source,before)
            for defect in ('barrier','unlabeled','same_label','page','wrong_value','scan'):
                edited=SourceIndex(deepcopy(index.source));known=deepcopy(labels);barriers=[]
                if defect=='barrier':barriers=[dict(lo=index.prefix[1],hi=index.prefix[2])]
                if defect=='unlabeled':known.pop('1')
                if defect=='same_label':known['1'][0]['quote']='Input:'
                if defect=='page':edited.atoms[1]['page']=1
                if defect=='wrong_value':
                    edited.atoms[1]['content']=edited.atoms[1]['content'].replace('value','other')
                    known=native_examples(edited,pages=[1])[1]
                if defect=='scan':
                    for a in edited.atoms:a['extraction_method']='ocr'
                with self.subTest(defect=defect):
                    self.assertEqual(literal_example_pairs(edited,known,barriers),[])

    def test_compiled_short_pairs_stay_together_under_page_pressure(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_ink_pages=[1]),[],[],dict(title='Literal examples',author=''),
                load_config(),project,sample_mode=True)
            chapter=next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\noindent Padding\\par\\vspace*{\\dimexpr\\textheight-2\\baselineskip\\relax}\n'+chapter.read_text())
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();text=''.join(p.get_text() for p in pdf)
                self.assertEqual(len([r for r in audit['source_order_layout'] if r['method']=='native_literal_example_pair']),2)
                self.assertEqual(names['source-0']['page'],names['source-1']['page'])
                self.assertEqual(names['source-2']['page'],names['source-3']['page'])
                for n in range(4):self.assertEqual(text.count(f'example value {n}.'),1)
                self.assertGreater(names['source-0']['page'],0)
                page=pdf[names['source-1']['page']]
                if names['source-1']['page']==names['source-2']['page']:
                    output=page.search_for('example value 1.')[0]
                    following=page.search_for('example value 2.')[0]
                    self.assertGreater(following.y0-output.y1,4)

    def test_long_pair_can_break_and_retains_each_destination_once(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Long pair',author=''),load_config(),project,sample_mode=True)
            chapter=next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\begin{BookLiteralPair}\n'+''.join(
                f'\\hypertarget{{line-{n}}}{{}}Long example line {n}.\\par\n' for n in range(90))+
                '\\end{BookLiteralPair}\n')
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                self.assertGreater(len(pdf),1)
                self.assertTrue(all(f'line-{n}' in pdf.resolve_names() for n in range(90)))
                text=''.join(p.get_text() for p in pdf)
                for n in range(90):self.assertEqual(text.count(f'Long example line {n}.'),1)


if __name__=='__main__':unittest.main()
