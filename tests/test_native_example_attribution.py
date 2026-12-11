"""Live right-aligned source citations stay attached to proven example pairs."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_examples import native_examples,literal_example_pairs,literal_pair_attributions
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project


class ExampleAttributionTests(unittest.TestCase):
    def source(self,root,*,attribution='(result from Rivers et al., 2024)',right=460):
        path=root/'original.pdf';atoms=[]
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            for n in range(4):
                label=['Input example:','Output example:'][n%2];value=f' Example value {n}.';y=100+n*16
                page.insert_text((40,y),label,fontname='hebo',fontsize=10,color=(.6,.4,.3))
                x=40+pymupdf.get_text_length(label,fontname='hebo',fontsize=10)
                page.insert_text((x,y),value,fontsize=10,color=(.6,.4,.3))
                text=['输入示例：','输出示例：'][n%2]+value
                atoms.append(dict(id=str(n),group=str(n),page=0,kind='text',role='text',block_type='text',
                    extraction_method='native',content=text,length=len(text),bbox=[.08,(y-10.75)/700,.92,(y+3)/700]))
            width=pymupdf.get_text_length(attribution,fontsize=9)
            page.insert_text((right-width,166),attribution,fontsize=9)
            box=page.get_text('dict')['blocks'][-1]['bbox'];pdf.save(path)
        text='（结果来自Rivers等人，2024）'
        atoms.append(dict(id='credit',group='credit',page=0,kind='text',role='text',block_type='text',
            extraction_method='native',content=text,length=len(text),bbox=[v/(500 if n%2==0 else 700) for n,v in enumerate(box)]))
        return SourceIndex(dict(source_pdf=str(path),source_page_count=1,atoms=atoms))

    def pairs(self,index):
        ink,labels=native_examples(index,pages=[1]);return literal_example_pairs(index,labels)

    def test_native_parentheses_right_edge_author_and_year_confirm_translated_credit(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source);pairs=self.pairs(index)
            self.assertEqual(len(pairs),2)
            row,=literal_pair_attributions(index,pairs)
            self.assertEqual(row['atom'],'credit');self.assertEqual(row['previous_pair_atoms'],['2','3'])
            self.assertEqual(row['alignment'],'right');self.assertEqual(index.source,before)

    def test_missing_citation_geometry_author_year_role_or_barrier_abstains(self):
        for defect in ['left','year','author','unparenthesized','ocr','page','role','edited','absent_pdf']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),right=300 if defect=='left' else 460,
                    attribution='result from Rivers et al., 2024' if defect=='unparenthesized' else '(result from Rivers et al., 2024)')
                pairs=self.pairs(index);source=deepcopy(index.source);a=source['atoms'][-1];barriers=[]
                if defect=='year':a['content']=a['content'].replace('2024','2023')
                if defect=='author':a['content']=a['content'].replace('Rivers','Fields')
                if defect=='ocr':a['extraction_method']='ocr'
                if defect=='page':a['page']=1
                if defect=='role':a['role']='paragraph_title'
                if defect=='edited':barriers=[dict(lo=index.prefix[-2],hi=index.prefix[-1])]
                if defect=='absent_pdf':source['source_pdf']+='missing'
                self.assertEqual(literal_pair_attributions(SourceIndex(source),pairs,barriers),[])

    def test_actual_pdf_keeps_right_credit_with_last_pair_and_searchable_values_once(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],reviewed_ink_pages=[1]),
                [],[],dict(title='例句',author=''),load_config(),project,sample_mode=True)
            chapter=next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\noindent Padding\\par\\vspace*{\\dimexpr\\textheight-5\\baselineskip\\relax}\n'+chapter.read_text())
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();self.assertEqual(names['source-credit']['page'],names['source-3']['page'])
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('Rivers'),1)
                for n in range(4):self.assertEqual(text.count(f'Example value {n}.'),1)
                page=pdf[names['source-credit']['page']];ss=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans']]
                credit=next(s for s in ss if 'Rivers' in s['text'])
                self.assertGreater(credit['bbox'][0],page.rect.width*.45)
            tex=chapter.read_text();self.assertEqual(tex.count('\\raggedleft'),1)

if __name__=='__main__':unittest.main()
