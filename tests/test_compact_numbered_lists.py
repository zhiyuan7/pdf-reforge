"""Short source lists keep all items together, including at a real page foot."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.list_layout import compact_numbered_lists, list_paragraphs


def source(count=4):
    texts = ['The generated outline has these parts:',
             *[f'{n}. Section {n}' for n in range(1,count+1)], 'Following paragraph.']
    atoms = [dict(id=f'a{n}',group=f'g{n}',page=0,kind='text',role='text',block_type='text',
                  content=t,length=len(t),bbox=[.15,.2+n*.024,.8,.216+n*.024])
             for n,t in enumerate(texts)]
    return SourceIndex(dict(atoms=atoms,source_page_count=1))


class CompactNumberedListsTests(unittest.TestCase):
    def test_complete_run_includes_intro_without_changing_source(self):
        index=source();before=deepcopy(index.source)
        row,=compact_numbered_lists(index,list_paragraphs(index))
        self.assertEqual(row['groups'],['g1','g2','g3','g4'])
        self.assertEqual((row['keep_lo'],row['list_hi']),(0,index.prefix[5]))
        self.assertEqual(index.source,before)

    def test_long_edited_interrupted_unaligned_or_owned_lists_abstain(self):
        for defect in ['long_run','long_item','unaligned','overlap','page','math','barrier','owner','edit']:
            with self.subTest(defect=defect):
                index=source(7 if defect=='long_run' else 4);atoms=deepcopy(index.source['atoms'])
                if defect=='long_item':atoms[2]['content']+=' detailed explanation'*8;atoms[2]['length']=len(atoms[2]['content'])
                if defect=='unaligned':atoms[2]['bbox'][0]+=.04
                if defect=='overlap':atoms[2]['bbox'][1]=atoms[1]['bbox'][1]
                if defect=='page':atoms[3]['page']=1
                if defect=='math':atoms[2]['kind']='math'
                index=SourceIndex(dict(atoms=atoms,source_page_count=2))
                kw={}
                if defect=='barrier':kw['barriers']=[index.prefix[2]]
                if defect=='owner':kw['skipped']=[(index.prefix[2],index.prefix[3],'aside')]
                if defect=='edit':kw['changed_atoms']=['a2']
                self.assertEqual(compact_numbered_lists(index,list_paragraphs(index),**kw),[])

    def test_ineligible_interior_item_does_not_keep_a_partial_prefix(self):
        index=source();styles=list_paragraphs(index);del styles['g3']
        self.assertEqual(compact_numbered_lists(index,styles),[])

    def test_actual_pdf_keeps_four_items_intro_and_anchors_on_one_page(self):
        with tempfile.TemporaryDirectory() as name:
            project=Path(name)/'latex';index=source()
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                                [],[],dict(title='List pagination',author=''),load_config(),project,sample_mode=True)
            chapter=next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\noindent Padding\\par\\vspace*{\\dimexpr\\textheight-5\\baselineskip\\relax}\n'+chapter.read_text())
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                anchors=pdf.resolve_names()
                pages={anchors[f'source-a{n}']['page'] for n in range(5)}
                self.assertEqual(len(pages),1);self.assertGreater(next(iter(pages)),0)
                text=''.join(p.get_text() for p in pdf)
                for n in range(1,5):self.assertEqual(text.count(f'Section {n}'),1)
                self.assertEqual(text.count('Following paragraph.'),1)


if __name__=='__main__':unittest.main()
