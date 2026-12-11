"""Distinct colored reference baselines must survive translated consolidation."""
from copy import deepcopy
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.config import executable, load_config
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.side_notes import explicit_side_note_rows


class ConsolidatedMarginReferenceTests(unittest.TestCase):
    def source(self, root, *, text='习题 2.3 习题 2.4-2.5', second='Problems 2.4-2.5',
               gap=28, color=(.2,.4,.6)):
        path=root/'source.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=700)
            for y in [154,168,182,196]:
                p.insert_text((140,y),'The complete mathematical explanation continues.',fontsize=10)
            p.insert_text((45,155),'Problem 2.3',fontsize=7,color=color)
            p.insert_text((45,155+gap),second,fontsize=7,color=color)
            pdf.save(path)
        atoms=[]
        for key,box,value in [('first',[.28,.20,.90,.245],'The first complete explanatory paragraph. '*2),
                              ('next',[.28,.25,.90,.29],'The next independent explanatory paragraph. '*2),
                              ('note',[.09,.20,.24,.30],text)]:
            atoms.append(dict(id=key,group=key,page=0,kind='text',role='text',block_type='text',
                              content=value,length=len(value),bbox=box,extraction_method='native'))
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_two_references_keep_exact_ranges_and_distinct_paragraph_owners(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            rows=explicit_side_note_rows(index)
            self.assertEqual(len(rows),2)
            self.assertEqual([index.text(*r['main_range']) for r in rows],
                             [a['content'] for a in index.atoms[:2]])
            ranges=[r['note_ranges'][0] for r in rows]
            self.assertEqual(''.join(index.text(*s) for s in ranges),index.atoms[2]['content'])
            self.assertEqual(ranges[0][1],ranges[1][0])
            self.assertEqual([r['note_partitions'][0]['reference'] for r in rows],['2.3','2.4-2.5'])
            self.assertEqual(index.source,before)

    def test_english_references_and_whitespace_remain_literal(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name),text='  Problem 2.3\n  Problems 2.4-2.5  ')
            rows=explicit_side_note_rows(index)
            self.assertEqual(len(rows),2)
            self.assertEqual(''.join(index.text(*r['note_ranges'][0]) for r in rows),index.atoms[2]['content'])

    def test_ambiguous_or_unverified_partitions_abstain(self):
        for options in [dict(second='Problems 2.4-2.6'),dict(gap=9),dict(color=(0,0,0)),
                        dict(text='习题 2.3 附加说明 习题 2.4-2.5')]:
            with self.subTest(options=options), TemporaryDirectory() as name:
                self.assertEqual(explicit_side_note_rows(self.source(Path(name),**options)),[])

    def test_exclusions_and_edits_prevent_partition(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name))
            self.assertEqual(explicit_side_note_rows(index,changed={'note'}),[])
            self.assertEqual(explicit_side_note_rows(index,exclusions=[dict(lo=index.prefix[2],hi=index.prefix[3])]),[])

    def test_compiled_partitions_render_once_beside_their_owners(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root,text='Problem 2.3 Problems 2.4-2.5')
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Consolidated references',author=''),load_config(),project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                text=re.sub(r'\s','',''.join(p.get_text() for p in pdf))
                self.assertEqual(text.count('Problem2.3'),1)
                self.assertEqual(text.count('Problems2.4-2.5'),1)
                self.assertTrue(set(audit['source_anchors'].values())<=pdf.resolve_names().keys())


if __name__=='__main__':unittest.main()
