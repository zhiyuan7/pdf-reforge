"""Small translated margin lines retain their native reference grouping."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.config import executable, load_config
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_margin_notes import native_margin_evidence
from book_pipeline.publishing.side_notes import explicit_side_note_rows


class FragmentedMarginTests(unittest.TestCase):
    def source(self, root, defect=None):
        path=root/'source.pdf'
        atoms=[]
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            for y in range(150,211,12):
                p.insert_text((90,y),'The original full mathematical paragraph continues here.',fontsize=10)
            atoms.append(dict(id='body',group='body',page=0,kind='text',role='text',block_type='text',
                content='这是完整的数学正文，旁注只能出现在独立侧栏。'*4,
                bbox=[.15,.17,.75,.27],extraction_method='native'))
            for n,(label,translation) in enumerate([('Notebook 7.2','笔记本7.2'),('Encoding','图'),('graphs','编码')]):
                y=158+10*n+(20 if defect=='gap' and n else 0)
                color=(.2,.4,.6) if defect!='color' or n==0 else (.8,.2,.2)
                width=pymupdf.get_text_length(label,fontsize=8)
                x=510-width/2
                p.insert_text((x,y),label,fontsize=8,color=color)
                box=[x/600,(y-8)/800,(x+width)/600,(y+2)/800]
                atoms.append(dict(id=f'n{n}',group=f'n{n}',page=0,kind='text',role='text',block_type='text',
                    content=translation,bbox=box,extraction_method='native'))
            pdf.save(path)
        for atom in atoms:
            atom['length']=len(atom['content'])
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_native_leading_joins_three_translated_lines_in_one_side_note(self):
        with TemporaryDirectory() as directory:
            index=self.source(Path(directory))
            self.assertEqual(set(native_margin_evidence(index)),{'n0','n1','n2'})
            rows=explicit_side_note_rows(index)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['note_ranges'],[[index.prefix[1],index.prefix[4]]])
            self.assertEqual(index.text(*rows[0]['note_ranges'][0]),'笔记本7.2图编码')
            self.assertEqual(rows[0]['inferred_note_groups'],['n0'])

    def test_blank_native_line_or_different_ink_preserves_note_boundaries(self):
        for defect in ['gap','color']:
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                index=self.source(Path(directory),defect)
                rows=explicit_side_note_rows(index)
                self.assertFalse(any(r==[index.prefix[1],index.prefix[4]]
                    for row in rows for r in row['note_ranges']))

    def test_edited_or_excluded_fragment_cannot_be_swallowed_by_chain(self):
        for defect in ['changed','excluded']:
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                index=self.source(Path(directory))
                kwargs=({'changed':['n1']} if defect=='changed' else
                    {'exclusions':[dict(lo=index.prefix[2],hi=index.prefix[3])]})
                rows=explicit_side_note_rows(index,**kwargs)
                self.assertFalse(any(lo<=index.prefix[2] and hi>=index.prefix[3]
                    for row in rows for lo,hi in row['note_ranges']))

    def test_short_translation_requires_live_native_ink(self):
        with TemporaryDirectory() as directory:
            index=self.source(Path(directory))
            Path(index.source['source_pdf']).unlink()
            self.assertEqual(explicit_side_note_rows(index),[])

    def test_compiled_note_keeps_line_breaks_anchors_and_searchable_short_words(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Margin lines',author=''),load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                pages={names['source-'+g]['page'] for g in ['body','n0','n1','n2']}
                self.assertEqual(len(pages),1)
                page=pdf[pages.pop()]
                self.assertEqual(page.get_text().count('笔记本7.2'),1)
                label=page.search_for('笔记本7.2')[0]
                self.assertGreater(page.search_for('图')[0].y0,label.y0)
                self.assertGreater(page.search_for('编码')[0].y0,page.search_for('图')[0].y0)
                self.assertGreater(label.x0,page.search_for('数学正文')[0].x1)


if __name__=='__main__':unittest.main()
