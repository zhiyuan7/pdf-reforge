"""Translated color boundaries require explicit evidence, never offset guesses."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.config import fingerprint
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_ink_review import native_mixed_ink_issues
from book_pipeline.publishing.reviewed_styles import validate_reviewed_styles


class MixedInkReviewTests(unittest.TestCase):
    def source(self, root, *, colors=((.6,.4,.3),(.1,.5,.7))):
        path=root/'original.pdf'
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            page.insert_text((40,100),'An unfinished prompt',fontsize=10,color=colors[0])
            page.insert_text((150,100),' continues here.',fontsize=10,color=colors[1])
            box=page.get_text('dict')['blocks'][0]['bbox']
            pdf.save(path)
        text='一个未完的提示接着在这里续写。'
        return SourceIndex(dict(source_pdf=str(path),source_page_count=1,atoms=[dict(
            id='a',group='g',page=0,kind='text',role='text',block_type='text',
            extraction_method='native',content=text,length=len(text),
            bbox=[v/(500 if n%2==0 else 700) for n,v in enumerate(box)])]))

    def test_complete_live_two_color_block_produces_review_without_mapping_or_edit(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            row,=native_mixed_ink_issues(index,pages=[1])
            self.assertEqual(row['group'],'g')
            self.assertEqual(len(row['missing_colors']),2)
            self.assertEqual(len(row['native_segments']),2)
            self.assertIn('prompt',row['native_segments'][0]['text'])
            self.assertNotIn('replacement',row)
            self.assertEqual(index.source,before)
            self.assertEqual(native_mixed_ink_issues(index),[])

    def test_only_exact_validated_color_ranges_resolve_both_palette_members(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));row,=native_mixed_ink_issues(index,pages=[1])
            palette=[s['color'] for s in row['native_segments']]
            runs=[dict(atom='a',quote=quote,occurrence=0,bold=False,italic=False,color=color)
                  for quote,color in zip(['一个未完的提示','接着在这里续写。'],palette)]
            review=dict(source_sha256=fingerprint(index.source),evidence='Reviewed original prompt boundary.',runs=runs)
            styles=validate_reviewed_styles(index,review)
            self.assertEqual(native_mixed_ink_issues(index,styles=styles,pages=[1]),[])
            partial=validate_reviewed_styles(index,dict(review,runs=runs[:1]))
            self.assertEqual(native_mixed_ink_issues(index,styles=partial,pages=[1])[0]['missing_colors'],palette[1:])
            unverified={'a':[dict(v,evidence=None) for v in styles['a']]}
            self.assertEqual(len(native_mixed_ink_issues(index,styles=unverified,pages=[1])),1)

    def test_uniform_unreviewed_ocr_code_missing_geometry_and_edited_blocks_abstain(self):
        for defect in ['uniform','ocr','code','geometry','clipped','correction','missing_pdf','page']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                kwargs={'colors':((.1,.5,.7),(.1,.5,.7))} if defect=='uniform' else {}
                index=self.source(Path(name),**kwargs);source=deepcopy(index.source);a=source['atoms'][0];corrections=[];pages=[1]
                if defect=='ocr':a['extraction_method']='ocr'
                if defect=='code':a['role']='code'
                if defect=='geometry':a['bbox']=None
                if defect=='clipped':a['bbox'][3]-=.005
                if defect=='correction':corrections=[dict(atom='a',start_offset=0,end_offset=1,replacement='另')]
                if defect=='missing_pdf':source['source_pdf']+='missing'
                if defect=='page':pages=[2]
                self.assertEqual(native_mixed_ink_issues(SourceIndex(source),corrections,pages=pages),[])

if __name__=='__main__':unittest.main()
