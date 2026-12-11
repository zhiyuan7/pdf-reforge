from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.translation_prose_review import translation_prose_issues


class NativeGlossaryReviewTests(unittest.TestCase):
    def index(self, root, original='The Spectral layers process tokens.', text='Spectral分类器层处理词元。'):
        path=root/'original.pdf'
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=800)
            page.insert_text((40,100),original,fontsize=10)
            pdf.save(path)
        return SourceIndex(dict(source_pdf=str(path), translation=dict(glossary={
            'spectral':'Spectral分类器'}), atoms=[dict(id='a',group='body',page=0,
            kind='text',role='text',block_type='text',extraction_method='native',
            bbox=[.07,.10,.9,.14],content=text,length=len(text))]))

    def test_native_compound_and_expanded_glossary_only_request_review(self):
        with TemporaryDirectory() as name:
            index=self.index(Path(name));before=deepcopy(index.source)
            row,=translation_prose_issues(index)
            self.assertEqual(row['quote'],'Spectral分类器层')
            self.assertEqual(row['original_phrases'],['Spectral layers'])
            self.assertNotIn('replacement',row)
            self.assertEqual(index.source,before)

    def test_native_model_compounds_and_count_mismatches_abstain(self):
        for original in ['The Spectral classifier layers process tokens.',
                         'The Spectral layers and Spectral layers process tokens.',
                         'Other layers process tokens.',
                         'The Spectral layers and Spectral classifier layers process tokens.']:
            with self.subTest(original=original),TemporaryDirectory() as name:
                self.assertEqual(translation_prose_issues(self.index(Path(name),original)),[])

    def test_corrections_math_roles_missing_source_and_clipping_abstain(self):
        for defect in ['correction','math','code','ocr','missing','clipped','glossary']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.index(Path(name));edits=[]
                if defect=='correction':edits=[dict(atom='a',start_offset=0,
                    end_offset=len(index.atoms[0]['content']),replacement='Spectral层处理词元。')]
                if defect=='math':index.atoms[0]['kind']='math'
                if defect=='code':index.atoms[0]['role']='code_body'
                if defect=='ocr':index.atoms[0]['extraction_method']='ocr'
                if defect=='missing':index.source['source_pdf']='absent.pdf'
                if defect=='clipped':index.atoms[0]['bbox']=[.07,.10,.15,.14]
                if defect=='glossary':index.source['translation']['glossary']={}
                self.assertEqual(translation_prose_issues(index,edits),[])

    def test_adjacent_leaves_can_match_but_disjoint_boxes_cannot(self):
        with TemporaryDirectory() as name:
            index=self.index(Path(name));a=index.atoms[0]
            index=SourceIndex(dict(index.source,atoms=[dict(a,content='Spectral分类器',length=11),
                dict(a,id='b',content='层处理词元。',length=6)]))
            self.assertEqual(len(translation_prose_issues(index)),1)
            index.atoms[1]['bbox']=[.1,.2,.9,.3]
            self.assertEqual(translation_prose_issues(index),[])


if __name__=='__main__':unittest.main()
