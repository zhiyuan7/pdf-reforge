from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_script_review import native_script_issues, _script_pairs


class NativeScriptReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'source.pdf'
        with pymupdf.open() as pdf:
            p = pdf.new_page(width=300, height=300)
            p.insert_text((60, 100), 'q', fontname='tibo', fontsize=12)
            p.insert_text((66, 102), '7', fontname='tiro', fontsize=7)
            pdf.save(self.path)

    def index(self, text='隐藏层q7处', role='image_caption', kind='text', box=(.1,.2,.7,.5)):
        return SourceIndex(dict(source_pdf=str(self.path), atoms=[dict(id='a', group='g',
            page=0, kind=kind, role=role, content=text, length=len(text), bbox=box)]))

    def test_native_subscript_in_caption_is_candidate_without_mutation(self):
        index = self.index(); before = deepcopy(index.source)
        row, = native_script_issues(index)
        self.assertEqual((row['atom'], row['token'], row['script_position']), ('a','q7','subscript'))
        self.assertEqual(index.source, before)
        self.assertEqual(row['original_base']['font'], 'Times-Bold')

    def test_geometry_and_whole_token_must_match(self):
        for text in ['隐藏层q78处','隐藏层aq7处','hidden q7 layer']:
            self.assertEqual(native_script_issues(self.index(text)), [])
        self.assertEqual(native_script_issues(self.index(box=(.6,.6,.9,.9))), [])

    def test_code_metadata_math_and_furniture_are_excluded(self):
        for role in ['code','code_body','image_body','header','footer']:
            self.assertEqual(native_script_issues(self.index(role=role)), [])
        self.assertEqual(native_script_issues(self.index(kind='math')), [])

    def test_validated_correction_removes_stale_candidate(self):
        index = self.index()
        edits = [dict(atom='a',start_offset=3,end_offset=5,replacement='q_7')]
        self.assertEqual(native_script_issues(index, edits), [])

    def test_missing_native_pdf_is_not_evidence(self):
        index = self.index(); index.source['source_pdf'] = str(self.path.parent/'missing.pdf')
        self.assertEqual(native_script_issues(index), [])

    def test_superscript_and_greek_base_have_displaced_small_spans(self):
        base = dict(text=' θ ',size=12,origin=(50,100),bbox=(50,90,57,103))
        script = dict(text='2',size=7,origin=(57,96),bbox=(57,90,61,98))
        row, = list(_script_pairs(dict(spans=[base,script])))
        self.assertEqual(row[0], 'θ2'); self.assertLess(row[3], 0)
        for patch in [dict(size=12),dict(origin=(57,100)),dict(bbox=(90,90,94,98))]:
            self.assertEqual(list(_script_pairs(dict(spans=[base,{**script,**patch}]))), [])
        self.assertEqual(list(_script_pairs(dict(dir=(0,1),spans=[base,script]))), [])
