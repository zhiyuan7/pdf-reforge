"""Overlapping prime/subscript baselines can have different PDF line IDs."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.native import primed_script_groups, validate_layout


class PrimedNativeScriptTests(unittest.TestCase):
    def fixture(self, kind='text', role='text'):
        spans = [
            dict(id='base',text=' h',font='CMBX10',size=10,color=7,line=3,
                 origin=[.3,.2],bbox=[.3,.19,.32,.203]),
            dict(id='prime',text='′',font='CMSY7',size=7,color=7,line=3,
                 origin=[.32,.195],bbox=[.32,.187,.324,.198]),
            dict(id='script',text='m',font='CMMI7',size=7,color=7,line=4,
                 origin=[.32,.203],bbox=[.32,.195,.33,.206])]
        layout=dict(blocks=[dict(type=role,bbox=[.3,.185,.33,.207],parts=[
            dict(kind=kind,spans=['base','prime','script'],latex=r"\mathbf{h}'_m")])])
        return layout,spans

    def test_literal_primed_variable_rejected_with_independent_script_line(self):
        for role in ['text','paragraph','image_caption','page_footnote']:
            layout,spans=self.fixture(role=role);before=deepcopy((layout,spans))
            self.assertEqual(primed_script_groups(spans),[('base','prime','script')])
            with self.assertRaisesRegex(ValueError,'must be protected|primed script'):
                validate_layout(layout,spans)
            self.assertEqual((layout,spans),before)
            layout['blocks'][0]['parts'][0]['kind']='math'
            validate_layout(layout,spans)

    def test_separately_protected_scripts_still_lose_their_relationship(self):
        layout,spans=self.fixture('math')
        for parts in [
            [dict(kind='math',spans=['base','prime'],latex="h'"),
             dict(kind='math',spans=['script'],latex='m')],
            [dict(kind='math',spans=['base'],latex='h'),
             dict(kind='math',spans=['prime','script'],latex="'m")]]:
            layout['blocks'][0]['parts']=parts
            with self.assertRaisesRegex(ValueError,'primed script'):
                validate_layout(layout,spans)

    def test_known_math_base_and_numeric_script_qualify(self):
        for base_font in ['CMMI10','ABCDEF+CMMIB10','CMBX10']:
            layout,spans=self.fixture('math')
            spans[0]['font']=base_font
            spans[2].update(text='2',font='CMR7')
            self.assertEqual(len(primed_script_groups(spans)),1)
            validate_layout(layout,spans)
        for role in ['image','header','footer','page_number']:
            validate_layout(*self.fixture(role=role))

    def test_quotes_footnotes_ordinary_prose_and_ambiguous_geometry_abstain(self):
        for n,patch in [(0,dict(font='Times-Bold')),(0,dict(text='word')),
                (1,dict(font='Times-Roman')),(1,dict(text="'")),
                (1,dict(origin=[.32,.2])),(1,dict(size=9)),
                (2,dict(font='Times-Italic')),(2,dict(text='word')),
                (2,dict(color=9)),(2,dict(origin=[.32,.197])),
                (2,dict(bbox=[.4,.195,.41,.206])),(2,dict(origin=None))]:
            with self.subTest(n=n,patch=patch):
                _,spans=self.fixture();spans[n].update(patch)
                self.assertEqual(primed_script_groups(spans),[])


if __name__=='__main__':unittest.main()
