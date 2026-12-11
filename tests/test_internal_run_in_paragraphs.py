from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf

from book_pipeline.ingestion.native_headings import split_run_in_headings
from book_pipeline.ingestion.native_paragraphs import split_internal_run_in_paragraphs


class InternalRunInParagraphTests(unittest.TestCase):
    def source(self):
        words = ['An ordinary paragraph fills the first line',
                 'and the next full line describes its result', 'until this sentence ends.',
                 'Other approaches:', ' Ordinary prose follows the inline label',
                 'and continues in the same column on the next line',
                 'with another full line of ordinary prose', 'before its conclusion.']
        ys = [.2, .215, .23, .263, .264, .279, .294, .309]
        ink = {}
        for n, (text, y) in enumerate(zip(words, ys)):
            x0 = .38 if n == 4 else .15
            x1 = .37 if n == 3 else .45 if n in {2, 7} else .78
            ink[str(n)] = dict(id=str(n), line=3 if n == 4 else n, text=text,
                font='Sans-Bold' if n == 3 else 'Roman', size=11.1 if n == 3 else 10,
                origin=[x0, y], bbox=[x0, y-.01, x1, y+.003])
        rows = [dict(type='text', bbox=[.15,.19,.78,.312],
                     parts=[dict(kind='text',spans=list(ink)[:5]),
                            dict(kind='text',spans=list(ink)[5:])])]
        return rows, ink

    def test_gap_and_mixed_size_label_preserve_all_span_ownership(self):
        rows, ink = self.source(); before = deepcopy((rows, ink))
        paragraphs = split_internal_run_in_paragraphs(rows, ink)
        self.assertEqual(len(paragraphs), 2)
        self.assertEqual(paragraphs[1]['native_paragraph_start']['first_span'], '3')
        result = split_run_in_headings(paragraphs, ink)
        self.assertEqual([r['type'] for r in result], ['text','paragraph_title','text'])
        self.assertEqual([s for r in result for p in r['parts'] for s in p['spans']], list(ink))
        self.assertEqual(result[1]['parts'], [dict(kind='text',spans=['3'])])
        self.assertEqual((rows, ink), before)

    def test_inline_emphasis_lists_ambiguous_gaps_columns_and_math_abstain(self):
        for defect in ['no_gap','too_large_gap','no_colon','not_bold','all_bold','full_end',
                       'unfinished','column','numbered','caption','math','missing_origin','wrong_size',
                       'short_body','prefix_math','label_only']:
            with self.subTest(defect=defect):
                rows, ink = self.source()
                if defect in {'no_gap','too_large_gap'}:
                    shift = -.018 if defect=='no_gap' else .05
                    for n in range(3,8):
                        ink[str(n)]['origin'][1] += shift
                        for k in (1,3): ink[str(n)]['bbox'][k] += shift
                if defect=='no_colon': ink['3']['text']='Other approaches'
                if defect=='not_bold': ink['3']['font']='Roman'
                if defect=='all_bold': ink['4']['font']='Sans-Bold'
                if defect=='full_end': ink['2']['bbox'][2]=.78
                if defect=='unfinished': ink['2']['text']='until its result continues'
                if defect=='column': ink['3']['bbox'][0]=.2
                if defect=='numbered': ink['3']['text']='3. Other approaches:'
                if defect=='caption': rows[0]['type']='image_caption'
                if defect in {'math','prefix_math'}: rows[0]['parts'][0 if defect=='prefix_math' else 1]['kind']='math'
                if defect=='missing_origin': ink['3'].pop('origin')
                if defect=='wrong_size': ink['4']['size']=7
                if defect=='short_body': rows[0]['parts'][1]['spans']=['5']
                if defect=='label_only': rows[0]['parts'][0]['spans'].remove('4')
                self.assertEqual(split_internal_run_in_paragraphs(rows, ink), rows)

    def test_native_ingestion_retains_new_paragraph_and_bounded_run_in_role(self):
        from book_pipeline.ingestion.native import native_page
        rows, ink = self.source()
        client=Mock();client.ask.return_value=dict(blocks=rows)
        with tempfile.TemporaryDirectory() as name, pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            with patch('book_pipeline.ingestion.native.review_hyphens',return_value=(ink,set(),{})):
                result=native_page(page,list(ink.values()),client,Path(name),72)
        self.assertEqual([b['type'] for b in result['blocks']], ['text','paragraph_title','text'])
        self.assertEqual(result['blocks'][1]['content'][0]['content'],'Other approaches:')
        self.assertNotIn('Other approaches',str(result['blocks'][0]['content']))
