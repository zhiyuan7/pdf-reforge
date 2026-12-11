from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf

from book_pipeline.ingestion.native_paragraphs import split_native_prose_paragraphs


class NativeParagraphTests(unittest.TestCase):
    def source(self):
        words = ['The previous paragraph continues on a full line',
                 'and another full line describes its behavior',
                 'before its conclusion.',
                 'Other methods instead use several different paths',
                 'with the same column and ordinary line spacing',
                 'and retain their own separate paragraph.']
        ys = [.2, .215, .23, .251, .266, .281]
        lookup = {str(n): dict(id=str(n), line=n, text=text, size=10, font='Roman',
                    origin=[.15, y], bbox=[.15, y-.01, .44 if n in {2, 5} else .78, y+.003])
                  for n, (y, text) in enumerate(zip(ys, words))}
        rows = [dict(type='text', bbox=[.15, .19, .78, .284],
                     parts=[dict(kind='text', spans=list(lookup)[:4]),
                            dict(kind='text', spans=list(lookup)[4:])])]
        return rows, lookup

    def test_gap_and_short_sentence_end_preserve_exact_parts_in_two_paragraphs(self):
        rows, lookup = self.source()
        before = deepcopy((rows, lookup))
        result = split_native_prose_paragraphs(rows, lookup)
        self.assertEqual((rows, lookup), before)
        self.assertEqual(len(result), 2)
        self.assertEqual([r['parts'] for r in result], [
            [dict(kind='text', spans=['0', '1', '2'])],
            [dict(kind='text', spans=['3']), dict(kind='text', spans=['4', '5'])]])
        self.assertAlmostEqual(result[0]['bbox'][3], .233)
        self.assertAlmostEqual(result[1]['bbox'][1], .241)

    def test_ambiguous_geometry_math_and_lists_do_not_create_paragraphs(self):
        for defect in ['leading', 'short_gap', 'large_gap', 'column', 'size', 'no_origin',
                       'math', 'list', 'unfinished', 'lowercase', 'full_end', 'caption', 'few_lines']:
            with self.subTest(defect=defect):
                rows, lookup = self.source()
                if defect in {'leading', 'short_gap', 'large_gap'}:
                    shift = {'leading': -.006, 'short_gap': -.003, 'large_gap': .02}[defect]
                    for n in range(3, 6):
                        span = lookup[str(n)]
                        span['origin'][1] += shift
                        for k in [1, 3]: span['bbox'][k] += shift
                if defect == 'column': lookup['3']['bbox'][0] += .05
                if defect == 'size': lookup['3']['size'] = 8
                if defect == 'no_origin': lookup['3'].pop('origin')
                if defect == 'math': rows[0]['parts'][1].update(kind='math', latex='x')
                if defect == 'list': lookup['3']['text'] = '1. Another list item'
                if defect == 'unfinished': lookup['2']['text'] = 'continues without a sentence end'
                if defect == 'lowercase': lookup['3']['text'] = 'other methods continue'
                if defect == 'full_end': lookup['2']['bbox'][2] = .78
                if defect == 'caption': rows[0]['type'] = 'image_caption'
                if defect == 'few_lines': rows[0]['parts'][1]['spans'] = ['4']
                self.assertEqual(split_native_prose_paragraphs(rows, lookup), rows)

    def test_multiple_paragraph_boundaries_consume_each_span_once(self):
        rows, lookup = self.source()
        for n in range(6, 9):
            y = .302+(n-6)*.015
            lookup[str(n)] = dict(id=str(n), text='A new paragraph.' if n == 6 else 'Its next line.',
                size=10, origin=[.15, y], bbox=[.15, y-.01, .78 if n < 8 else .4, y+.003])
        rows[0]['parts'][1]['spans'].extend(['6', '7', '8'])
        result = split_native_prose_paragraphs(rows, lookup)
        self.assertEqual(len(result), 3)
        self.assertEqual([s for r in result for p in r['parts'] for s in p['spans']], list(lookup))

    def test_plain_prefix_boundary_preserves_later_math_and_its_scripts_atomically(self):
        rows, lookup = self.source()
        lookup['6'] = dict(id='6', text='x', size=10, origin=[.45, .281],
                           bbox=[.45, .271, .47, .284])
        lookup['7'] = dict(id='7', text='2', size=7, origin=[.47, .276],
                           bbox=[.47, .268, .48, .279])
        lookup['8'] = dict(id='8', text=' remains unchanged.', size=10,
                           origin=[.48, .281], bbox=[.48, .271, .72, .284])
        formula = dict(kind='math', spans=['6', '7'], latex='x^2')
        rows[0]['parts'].extend([formula, dict(kind='text', spans=['8'])])
        before = deepcopy((rows, lookup))
        result = split_native_prose_paragraphs(rows, lookup)
        self.assertEqual((rows, lookup), before)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[-1]['parts'][-2:], [formula, dict(kind='text', spans=['8'])])
        self.assertEqual([s for r in result for p in r['parts'] for s in p['spans']], list(lookup))
        for defect in ['missing_math_box', 'empty_math', 'display']:
            bad = deepcopy(rows)
            ink = deepcopy(lookup)
            if defect == 'missing_math_box': ink['7'].pop('bbox')
            if defect == 'empty_math': bad[0]['parts'][-2]['spans'] = []
            if defect == 'display': bad[0]['parts'][-2]['kind'] = 'display_math'
            self.assertEqual(split_native_prose_paragraphs(bad, ink), bad)

    def test_native_ingestion_does_not_merge_proven_paragraphs_back_together(self):
        from book_pipeline.ingestion.native import native_page
        rows, lookup = self.source()
        # Tall glyph boxes leave a gap smaller than the ordinary line-fragment
        # merger's threshold, despite a proven increase in baseline spacing.
        for span in lookup.values():
            y = span['origin'][1]
            span['bbox'][1:4:2] = [y-.012, y+.004]
        client = Mock()
        client.ask.return_value = dict(blocks=rows)
        with tempfile.TemporaryDirectory() as name, pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            with patch('book_pipeline.ingestion.native.review_hyphens', return_value=(lookup, set(), {})):
                result = native_page(page, list(lookup.values()), client, Path(name), 72)
        self.assertEqual(len(result['blocks']), 2)
        self.assertEqual([b['index'] for b in result['blocks']], [0, 1])
        self.assertEqual(result['blocks'][1]['native_paragraph_start']['first_span'], '3')
        self.assertNotIn('Other methods', str(result['blocks'][0]['content']))
