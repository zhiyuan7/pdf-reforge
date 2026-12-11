from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf

from book_pipeline.ingestion.native_paragraphs import join_native_prose_around_margin_notes


class NativeMarginContinuationTests(unittest.TestCase):
    def source(self):
        texts = ['A complete paragraph starts on this line',
                 'and explains the model in several steps',
                 'with the same line spacing and column',
                 'before continuing backward',
                 'through the network to its input.', 'Notebook 2.1']
        lookup = {}
        for n, text in enumerate(texts):
            x, y, size, color = (.15, .2+n*.015, 10, 0) if n < 5 else (.04, .242, 8, 123)
            lookup[str(n)] = dict(id=str(n), line=n, text=text, font='Roman', size=size, color=color,
                origin=[x,y], bbox=[x,y-.01,.78 if n < 4 else .6 if n == 4 else .12,y+.003])
        rows = [dict(type='text', parts=[dict(kind='text',spans=['0','1','2','3'])]),
                dict(type='text', parts=[dict(kind='text',spans=['5'])]),
                dict(type='text', parts=[dict(kind='text',spans=['4'])])]
        return rows, lookup

    def test_native_page_keeps_sentence_together_before_translation(self):
        from book_pipeline.ingestion.native import native_page
        rows, ink = self.source()
        for row in rows:
            boxes = [ink[s]['bbox'] for p in row['parts'] for s in p['spans']]
            row['bbox'] = [min(b[0] for b in boxes),min(b[1] for b in boxes),
                           max(b[2] for b in boxes),max(b[3] for b in boxes)]
        client = Mock(); client.ask.return_value = dict(blocks=rows)
        with tempfile.TemporaryDirectory() as name, pymupdf.open() as pdf:
            page = pdf.new_page(width=500,height=700)
            with patch('book_pipeline.ingestion.native.review_hyphens',return_value=(ink,set(),{})):
                result = native_page(page,list(ink.values()),client,Path(name),72)
        self.assertEqual(len(result['blocks']),2)
        self.assertIn('before continuing backward\nthrough the network',
                      ''.join(n['content'] for n in result['blocks'][0]['content']))
        self.assertEqual(result['blocks'][1]['content'][0]['content'],'Notebook 2.1')
        self.assertIn('native_margin_continuation',result['blocks'][0])

    def test_continuation_is_translated_with_its_paragraph_and_note_stays_separate(self):
        rows, lookup = self.source(); before = deepcopy((rows, lookup))
        result = join_native_prose_around_margin_notes(rows, lookup)
        self.assertEqual((rows, lookup), before)
        self.assertEqual(len(result), 2)
        self.assertEqual([p['spans'] for p in result[0]['parts']], [['0','1','2','3'], ['4']])
        self.assertEqual(result[1], rows[1])
        self.assertEqual(result[0]['native_margin_continuation']['first_span'], '4')
        self.assertEqual(sorted(s for r in result for p in r['parts'] for s in p['spans']),
                         sorted(lookup))

    def test_real_paragraphs_structural_boundaries_and_uncertain_notes_abstain(self):
        for defect in ['sentence', 'capital', 'indent', 'line_gap', 'body_size', 'body_color',
                       'note_size', 'note_color', 'note_column', 'note_vertical', 'no_color',
                       'no_origin', 'math', 'title', 'paragraph_start', 'bold_start', 'list',
                       'short_last_line', 'unequal_body_column']:
            with self.subTest(defect=defect):
                rows, ink = self.source()
                if defect == 'sentence': ink['3']['text'] += '.'
                if defect == 'capital': ink['4']['text'] = 'Other methods work differently.'
                if defect == 'indent': ink['4']['bbox'][0] += .03
                if defect == 'line_gap': ink['4']['origin'][1] += .01
                if defect == 'body_size': ink['4']['size'] = 8
                if defect == 'body_color': ink['4']['color'] = 123
                if defect == 'note_size': ink['5']['size'] = 10
                if defect == 'note_color': ink['5']['color'] = 0
                if defect == 'note_column': ink['5']['bbox'][2] = .4
                if defect == 'note_vertical': ink['5']['origin'][1] = .1
                if defect == 'no_color': ink['5'].pop('color')
                if defect == 'no_origin': ink['4'].pop('origin')
                if defect == 'math': rows[2]['parts'][0]['kind'] = 'math'
                if defect == 'title': rows[1]['type'] = 'paragraph_title'
                if defect == 'paragraph_start': rows[2]['native_paragraph_start'] = {'method':'reviewed'}
                if defect == 'bold_start': ink['4']['font'] = 'CMBX10'
                if defect == 'list': ink['0']['text'] = '1. First item'
                if defect == 'short_last_line': ink['3']['bbox'][2] = .5
                if defect == 'unequal_body_column': ink['2']['bbox'][0] = .2
                self.assertEqual(join_native_prose_around_margin_notes(rows, ink), rows)


if __name__ == '__main__':
    unittest.main()
