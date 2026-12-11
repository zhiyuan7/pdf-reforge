"""A vector repeated outside a formula must keep its mathematical role."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.native import validate_layout, repeated_bold_math_spans


class RepeatedBoldMathTests(unittest.TestCase):
    def example(self, role='text'):
        spans = [dict(id='words', text='The variable ', font='LMRoman10-Regular',
                      size=10, bbox=[.1,.2,.3,.22]),
                 dict(id='literal', text=' x', font='CMBX10', size=10,
                      bbox=[.3,.2,.32,.22]),
                 dict(id='formula', text='x', font='ABCDEF+CMBX10', size=10,
                      bbox=[.4,.2,.42,.22])]
        value = dict(blocks=[dict(type=role, bbox=[.1,.2,.42,.22], parts=[
            dict(kind='text', spans=['words','literal']),
            dict(kind='math', spans=['formula'], latex=r'Pr(\mathbf { x })')])])
        return value, spans

    def test_same_paragraph_vector_cannot_be_flattened(self):
        for role in ['text', 'paragraph', 'image_caption', 'table_caption', 'page_footnote']:
            value, spans = self.example(role)
            before = deepcopy((value, spans))
            with self.subTest(role=role), self.assertRaisesRegex(
                    ValueError, 'Repeated native bold math letter.*literal'):
                validate_layout(value, spans)
            self.assertEqual((value, spans), before)
            value['blocks'][0]['parts'][0]['spans'] = ['words']
            value['blocks'][0]['parts'].insert(1, dict(kind='math', spans=['literal'],
                                                       latex=r'\mathbf{x}'))
            validate_layout(value, spans)

    def test_font_size_symbol_and_explicit_upright_evidence_required(self):
        for change in [dict(text='word'), dict(text='y'), dict(text='xy'),
                       dict(font='LMRoman10-Bold'), dict(font='CMMIB10'),
                       dict(font='Unknown'), dict(size=8), dict(size=0), dict(bbox=None)]:
            value, spans = self.example()
            spans[1].update(change)
            self.assertEqual(repeated_bold_math_spans(value['blocks'][0],
                              {s['id']:s for s in spans}), [])
        for tex in [r'Pr(x)', r'Pr(\boldsymbol{x})', r'\mathbf{y}', r'\mathbf{xy}']:
            value, spans = self.example()
            value['blocks'][0]['parts'][1]['latex'] = tex
            validate_layout(value, spans)

    def test_distinct_paragraphs_and_nonbody_roles_do_not_borrow_evidence(self):
        for role in ['header','footer','page_number','paragraph_title','doc_title','image']:
            value, spans = self.example(role)
            validate_layout(value, spans)
        value, spans = self.example()
        block = value['blocks'][0]
        value['blocks'].append(dict(type='text', bbox=block['bbox'],
                                   parts=[block['parts'].pop()]))
        validate_layout(value, spans)


if __name__ == '__main__':
    unittest.main()
