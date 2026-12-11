from copy import deepcopy
import unittest

from book_pipeline.ingestion.native import validate_layout


class NativeProseSpanOrderTests(unittest.TestCase):
    def layout(self, order, *, math=False, kind='text'):
        words = [('The ', .1, .2), ('reverse algorithm', .16, .2),
                 (' computes the gradient.', .4, .2), ('The next sentence.', .1, .22)]
        spans = [dict(id=str(n), text=text, font='Helvetica-Oblique' if n == 1 else 'Helvetica',
                      size=10, origin=[x,y], bbox=[x,y-.01,x+.05,y+.004])
                 for n,(text,x,y) in enumerate(words)]
        parts = [dict(kind='text',spans=[str(n)]) for n in order]
        if math:
            # A fraction may consume its denominator before its numerator;
            # it does not change the relative order of surrounding prose.
            spans.extend([dict(id='d',text='2',bbox=[.3,.205,.32,.215]),
                          dict(id='n',text='1',bbox=[.3,.185,.32,.195])])
            parts.insert(2,dict(kind='math',spans=['d','n'],latex=r'\frac{1}{2}'))
        value=dict(blocks=[dict(type=kind,bbox=[.1,.18,.9,.24],parts=parts)])
        return value, spans

    def test_styled_words_must_stay_between_their_original_neighbors(self):
        for order in ([0,2,3,1],[0,2,1,3],[1,0,2,3]):
            with self.subTest(order=order):
                value,spans=self.layout(order);before=deepcopy(value)
                with self.assertRaisesRegex(ValueError,'source reading order'):
                    validate_layout(value,spans)
                self.assertEqual(value,before)

    def test_both_text_parts_and_span_lists_are_checked(self):
        value,spans=self.layout([0,2,3,1])
        value['blocks'][0]['parts']=[dict(kind='text',spans=['0','2','3','1'])]
        with self.assertRaisesRegex(ValueError,'source reading order'):
            validate_layout(value,spans)

    def test_ordered_styled_prose_and_opaque_math_keep_their_source_bytes(self):
        for kind in ('text','paragraph'):
            value,spans=self.layout([0,1,2,3],math=True,kind=kind);before=deepcopy(value)
            validate_layout(value,spans)
            self.assertEqual(value,before)

    def test_image_label_order_does_not_establish_prose_order(self):
        value,spans=self.layout([0,2,3,1],kind='image')
        validate_layout(value,spans)
