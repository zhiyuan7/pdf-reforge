"""Magnitude and coefficient must retain one exact numerical meaning."""
import unittest

from book_pipeline.ingestion.quantities import chinese_quantity
from book_pipeline.ingestion.translation import Translator, protect, language
from tests.test_auto_ingestion import Client


class TranslationQuantityTests(unittest.TestCase):
    def test_exact_decimal_scale_conversion(self):
        for original, expected in [
                ('2.7 billion', '27亿'), ('425 billion', '4250亿'),
                ('615 billion', '6150亿'), ('307 million', '3.07亿'),
                ('2.4 million', '240万'), ('1.25 thousand', '1250'),
                ('1,234.50 million', '12.345亿'), ('0.001 million', '1000'),
                ('13 trillion', '13万亿'), ('3.3-billion', '33亿'),
                ('10-800 million', '0.1–8亿'), ('2–3 billion', '20–30亿'),
                ('-2.7 billion', '-27亿'), ('0 million', '0'),
                ('12345678901234567890.123456789 billion',
                 '12345678901234567.890123456789万亿')]:
            with self.subTest(original=original):
                self.assertEqual(chinese_quantity(original), expected)

    def test_quantities_and_neighboring_math_restore_in_translated_order(self):
        source = 'A $W$ model has 2.7 billion weights and sees 307 million images.'
        protected, values = protect(source)
        self.assertEqual(values, ['$W$', '2.7 billion', '307 million'])
        self.assertNotIn('billion', protected)
        client = Client(dict(items=[dict(id='p', text=
            '在⟪KEEP_2⟫张图像上训练的⟪KEEP_0⟫模型有⟪KEEP_1⟫个权重。')], terms={}))
        translated = Translator(client).translate([dict(id='p', text=source)])
        self.assertEqual(translated['p'], '在3.07亿张图像上训练的$W$模型有27亿个权重。')
        payload = client.calls[0][1]['items'][0]['protected_values']
        self.assertEqual(payload['⟪KEEP_1⟫'], '2.7 billion')

    def test_appended_scale_and_replaced_coefficient_are_rejected(self):
        for text in ['含有⟪KEEP_0⟫亿个参数。', '含有⟪KEEP_0⟫万个参数。',
                     '含有⟪KEEP_0⟫百万个参数。', '含有27亿个参数。',
                     '含有⟪KEEP_0⟫27亿个参数。']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                Translator(Client(dict(items=[dict(id='p',text=text)],terms={}))).translate(
                    [dict(id='p',text='The model has 2.7 billion parameters.')])

    def test_math_urls_html_and_identifiers_keep_their_original_bytes(self):
        source = ('$2.7 billion$ https://example.org/3-billion '
                  '<span data-size="7 million">8 million</span> id7 billion')
        protected, values = protect(source)
        self.assertEqual(values, ['$2.7 billion$', 'https://example.org/3-billion',
            '<span data-size="7 million">', '8 million', '</span>', 'id7'])
        self.assertIn(' billion', protected)
        self.assertIsNone(chinese_quantity('$2.7 billion$'))

    def test_wrapped_quantity_and_case_and_plain_numbers(self):
        protected, values = protect('Costs 4\nBILLION and 14.2 or 3D; billions of cases.')
        self.assertEqual(values, ['4\nBILLION', '14.2', '3D'])
        self.assertIn('billions of cases', protected)
        self.assertEqual(chinese_quantity(values[0]), '40亿')

    def test_model_token_and_quantity_can_follow_chinese_sentence_order(self):
        source = 'A <cls> token classifies 307 million images.'
        client = Client(dict(items=[dict(id='p',text=
            '对⟪KEEP_1⟫张图像进行分类的是⟪KEEP_0⟫词元。')],terms={}))
        self.assertEqual(Translator(client).translate([dict(id='p',text=source)])['p'],
                         '对3.07亿张图像进行分类的是<cls>词元。')

    def test_quantities_must_not_move_across_html_table_cells(self):
        source = '<table><tr><td>2.7 billion</td><td>307 million</td></tr></table>'
        protected, values = protect(source)
        a, b = values.index('2.7 billion'), values.index('307 million')
        answer = protected.replace(f'⟪KEEP_{a}⟫','SWAP').replace(
            f'⟪KEEP_{b}⟫',f'⟪KEEP_{a}⟫').replace('SWAP',f'⟪KEEP_{b}⟫')
        with self.assertRaisesRegex(ValueError,'HTML table tags reordered'):
            Translator(Client(dict(items=[dict(id='p',text=answer)],terms={}))).translate(
                [dict(id='p',text=source)])

    def test_standalone_quantity_cell_remains_eligible_for_translation(self):
        self.assertEqual(language('4 million'), 'en')
        self.assertEqual(language('400万'), 'zh')
        self.assertEqual(language('$4 million$'), 'neutral')
        client = Client(dict(items=[dict(id='cell',text='⟪KEEP_0⟫')],terms={}))
        self.assertEqual(Translator(client).translate(
            [dict(id='cell',text='4 million')])['cell'], '400万')


if __name__ == '__main__':
    unittest.main()
