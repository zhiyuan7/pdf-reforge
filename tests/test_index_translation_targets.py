import json
import tempfile
import unittest

from book_pipeline.ai.client import DeepSeekClient, DecisionUncertain
from book_pipeline.config import load_config
from book_pipeline.ingestion.native_index import preserve_index_alias, validate_index_target
from book_pipeline.ingestion.translation import Translator


class IndexTranslationTargetTests(unittest.TestCase):
    def test_restored_template_cannot_bypass_known_index_name(self):
        translator = Translator(None, {'state value': '状态价值'})
        item = dict(text='state value, 378', role='index_entry', annotate=False)
        with self.assertRaisesRegex(ValueError, 'established glossary name'):
            translator.render(item, '状态值，⟪KEEP_0⟫')
        self.assertEqual(translator.render(item, '⟪TERM:state value⟫，⟪KEEP_0⟫'), '状态价值，378')

    def test_known_index_concept_cannot_bypass_glossary_with_literal_synonym(self):
        from tests.test_contextual_example_translation import ReplyClient
        client = ReplyClient(dict(items=[dict(id='a', text='状态值，⟪KEEP_0⟫')], terms={}))
        translator = Translator(client, {'state value': '状态价值'})
        with self.assertRaisesRegex(ValueError, 'established glossary name'):
            translator.translate([dict(id='a', text='state value, 378', role='index_entry', annotate=False)])
        self.assertEqual(translator.templates, {})

    def test_known_index_concept_accepts_literal_or_marker_and_keeps_locators(self):
        from tests.test_contextual_example_translation import ReplyClient
        for text in ['状态价值，⟪KEEP_0⟫–⟪KEEP_1⟫', '⟪TERM:state value⟫，⟪KEEP_0⟫–⟪KEEP_1⟫']:
            with self.subTest(text=text):
                client = ReplyClient(dict(items=[dict(id='a', text=text)], terms={}))
                result = Translator(client, {'state value': '状态价值'}).translate([
                    dict(id='a', text='state value, 378–379', role='index_entry', annotate=False)])
                self.assertEqual(result['a'], '状态价值，378–379')

    def translate(self, original, response, target, glossary=None):
        def transport(task, messages, settings):
            payload = json.loads(messages[1]['content'][0]['text'])
            self.assertEqual(payload['items'][0]['index_target'], target)
            return dict(content=json.dumps(dict(items=[dict(id='row', text=response)], terms={})),
                        finish_reason='stop', usage=dict(prompt_tokens=20, completion_tokens=20))

        with tempfile.TemporaryDirectory() as directory:
            client = DeepSeekClient({**load_config(), 'budget': None, 'attempts': 1},
                                    directory, transport=transport)
            return Translator(client, glossary).translate([dict(id='row', text=original,
                role='index_entry', index_target=target, annotate=False)])['row']

    def test_exact_target_is_sent_and_alias_placeholder_restored(self):
        self.assertEqual(self.translate('ReLU, see rectified linear unit',
            '⟪KEEP_0⟫，见修正线性单元',
            dict(original='rectified linear unit', translated='修正线性单元')),
            'ReLU，见修正线性单元')

    def test_wrong_target_or_relation_rejected(self):
        for response in ['⟪KEEP_0⟫，见神经元', '⟪KEEP_0⟫，另见单元', '⟪KEEP_0⟫，单元']:
            with self.subTest(response=response), self.assertRaises(DecisionUncertain):
                self.translate('U, see unit', response,
                               dict(original='unit', translated='单元'))

    def test_target_terminology_marker_is_validated_after_expansion(self):
        self.assertEqual(self.translate('cell, see unit', '细胞，见⟪TERM:unit⟫',
            dict(original='unit', translated='单元'), {'unit': '单元'}), '细胞，见单元')

    def test_see_also_alias_is_preserved_without_changing_relation(self):
        self.assertEqual(preserve_index_alias('U, see also unit', '单元，另见单位'),
                         'U，另见单位')
        with self.assertRaises(ValueError):
            preserve_index_alias('U, see also unit', '单元，见单位')
        self.assertEqual(self.translate('U, see also unit', '⟪KEEP_0⟫，另见单位',
            dict(original='unit', translated='单位')), 'U，另见单位')

    def test_invalid_bindings_fail_before_any_request(self):
        for original, target in [('cell, 2', dict(original='cell', translated='单元')),
                ('cell, see unit', dict(original='Unit', translated='单元')),
                ('cell, see unit', dict(original='unit', translated='')),
                ('cell, see unit', dict(original='unit', translated='⟪TERM:unit⟫')),
                ('cell, see unit', dict(original='unit', translated='单\n元')),
                ('cell, see unit', dict(original='unit', translated=None))]:
            with self.subTest(original=original, target=target), self.assertRaises(ValueError):
                validate_index_target(original, None, target)

    def test_restored_template_cannot_bypass_exact_target_check(self):
        translator = Translator(None)
        item = dict(text='U, see unit', role='index_entry',
                    index_target=dict(original='unit', translated='单元'))
        with self.assertRaises(ValueError):
            translator.render(item, '⟪KEEP_0⟫，见单位')


if __name__ == '__main__':
    unittest.main()
