"""A prose function letter and its opaque arguments must survive together."""
from copy import deepcopy
import json
import tempfile
import unittest

from book_pipeline.ai.client import DeepSeekClient, DecisionUncertain
from book_pipeline.config import load_config
from book_pipeline.ingestion.translation import (
    Translator, pack_inline_math, protect, unpack_inline_math,
)


class InlineFunctionTranslationTests(unittest.TestCase):
    def test_packed_function_pair_survives_translation_and_atom_restoration(self):
        for name in ('f', 'q', 'F'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                math = dict(type='equation_inline', content=r'[u+v]=q[u]+q[v]', bbox=[0, 0, 1, 1])
                block = dict(type='text', content=[dict(type='text', content='Consider '+name), deepcopy(math)])
                pack_inline_math(block)
                packed = block['content'][0]
                def transport(task, messages, settings):
                    # A plausible translation keeps every required placeholder
                    # but omits unprotected Latin prose. The old path accepted
                    # this reply and silently lost the function letter.
                    return dict(content=json.dumps(dict(items=[dict(id='a', text='考虑⟪KEEP_0⟫。')], terms={})),
                                finish_reason='stop', usage=dict(prompt_tokens=20, completion_tokens=20))
                client = DeepSeekClient({**load_config(), 'budget': None, 'attempts': 1}, directory,
                                        transport=transport, sleep=lambda _: None)
                packed['content'] = Translator(client).translate([dict(id='a', text=packed['content'])])['a']
                unpack_inline_math(block)
                self.assertEqual(block['content'][0]['content'], '考虑'+name)
                self.assertEqual(block['content'][1], math)
                self.assertEqual(block['content'][2]['content'], '。')

    def test_dropping_pair_or_copying_only_arguments_is_rejected(self):
        for text in ('考虑。', '考虑⟪MATH_0⟫。'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                def transport(*args):
                    return dict(content=json.dumps(dict(items=[dict(id='a', text=text)], terms={})),
                                finish_reason='stop', usage=dict(prompt_tokens=20, completion_tokens=20))
                client = DeepSeekClient({**load_config(), 'budget': None, 'attempts': 1}, directory,
                                        transport=transport, sleep=lambda _: None)
                with self.assertRaises(DecisionUncertain):
                    Translator(client).translate([dict(id='a', text='Consider q⟪MATH_0⟫')])

    def test_words_spaced_articles_and_other_notation_keep_their_boundaries(self):
        for source in ('Use a ⟪MATH_0⟫', 'of⟪MATH_0⟫', 'model⟪MATH_0⟫', 'q ⟪MATH_0⟫'):
            with self.subTest(source=source):
                text, values = protect(source)
                self.assertEqual(values, ['⟪MATH_0⟫'])
                self.assertEqual(text, source.replace('⟪MATH_0⟫', '⟪KEEP_0⟫'))
        self.assertEqual(protect('a q⟪MATH_0⟫ and Q⟪MATH_1⟫'),
                         ('a ⟪KEEP_0⟫ and ⟪KEEP_1⟫', ['q⟪MATH_0⟫', 'Q⟪MATH_1⟫']))
