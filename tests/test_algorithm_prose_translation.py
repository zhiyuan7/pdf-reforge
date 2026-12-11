from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.config import load_config, read, save
from book_pipeline.ingestion.algorithm_prose import algorithm_prose_items, restore_algorithm_prose
from book_pipeline.ingestion.translation import Translator, translate_source
from tests.test_auto_ingestion import Client, middle_source


class AlgorithmProseTranslationTests(unittest.TestCase):
    def block(self):
        return dict(type='code', sub_type='algorithm', content=[dict(type='algorithm_body', content=[
            dict(type='text', content='Algorithm 2.1: Sampling\nrepeat\n    for '),
            dict(type='equation_inline', content=r'i\in\mathcal{B}'),
            dict(type='text', content=' do  // Draw noise\n        '),
            dict(type='equation_inline', content=r'x=\sqrt{1-\alpha}\epsilon'),
            dict(type='text', content='\nuntil converged')])])

    def test_explanations_translate_but_math_syntax_indentation_and_lines_survive(self):
        block=self.block();before=deepcopy(block);rows=algorithm_prose_items(block)
        self.assertEqual(block,before)
        for row in rows:
            row['leaf']['content']=row['original'].replace('Algorithm 2.1: Sampling','算法2.1：采样').replace('Draw noise','抽取噪声').replace('converged','收敛')
        restore_algorithm_prose(rows)
        nodes=block['content'][0]['content']
        math=lambda b:[n for n in b['content'][0]['content'] if n['type']=='equation_inline']
        self.assertEqual(math(block),math(before))
        text=''.join(n['content'] for n in nodes)
        self.assertIn('\nrepeat\n    for ',text)
        self.assertIn(' do  // 抽取噪声\n        ',text)
        self.assertTrue(text.endswith('\nuntil 收敛'))
        self.assertEqual(text.count('\n'),4)

    def test_code_ambiguous_bodies_and_multiline_math_remain_opaque(self):
        for defect in ['not_algorithm','wrong_body','string_body','string_node','image','multiline_math']:
            block=self.block()
            if defect=='not_algorithm':block.pop('sub_type')
            if defect=='wrong_body':block['content'][0]['type']='code_body'
            if defect=='string_body':block['content']='print(3)'
            if defect=='string_node':block['content'][0]['content'].append('print(3)')
            if defect=='image':block['content'][0]['content'].append(dict(type='image',content='noise'))
            if defect=='multiline_math':block['content'][0]['content'][1]['content']='a\nb'
            before=deepcopy(block)
            self.assertEqual(algorithm_prose_items(block),[])
            self.assertEqual(block,before)

    def test_nested_control_syntax_is_protected_at_line_boundaries(self):
        block=self.block()
        block['content'][0]['content']=[dict(type='text',content='if '),
            dict(type='equation_inline',content='x>0'),
            dict(type='text',content=' then\n    return '),
            dict(type='equation_inline',content='x'),
            dict(type='text',content='\nelse if '),dict(type='equation_inline',content='x<0'),
            dict(type='text',content=' then\n    return '),dict(type='equation_inline',content='-x'),
            dict(type='text',content='\nend if')]
        rows=algorithm_prose_items(block)
        self.assertTrue(rows)
        for row in rows:
            self.assertFalse(any(w in row['original'] for w in ['return','else','then','if']))
        before=deepcopy(block);restore_algorithm_prose(rows)
        self.assertEqual(''.join(n['content'] for n in block['content'][0]['content']),
                         ''.join(n['content'] for n in before['content'][0]['content']))

    def test_invalid_result_cannot_partially_mutate_source(self):
        for value in ['新行\n错误','⟪MATH_2⟫⟪MATH_1⟫⟪MATH_3⟫']:
            block=self.block();before=deepcopy(block);rows=algorithm_prose_items(block)
            rows[2]['leaf']['content']=value
            with self.assertRaises(ValueError):restore_algorithm_prose(rows)
            self.assertEqual(block,before)

    def test_translator_rejects_reordered_syntax_and_newlines(self):
        for value in ['⟪KEEP_1⟫ 抽取 ⟪KEEP_0⟫','⟪KEEP_0⟫抽取\n⟪KEEP_1⟫']:
            client=Client(dict(items=[dict(id='a',text=value)],terms={}))
            with self.assertRaises(ValueError):
                Translator(client).translate([dict(id='a',text='$x$ Draw $y$',role='algorithm_prose')])

    def test_source_pipeline_records_algorithm_prose_and_reuses_checkpoint(self):
        with TemporaryDirectory() as name:
            root=Path(name);block=self.block()
            pdf,source=middle_source(root,[('code',block['content'])])
            d=read(source/'middle_json.json');d['pages'][0]['blocks'][0]['sub_type']='algorithm'
            save(source/'middle_json.json',d)
            client=Client(lambda payload:dict(items=[dict(id=r['id'],text=r['text'].replace('Algorithm','算法').replace('Sampling','采样').replace('Draw noise','抽取噪声').replace('converged','收敛')) for r in payload['items']],terms={}))
            result=translate_source(pdf,source,root/'translated',load_config(),client=client)
            translated=read(result/'middle_json.json')['pages'][0]['blocks'][0]
            self.assertIn('算法',''.join(n['content'] for n in translated['content'][0]['content']))
            self.assertTrue(read(result/'manifest.json')['translation']['algorithm_prose'])
            translate_source(pdf,source,result,load_config(),client=Client(lambda _:self.fail('Repeated API call')))
            self.assertEqual(read(source/'middle_json.json'),d)
