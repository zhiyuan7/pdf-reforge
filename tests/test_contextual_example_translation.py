"""A numbered example and a data example must not share a glossary sense."""
import unittest

from book_pipeline.ingestion.translation import Translator, PROMPT


class ReplyClient:
    def __init__(self, reply):
        self.reply = reply
        self.payload = None

    def ask(self, task, prompt, payload, validator):
        self.payload = payload
        validator(self.reply)
        return self.reply


class ContextualExampleTests(unittest.TestCase):
    def test_numbered_section_example_keeps_heading_role_and_exercise_label_separate(self):
        client = ReplyClient(dict(items=[
            dict(id='section', text='⟪KEEP_0⟫ 示例⟪KEEP_1⟫：一元回归'),
            dict(id='worked', text='例题⟪KEEP_0⟫：计算均值。'),
        ], terms={}))
        result = Translator(client).translate([
            dict(id='section', text='5.3 Example 1: univariate regression', role='paragraph_title'),
            dict(id='worked', text='Example 4.2: Compute the mean.', role='text'),
        ])
        self.assertEqual(result['section'], '5.3 示例1：一元回归')
        self.assertEqual(result['worked'], '例题4.2：计算均值。')
        self.assertEqual(client.payload['items'][0]['role'], 'paragraph_title')
        self.assertNotIn('role', client.payload['items'][1])

    def test_joint_senses_do_not_inherit_bare_joint_glossary(self):
        glossary = {'joint': '联合', 'joints': '关节', 'joint distribution': '联合分布'}
        client = ReplyClient(dict(items=[
            dict(id='kink', text='隐藏单元创建一个连接点。'),
            dict(id='density', text='计算⟪TERM:joint distribution⟫。')], terms={}))
        translator = Translator(client, glossary, seen=glossary)
        result = translator.translate([
            dict(id='kink', text='The hidden unit creates one joint.'),
            dict(id='density', text='Compute the joint distribution.')])
        self.assertEqual(result['kink'], '隐藏单元创建一个连接点。')
        self.assertEqual(result['density'], '计算联合分布。')
        self.assertNotIn('joint', client.payload['glossary'])
        self.assertNotIn('joints', translator.glossary)
        self.assertEqual(glossary['joint'], '联合')

    def test_bare_joint_term_is_rejected(self):
        client = ReplyClient(dict(items=[dict(id='a', text='创建一个⟪TERM:joint⟫。')],
                                 terms={'joint': '联合'}))
        with self.assertRaises(ValueError):
            Translator(client).translate([dict(id='a', text='Create one joint.')])

    def test_joint_context_preserves_formulas_and_anatomical_sense(self):
        from copy import deepcopy
        from book_pipeline.ingestion.translation import pack_inline_math, unpack_inline_math
        paragraph = dict(type='text', content=[
            dict(type='text', content='A network with '),
            dict(type='equation_inline', content='D'),
            dict(type='text', content=' hidden units has at most '),
            dict(type='equation_inline', content='D+1'),
            dict(type='text', content=' linear regions separated by joints.')])
        saved = deepcopy(paragraph)
        pack_inline_math(paragraph)
        client = ReplyClient(dict(items=[
            dict(id='curve', text='具有⟪KEEP_0⟫个隐藏单元的网络至多有⟪KEEP_1⟫个由折点分隔的线性区域。'),
            dict(id='robot', text='机器人移动各个关节。')], terms={}))
        t = Translator(client, {'joints':'关节', 'joint distribution':'联合分布'})
        result = t.translate([
            dict(id='curve', text=paragraph['content'][0]['content']),
            dict(id='robot', text='The robot moves its joints.')])
        paragraph['content'][0]['content'] = result['curve']
        unpack_inline_math(paragraph)
        self.assertEqual([n for n in paragraph['content'] if n['type']=='equation_inline'],
                         [n for n in saved['content'] if n['type']=='equation_inline'])
        self.assertIn('折点', ''.join(n['content'] for n in paragraph['content']))
        self.assertEqual(result['robot'], '机器人移动各个关节。')
        self.assertNotIn('joints', client.payload['glossary'])
        self.assertEqual(client.payload['items'][0]['protected_values'],
                         {'⟪KEEP_0⟫':'⟪MATH_0⟫', '⟪KEEP_1⟫':'⟪MATH_1⟫'})

    def test_numbered_data_and_illustrative_senses_in_one_batch(self):
        client = ReplyClient(dict(items=[
            dict(id='label', text='例题⟪KEEP_0⟫：计算均值。'),
            dict(id='data', text='使用每个训练样本和数据样本。'),
            dict(id='illustration', text='例如，考虑下列例子。'),
        ], terms={}))
        translator = Translator(client, {'example':'例题', 'examples':'样本'}, seen=['example'])
        result = translator.translate([
            dict(id='label', text='Example 4.2: Compute the mean.'),
            dict(id='data', text='Use each training example and data example.'),
            dict(id='illustration', text='For example, consider the following examples.'),
        ])
        self.assertEqual(result['label'], '例题4.2：计算均值。')
        self.assertEqual(result['data'], '使用每个训练样本和数据样本。')
        self.assertEqual(result['illustration'], '例如，考虑下列例子。')
        self.assertEqual(client.payload['glossary'], {})
        self.assertNotIn('example', translator.glossary)
        self.assertNotIn('example', translator.seen)
        self.assertIn('Example仅在编号例题标签或其引用中', PROMPT)

    def test_bare_example_cannot_poison_later_requests(self):
        for word in ['example', 'Examples']:
            with self.subTest(word=word):
                client = ReplyClient(dict(items=[dict(id='a', text='⟪TERM:'+word+'⟫')], terms={word:'例题'}))
                translator = Translator(client)
                with self.assertRaisesRegex(ValueError, 'in context'):
                    translator.translate([dict(id='a', text=word)])
                self.assertEqual(translator.glossary, {})
                self.assertEqual(translator.templates, {})

    def test_complete_technical_phrase_remains_consistent(self):
        client = ReplyClient(dict(items=[dict(id='a', text='使用⟪TERM:training examples⟫。')], terms={}))
        translator = Translator(client, {'example':'例题', 'training examples':'训练样本'}, seen=['training examples'])
        self.assertEqual(translator.translate([dict(id='a', text='Use training examples.')]), {'a':'使用训练样本。'})
        self.assertEqual(client.payload['glossary'], {'training examples':'训练样本'})


if __name__ == '__main__':
    unittest.main()
