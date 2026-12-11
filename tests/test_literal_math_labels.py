"""Numbered prose labels must reach translation without exposing real math."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.config import digest, load_config, read
from book_pipeline.ingestion.translation import literal_inline_labels, translate_source
from book_pipeline.ingestion.source import load_source
from tests.test_auto_ingestion import Client, middle_source


class LiteralMathLabelsTests(unittest.TestCase):
    def test_starred_label_translation_protects_marker_and_following_math(self):
        for suffix in ('^*', r'^{\ast}', r'^{\star}'):
            with self.subTest(suffix=suffix), TemporaryDirectory() as name:
                root = Path(name)
                original = r'\text{Exercise 4.12}'+suffix
                pdf, source = middle_source(root, [('paragraph_title', [
                    dict(type='equation_inline', content=original),
                    dict(type='text', content=' Compute '),
                    dict(type='equation_inline', content='x^2'),
                    dict(type='text', content='.')])])
                before = digest(source/'middle_json.json')
                def answer(payload):
                    row = payload['items'][0]
                    self.assertEqual(row['protected_values'], {
                        '⟪KEEP_0⟫':'4.12', '⟪KEEP_1⟫':'⟪MATH_0⟫', '⟪KEEP_2⟫':'⟪MATH_1⟫'})
                    return dict(items=[dict(id=row['id'], text='习题⟪KEEP_0⟫⟪KEEP_1⟫ 计算⟪KEEP_2⟫。')], terms={})
                out = translate_source(pdf, source, root/'translated', load_config(), client=Client(answer))
                atoms = load_source(pdf, out)['atoms']
                self.assertEqual([a['content'] for a in atoms if a['kind']=='math'], ['{}'+suffix, 'x^2'])
                self.assertEqual(atoms[0]['content'], '习题4.12')
                self.assertEqual(digest(source/'middle_json.json'), before)
                rows = read(out/'manifest.json')['translation']['literal_inline_labels']
                self.assertEqual(rows[0]['original']['content'], original)

    def test_math_attached_to_label_is_never_exposed_as_prose(self):
        for suffix in ('^2', '_i', '^*+x', r'^{\ast+x}', r'\quad x'):
            node = dict(type='text', content=[dict(type='equation_inline',
                content=r'\text{Exercise 4.12}'+suffix)])
            before = deepcopy(node)
            self.assertEqual(literal_inline_labels(node), [])
            self.assertEqual(node, before)

    def test_only_whole_inline_prose_labels_qualify(self):
        for role in ('equation_inline', 'inline_equation'):
            node = dict(type=role, content=r'\text{Exercise 7.12b}', bbox=[.1,.2,.3,.4])
            before = deepcopy(node)
            rows = literal_inline_labels(node)
            self.assertEqual(rows, [dict(path=[], original=before, literal='Exercise 7.12b')])
            self.assertEqual(node, {**before, 'type':'text', 'content':'Exercise 7.12b'})
        for role, text in [('equation', r'\text{Problem 2.1}'),
                           ('equation_inline', r'x+\text{Problem 2.1}'),
                           ('equation_inline', r'\text{if } x>0'),
                           ('equation_inline', r'\text{Problem 2.1}\quad x'),
                           ('equation_inline', r'\text{Problem x}'),
                           ('equation_inline', r'\text{Problem 2.1*}')]:
            with self.subTest(role=role, text=text):
                node=dict(type=role, content=text);before=deepcopy(node)
                self.assertEqual(literal_inline_labels(node), [])
                self.assertEqual(node, before)
        for role in ('code', 'code_body', 'header'):
            node=dict(type=role, content=[dict(type='equation_inline', content=r'\text{Problem 2.1}')])
            before=deepcopy(node)
            self.assertEqual(literal_inline_labels(node), [])
            self.assertEqual(node, before)
        nested=dict(type='equation_inline',content=[dict(type='text',content='Exercise 7.1')])
        before=deepcopy(nested)
        self.assertEqual(literal_inline_labels(nested), [])
        self.assertEqual(nested,before)

    def test_full_translation_retains_label_number_math_and_immutable_source(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            pdf,source=middle_source(root,[('text',[
                dict(type='equation_inline',content=r'\text{Problem 2.1}'),
                dict(type='text',content=' Compute the gradient of '),
                dict(type='equation_inline',content='x^2'),
                dict(type='text',content='.')])])
            before=digest(source/'middle_json.json')
            def answer(payload):
                row=payload['items'][0]
                self.assertIn('Problem ⟪KEEP_0⟫', row['text'])
                self.assertEqual(row['protected_values'], {'⟪KEEP_0⟫':'2.1','⟪KEEP_1⟫':'⟪MATH_0⟫'})
                return dict(items=[dict(id=row['id'],text='习题⟪KEEP_0⟫ 计算⟪KEEP_1⟫的梯度。')],terms={})
            client=Client(answer)
            out=translate_source(pdf,source,root/'translated',load_config(),client=client)
            atoms=load_source(pdf,out)['atoms']
            self.assertEqual([a['content'] for a in atoms if a['kind']=='math'], ['x^2'])
            self.assertTrue(atoms[0]['content'].startswith('习题2.1'))
            record=read(out/'manifest.json')['translation']['literal_inline_labels']
            self.assertEqual(record[0]['original']['content'],r'\text{Problem 2.1}')
            self.assertEqual(digest(source/'middle_json.json'),before)
            translate_source(pdf,source,out,load_config(),client=client)
            self.assertEqual(len(client.calls),1)
