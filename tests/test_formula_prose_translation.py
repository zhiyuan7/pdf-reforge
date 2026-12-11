"""Formula conjunction translation retains byte-identical mathematical fragments."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.config import digest,load_config,read
from book_pipeline.ingestion.formula_prose import (
    formula_connector_items,restore_formula_connectors,validate_connector_template)
from book_pipeline.ingestion.translation import translate_source
from book_pipeline.ingestion.source import load_source
from tests.test_auto_ingestion import Client,middle_source


class FormulaProseTranslationTests(unittest.TestCase):
    def test_connector_at_start_middle_end_and_repeated_slots(self):
        for source,translated,expected in [
            (r'x \text{ and } y','$x $ 和 $ y$',r'x \text{ 和 } y'),
            (r'x,\text{and}','$x,$和',r'x,\text{和}'),
            (r'\text{or }x','或$x$',r'\text{或 }x'),
            (r'x\text{and}y\text{or}z','$x$和$y$或$z$',r'x\text{和}y\text{或}z')]:
            with self.subTest(source=source):
                node=dict(type='equation_inline',content=source,bbox=[.1,.2,.5,.3])
                row,=formula_connector_items(node)
                self.assertEqual(node['content'],source)
                row['leaf']['content']=translated
                result=restore_formula_connectors(row)
                self.assertEqual(node['content'],expected)
                self.assertEqual(result,dict(original=source,translated=expected))
                self.assertEqual(node['bbox'],[.1,.2,.5,.3])

    def test_nested_labels_operators_code_and_math_without_connectors_stay_opaque(self):
        for source in [r'x_{\text{and}}',r'\text{variance of }x',r'\operatorname{and}[x,y]',
                       r'\text{and}',r'x\text{and}y$',r'\underbrace{x}_{\text{or}}']:
            node=dict(type='equation_inline',content=source)
            before=deepcopy(node)
            self.assertEqual(formula_connector_items(node),[])
            self.assertEqual(node,before)
        for role in ['code','code_body','header','footer']:
            node=dict(type=role,content=[dict(type='equation_inline',content=r'x\text{and}y')])
            self.assertEqual(formula_connector_items(node),[])

    def test_out_of_order_math_moved_connector_and_extra_text_are_rejected(self):
        source='⟪KEEP_0⟫ and ⟪KEEP_1⟫'
        validate_connector_template(source,'⟪KEEP_0⟫ 和 ⟪KEEP_1⟫')
        for translated in ['⟪KEEP_1⟫和⟪KEEP_0⟫','和⟪KEEP_0⟫⟪KEEP_1⟫',
                           '⟪KEEP_0⟫和⟪KEEP_1⟫。','⟪KEEP_0⟫and⟪KEEP_1⟫',
                           '⟪KEEP_0⟫⟪TERM:and⟫⟪KEEP_1⟫']:
            with self.subTest(translated=translated),self.assertRaises(ValueError):
                validate_connector_template(source,translated)
        node=dict(type='equation',content=r'x\text{and}y')
        row,=formula_connector_items(node)
        row['leaf']['content']='$y$和$x$'
        with self.assertRaises(ValueError):restore_formula_connectors(row)
        self.assertEqual(node['content'],row['original'])

    def test_full_source_translates_inline_and_display_connectors_and_resumes_offline(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            formula=r'x \text{ and } y'
            display=r'a=b \quad\text{or}\quad c=d.\tag{4.1}'
            pdf,source=middle_source(root,[('text',[
                dict(type='text',content='Compare '),dict(type='equation_inline',content=formula),
                dict(type='text',content='.')]),('equation',[dict(type='equation',content=display)])])
            before=digest(source/'middle_json.json')
            def answer(payload):
                rows=[]
                for row in payload['items']:
                    if row.get('role')=='formula_connectors':
                        text=row['text'].replace(' and ',' 和 ').replace(' or ',' 或 ')
                    else:text='比较⟪KEEP_0⟫。'
                    rows.append(dict(id=row['id'],text=text))
                return dict(items=rows,terms={})
            client=Client(answer);cfg=load_config();out=root/'translated'
            translate_source(pdf,source,out,cfg,client=client)
            atoms=load_source(pdf,out)['atoms']
            self.assertEqual([a['content'] for a in atoms if a['kind'] in {'math','display_math'}],
                [formula.replace(' and ',' 和 '),display.replace('{or}','{或}')])
            records=read(out/'manifest.json')['translation']['formula_connectors']
            self.assertEqual([r['original'] for r in records],[formula,display])
            self.assertEqual(digest(source/'middle_json.json'),before)
            count=len(client.calls)
            translate_source(pdf,source,out,cfg,client=Client(lambda _:self.fail('Unexpected request')))
            self.assertEqual(len(client.calls),count)
