import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.ai.client import DeepSeekClient, DecisionUncertain
from book_pipeline.config import load_config
from book_pipeline.ingestion.native_index import recover_index_pages, preserve_index_alias, leading_math_prefix
from book_pipeline.ingestion.translation import Translator, protect
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import write_project
from book_pipeline.structure.recognized_headings import recognized_heading_registry


class NativeIndexTests(unittest.TestCase):
    def test_case_sensitive_alias_and_native_lowered_subscript(self):
        self.assertEqual(preserve_index_alias('ELBO, see evidence lower bound','证据下界，见证据下界'),
                         'ELBO，见证据下界')
        self.assertEqual(preserve_index_alias('fairness, see bias','公平性，见偏差'),'公平性，见偏差')
        text,keep=protect('ReLU, see rectified linear unit','index_entry')
        self.assertEqual(keep,['ReLU']);self.assertTrue(text.startswith('⟪KEEP_0⟫,'))
        spans=[dict(text='ℓ',font='CMMI8',size=8,origin=(40,100)),
               dict(text='p',font='CMMI6',size=6,origin=(44,101))]
        self.assertEqual(leading_math_prefix(spans),dict(text='ℓp',tex=r'\ell_{p}'))
        spans[1]['origin']=(44,100)
        self.assertIsNone(leading_math_prefix(spans))

    def fixture(self, pdf, title=True):
        page = pdf.new_page(width=500,height=700)
        if title:page.insert_text((40,100),'Index',fontsize=18)
        for col,x in enumerate((40,270)):
            for n in range(22):
                # The last parent in column one owns the first child in two.
                depth = 1 if (col == 1 and n == 0) or n == 1 else 0
                text = 'parent' if n == 21 else f'child, {10+n}, {30+n}'
                page.insert_text((x+depth*16,150+n*17),text,fontsize=8)
        page.insert_text((40,650),'Source footer',fontsize=9)
        return page

    def test_rebuilds_rows_columns_parents_and_preserves_all_locators(self):
        with pymupdf.open() as pdf:
            self.fixture(pdf)
            rows = recover_index_pages(pdf,[1])[1]
            entries = [r for r in rows if r['type']=='index_entry']
            self.assertEqual(len(entries),44)
            self.assertEqual(rows[0]['type'],'doc_title')
            self.assertEqual(entries[22]['source_index']['ancestors'],['parent'])
            self.assertEqual(entries[1]['source_index']['depth'],1)
            self.assertEqual(entries[0]['source_index']['locator'],'10, 30')
            self.assertEqual(rows[-1]['type'],'footer')

    def test_rejects_prose_missing_heading_and_nonconsecutive_review(self):
        with pymupdf.open() as pdf:
            self.fixture(pdf,False)
            with self.assertRaises(ValueError):recover_index_pages(pdf,[1])
            with self.assertRaises(ValueError):recover_index_pages(pdf,[1,3])
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            page.insert_text((40,100),'Index',fontsize=18)
            for x in (40,270):
                for n in range(22):page.insert_text((x,150+n*17),'Ordinary prose.',fontsize=8)
            with self.assertRaises(ValueError):recover_index_pages(pdf,[1])

    def test_index_context_is_sent_without_becoming_visible_parent_text(self):
        with tempfile.TemporaryDirectory() as directory:
            def transport(task,messages,settings):
                payload=json.loads(messages[1]['content'][0]['text'])
                self.assertEqual(payload['items'][0]['role'],'index_entry')
                self.assertEqual(payload['items'][0]['index_ancestors'],['probability distribution'])
                self.assertEqual(payload['items'][0]['index_context'], 'The joint distribution describes both variables.')
                return dict(content=json.dumps(dict(items=[dict(id='row',text='联合，⟪KEEP_0⟫')],terms={})),
                            finish_reason='stop',usage=dict(prompt_tokens=20,completion_tokens=20))
            client=DeepSeekClient({**load_config(),'budget':None},directory,transport=transport)
            result=Translator(client).translate([dict(id='row',text='joint, 449',role='index_entry',
                    index_ancestors=['probability distribution'],
                    index_context='The joint distribution describes both variables.', annotate=False)])
            self.assertEqual(result['row'],'联合，449')

    def test_reordered_index_locators_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            def transport(*args):
                return dict(content=json.dumps(dict(items=[dict(id='row',text='词条，⟪KEEP_1⟫，⟪KEEP_0⟫')],terms={})),
                            finish_reason='stop',usage=dict(prompt_tokens=20,completion_tokens=20))
            client=DeepSeekClient({**load_config(),'budget':None,'attempts':1},directory,transport=transport)
            with self.assertRaises(DecisionUncertain):
                Translator(client).translate([dict(id='row',text='entry, 10, 20',role='index_entry')])

    def test_short_index_concepts_require_translation_but_known_names_remain(self):
        for source,glossary,valid in [('trajectory, 382',{},False),
                ('transformer, 207',{'transformer':'Transformer模型'},False),
                ('tanh, 38',{'tanh':'tanh'},True)]:
            with self.subTest(source=source),tempfile.TemporaryDirectory() as directory:
                def transport(task,messages,settings):
                    payload=json.loads(messages[1]['content'][0]['text'])
                    return dict(content=json.dumps(dict(items=payload['items'],terms={})),
                        finish_reason='stop',usage=dict(prompt_tokens=20,completion_tokens=20))
                client=DeepSeekClient({**load_config(),'budget':None,'attempts':1},directory,transport=transport)
                translator=Translator(client,glossary);items=[dict(id='row',text=source,role='index_entry')]
                if valid:self.assertEqual(translator.translate(items)['row'],source)
                else:
                    with self.assertRaises(DecisionUncertain):translator.translate(items)

    def test_rendered_index_has_columns_heading_and_one_entry_per_row(self):
        with tempfile.TemporaryDirectory() as directory,pymupdf.open() as pdf:
            root=Path(directory);self.fixture(pdf);path=root/'source.pdf';pdf.save(path)
            blocks=recover_index_pages(pdf,[1])[1]
            blocks[1]['content'][0]['content']='ℓp, 443'
            blocks[1]['source_index'].update(original_text='ℓp, 443',
                leading_math=dict(text='ℓp',tex=r'\ell_{p}'))
            atoms=[]
            for b in blocks:
                text=b['content'][0]['content'];key='g'+str(b['index'])
                atoms.append(dict(id=key,group=key,page=0,kind='text',content=text,length=len(text),
                    role=b['type'],block_type=b['type'],bbox=b['bbox'],extraction_method='native',
                    **({'source_index':b['source_index']} if b.get('source_index') else {})))
            index=SourceIndex(dict(source_pdf=str(path),atoms=atoms,source_page_count=1))
            headings=recognized_heading_registry(index)
            self.assertEqual(headings[0]['kind'],'chapter')
            exclusions=[dict(lo=index.prefix[n],hi=index.prefix[n+1],reason='source_marginal')
                        for n,a in enumerate(atoms) if a['role']=='footer']
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=exclusions,bold_spans=[]),
                headings,[],dict(title='Index regression'),load_config(),project)
            tex='\n'.join(p.read_text() for p in (project/'chapters').glob('*.tex'))
            self.assertEqual(tex.count(r'\BookIndexEntry{'),44)
            self.assertEqual(tex.count(r'\begin{BookIndex}'),1)
            self.assertEqual(tex.count(r'\end{BookIndex}'),1)
            self.assertIn(r'\ensuremath{\ell_{p}}',tex)
            parent=next(line for line in tex.splitlines() if 'hypertarget{source-g1}' in line)
            self.assertTrue(parent.endswith('}{1}'),parent)
            self.assertNotIn('Source footer',tex)
            self.assertTrue(audit['coverage_complete'])


if __name__=='__main__':unittest.main()
