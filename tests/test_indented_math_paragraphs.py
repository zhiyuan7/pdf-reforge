from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pymupdf

from book_pipeline.ingestion.native_paragraphs import split_indented_math_paragraphs


class IndentedMathParagraphTests(TestCase):
    def source(self):
        texts = ['A formula ', 'x', '2', ' finishes this sentence.',
                 'A new paragraph begins with ordinary prose',
                 'and wraps back to the common column edge',
                 'before ending independently.']
        xs = [.15,.30,.315,.33,.175,.15,.15]
        ys = [.2,.2,.196,.2,.217,.232,.247]
        rights = [.29,.314,.322,.59,.78,.78,.53]
        lookup = {str(n):dict(id=str(n),line=max(0,n-3),text=t,size=7 if n==2 else 10,
                     origin=[x,y],bbox=[x,y-.012,right,y+.003],
                     font='CMMI7' if n==2 else 'Roman',color=0)
                  for n,(t,x,y,right) in enumerate(zip(texts,xs,ys,rights))}
        parts = [dict(kind='text',spans=['0']),dict(kind='math',spans=['1','2'],latex='x^2'),
                 dict(kind='text',spans=['3','4','5','6'])]
        return [dict(type='text',bbox=[.15,.188,.78,.25],parts=parts)],lookup

    def test_indentation_recovers_a_real_boundary_after_inline_math(self):
        rows,ink=self.source();before=deepcopy((rows,ink))
        result=split_indented_math_paragraphs(rows,ink)
        self.assertEqual((rows,ink),before)
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]['parts'][1],rows[0]['parts'][1])
        self.assertEqual(result[1]['parts'],[dict(kind='text',spans=['4','5','6'])])
        self.assertEqual(result[1]['native_paragraph_start']['first_span'],'4')
        self.assertEqual([s for r in result for p in r['parts'] for s in p['spans']],list(ink))

    def test_uncertain_indent_sentence_grid_column_and_math_ownership_abstain(self):
        for defect in ['no_indent','excess_indent','unfinished','lowercase','short_start',
                       'no_wrap','line_gap','size','color','missing','caption','list','math_crossing']:
            with self.subTest(defect=defect):
                rows,ink=self.source()
                if defect=='no_indent':ink['4']['bbox'][0]=.15
                if defect=='excess_indent':ink['4']['bbox'][0]=.25
                if defect=='unfinished':ink['3']['text']=' remains unfinished'
                if defect=='lowercase':ink['4']['text']='and continues the same sentence'
                if defect=='short_start':ink['4']['bbox'][2]=.65
                if defect=='no_wrap':ink['5']['bbox'][0]=.175
                if defect=='line_gap':ink['4']['origin'][1]=.223
                if defect=='size':ink['4']['size']=13
                if defect=='color':ink['4']['color']=255
                if defect=='missing':ink['2'].pop('bbox')
                if defect=='caption':rows[0]['type']='image_caption'
                if defect=='list':ink['4']['text']='1. A numbered item'
                if defect=='math_crossing':
                    rows[0]['parts']=[dict(kind='text',spans=['0']),
                        dict(kind='math',spans=['1','2','3','4'],latex='x^2'),
                        dict(kind='text',spans=['5','6'])]
                self.assertEqual(split_indented_math_paragraphs(rows,ink),rows)

    def test_native_ingestion_keeps_the_proven_paragraph_and_math_parts(self):
        from book_pipeline.ingestion.native import native_page
        rows,ink=self.source();client=Mock();client.ask.return_value=dict(blocks=rows)
        with TemporaryDirectory() as name,pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            with patch('book_pipeline.ingestion.native.review_hyphens',return_value=(ink,set(),{})):
                result=native_page(page,list(ink.values()),client,Path(name),72)
        self.assertEqual(len(result['blocks']),2)
        self.assertIn('native_paragraph_start',result['blocks'][1])
        self.assertEqual([v['content'] for v in result['blocks'][0]['content'] if v['type']=='equation_inline'],['x^2'])
        self.assertNotIn('new paragraph',str(result['blocks'][0]))

    def continuation_source(self):
        texts = ['remaining output is mapped to the desired classes and fine-tuned.',
                 'For this benchmark, the system is evaluated on labeled images.',
                 'However, training from scratch gives a different result.',
                 'The comparison also depends on the available training data.',
                 'This final line closes the separate paragraph.']
        ink = {str(n):dict(id=str(n),text=t,size=10,font='Roman',color=0,
                   origin=[.175 if n==1 else .15,.2+.015*n],
                   bbox=[.175 if n==1 else .15,.188+.015*n,
                         .6 if n==4 else .78,.203+.015*n])
               for n,t in enumerate(texts)}
        return [dict(type='text',bbox=[.15,.188,.78,.263],
                     parts=[dict(kind='text',spans=list(ink))])],ink

    def test_full_line_continuation_can_end_before_a_proven_indented_paragraph(self):
        for right in [.735,.78]:
            with self.subTest(right=right):
                rows,ink=self.continuation_source();ink['0']['bbox'][2]=right
                before=deepcopy((rows,ink))
                result=split_indented_math_paragraphs(rows,ink)
                self.assertEqual((rows,ink),before)
                self.assertEqual([r['parts'][0]['spans'] for r in result],
                                 [['0'],['1','2','3','4']])
                self.assertEqual(result[1]['native_paragraph_start']['first_span'],'1')

    def test_full_line_boundary_requires_initial_continuation_and_three_wraps(self):
        for defect in ['uppercase','unfinished','no_indent','small_indent','large_indent',
                       'short_start','few_lines','third_wrap','column','bold','list',
                       'color','size','gap','later_boundary']:
            with self.subTest(defect=defect):
                rows,ink=self.continuation_source()
                if defect=='uppercase':ink['0']['text']='The remaining output is fine-tuned.'
                if defect=='unfinished':ink['0']['text']='remaining output continues without ending'
                if defect=='no_indent':ink['1']['bbox'][0]=.15
                if defect=='small_indent':ink['1']['bbox'][0]=.155
                if defect=='large_indent':ink['1']['bbox'][0]=.25
                if defect=='short_start':ink['1']['bbox'][2]=.6
                if defect=='few_lines':rows[0]['parts'][0]['spans'].remove('4')
                if defect=='third_wrap':ink['4']['bbox'][0]=.175
                if defect=='column':ink['0']['bbox'][0]=.1
                if defect=='bold':ink['1']['font']='RomanBold'
                if defect=='list':ink['1']['text']='1. A numbered item'
                if defect=='color':ink['1']['color']=255
                if defect=='size':ink['1']['size']=13
                if defect=='gap':ink['1']['origin'][1]+=.01
                if defect=='later_boundary':
                    extra=deepcopy(ink['0']);extra.update(id='extra',text='earlier full line',
                        origin=[.15,.185],bbox=[.15,.173,.78,.188])
                    ink['extra']=extra;rows[0]['parts'][0]['spans'].insert(0,'extra')
                self.assertEqual(split_indented_math_paragraphs(rows,ink),rows)
