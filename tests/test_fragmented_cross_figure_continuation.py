"""A live same-baseline fragment belongs to the whole cross-figure paragraph."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.formula_flow import continued_formula_flow_rows
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_prose import fragmented_native_prose


class FragmentedCrossFigureContinuationTests(unittest.TestCase):
    def source(self, root, *, indent=0, colon=True):
        path=root/'original.pdf'
        left='These word representations must interact with each'
        edge=40+pymupdf.get_text_length(left,fontsize=10)
        first=['other) before the next stage.', 'Both units add to the original']
        prefix='input). '
        suffix='In addition, statistics'
        following=['normalize every embedding separately.',
                   'The same network applies to every word.',
                   'The next embedding passes through it.',
                   'The complete series of operations'+(':' if colon else '.')]
        inset=40+pymupdf.get_text_length(prefix,fontsize=10)
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=500,height=800)
            p.insert_text((40,650),'The layer contains several networks.',fontsize=10)
            p.insert_text((40,662),left,fontsize=10)
            p=pdf.new_page(width=500,height=800)
            for k,t in enumerate(first+[prefix+suffix]+following):
                p.insert_text((40+(indent if k>=3 else 0),350+12*k),t,fontsize=10)
            pdf.save(path)
        image=root/'figure.png'
        pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.IRect(0,0,180,60),False)
        pix.clear_with(180);pix.save(image)
        def atom(key,page,text,box,**kw):
            return dict(id=key,group=key,page=page,kind='text',role='text',block_type='text',
                        content=text,length=len(text),bbox=box,extraction_method='native',**kw)
        atoms=[atom('left',0,'该层允许词表示彼此',[40/500,639/800,edge/500,665/800]),
               dict(id='figure',group='figure',page=1,kind='image',role='image_body',block_type='image',
                    content='',length=1,asset=str(image),bbox=[.08,.12,.6,.22],extraction_method='native'),
               atom('caption',1,'图 2.3 完整流程。',[.08,.23,.6,.25]),
               atom('right',1,'交互），再接下一阶段。两个单元加回输入。',
                    [40/500,339/800,edge/500,377/800]),
               atom('tail',1,'此外，单独归一化每个嵌入。完整操作如下：',
                    [inset/500,363/800,edge/500,425/800]),
               atom('display',1,r'x\leftarrow x+f[x]\tag{2.3}',[.08,.56,.6,.6])]
        atoms[2].update(role='image_caption',block_type='image_caption')
        atoms[-1].update(kind='display_math',role='equation',block_type='equation')
        return SourceIndex(dict(source_pdf=str(path),source_page_count=2,atoms=atoms))

    def test_complete_live_baseline_join_is_moved_with_its_formula(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            joins=fragmented_native_prose(index,reviewed_pages=[2])
            self.assertEqual([(r['left'],r['right'],r['boundary']) for r in joins],
                             [('right','tail','same_source_baseline')])
            row,=cross_figure_prose(index,pages=[1,2],prose_joins=joins)
            self.assertEqual(row['moved_range'],index.prefix[3:6:2])
            self.assertEqual(row['continuation_line_count'],7)
            self.assertEqual(row['continuation_prose_groups'],['right','tail'])
            flow,=continued_formula_flow_rows(index,[row],pages=[1,2])
            self.assertEqual(flow['keep_end'],index.prefix[6])
            self.assertEqual(index.source,before)
            for changes in [dict(continuation_prose_groups=[]),dict(continuation_prose_join=['right','display']),
                            dict(continuation_line_count=9)]:
                self.assertEqual(continued_formula_flow_rows(index,[dict(row,**changes)],pages=[1,2]),[])
            for key in ['left','right','tail','display','figure']:
                self.assertEqual(continued_formula_flow_rows(index,[row],pages=[1,2],changed=[key]),[])

    def test_indents_missing_review_and_edits_do_not_create_full_paragraph_join(self):
        for defect in ['indent','unreviewed','changed','heading','occupied','wrong_proof','no_colon']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.source(Path(name),indent=15 if defect=='indent' else 0,colon=defect!='no_colon')
                changed=['tail'] if defect=='changed' else []
                if defect=='heading':index.atoms[4]['role']='paragraph_title'
                joins=fragmented_native_prose(index,reviewed_pages=[] if defect=='unreviewed' else [2],changed=changed)
                if defect=='wrong_proof':joins=[dict(r,boundary='source_column_wrap') for r in joins]
                occupied=[dict(lo=index.prefix[4],hi=index.prefix[5])] if defect=='occupied' else []
                rows=cross_figure_prose(index,pages=[1,2],prose_joins=joins,changed=changed,occupied=occupied)
                if defect=='no_colon':
                    self.assertEqual(len(rows),1)
                    self.assertEqual(continued_formula_flow_rows(index,rows,pages=[1,2]),[])
                else:self.assertFalse(any(r.get('continuation_prose_groups') for r in rows))

    def test_pdf_contains_one_complete_paragraph_after_caption_and_before_formula(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_pages=[2],reviewed_cross_figure_pages=[1,2],
                reviewed_formula_flow_pages=[1,2]),[],[],dict(title='续段回归',author=''),
                load_config(),project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertTrue(audit['coverage_complete'])
            self.assertEqual(sum(r.get('method')=='reviewed_formula_unit_after_figure'
                                 for r in audit['source_order_layout']),1)
            with pymupdf.open(project/'main.pdf') as pdf:
                blocks=[''.join(b[4].split()) for p in pdf for b in p.get_text('blocks') if b[6]==0]
                self.assertIn('该层允许词表示彼此交互），再接下一阶段。两个单元加回输入。此外，单独归一化每个嵌入。完整操作如下：',''.join(blocks))
                names=pdf.resolve_names()
                positions=[names['source-'+k] for k in ['caption','left','right','tail','display']]
                self.assertEqual(len({p['page'] for p in positions}),1)
                # PDF block grouping depends on line leading; source anchors
                # instead prove both serialized fragments start inline.
                self.assertAlmostEqual(positions[1]['to'][1],positions[2]['to'][1],delta=1)
                self.assertAlmostEqual(positions[1]['to'][1],positions[3]['to'][1],delta=1)
                self.assertGreater(positions[0]['to'][1],positions[1]['to'][1])
                self.assertGreater(positions[-2]['to'][1],positions[-1]['to'][1])

    def test_section_heading_moves_with_its_leading_figure_and_complete_paragraph(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            heading=dict(index.atoms[0],id='heading',group='heading',role='paragraph_title',
                block_type='paragraph_title',content='2.4 完整模型层',length=len('2.4 完整模型层'),
                bbox=[.08,.72,.6,.75])
            prefill=root/'preceding.png'
            pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.IRect(0,0,100,120),False)
            pix.clear_with(210);pix.save(prefill)
            preceding=dict(index.atoms[0],id='preceding',group='preceding',kind='image',
                role='image_body',block_type='image',content='',length=1,asset=str(prefill),
                bbox=[.08,.1,.6,.7])
            previous=dict(heading,id='previous',group='previous',content='2.3 上节标题',
                          length=len('2.3 上节标题'),bbox=[.08,.05,.6,.08])
            index.atoms[2]['content']='图 2.3 完整流程。'+'这是一段需要保留紧凑行距的图注。'*6
            index.atoms[2]['length']=len(index.atoms[2]['content'])
            index=SourceIndex(dict(index.source,atoms=[previous,preceding,heading,*index.atoms]))
            registry=[dict(kind='section',lo=0,hi=index.prefix[1],anchor='previous-section',
                          label=previous['content'],heading_level=2,number='2.3'),
                      dict(kind='section',lo=index.prefix[2],hi=index.prefix[3],
                          anchor='layer',label=heading['content'],heading_level=2,number='2.4')]
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_pages=[2],reviewed_cross_figure_pages=[1,2],
                reviewed_formula_flow_pages=[1,2]),registry,[],dict(title='标题分页',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=False)
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            flow,=[r for r in audit['source_order_layout']
                   if r.get('method')=='reviewed_formula_unit_after_figure']
            self.assertTrue(flow['complete_leading_figure_unit'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                positions=[names['source-'+k] for k in ['heading','figure','caption','left','display']]
                self.assertEqual(len({p['page'] for p in positions}),1)
                self.assertGreater(positions[0]['page'],names['source-preceding']['page'])
                self.assertEqual([p['to'][1] for p in positions],
                                 sorted([p['to'][1] for p in positions],reverse=True))
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('完整流程'),1)
                page=pdf[positions[0]['page']]
                self.assertEqual(page.get_text().count('完整模型层'),1)
                header=page.get_text(clip=pymupdf.Rect(0,0,page.rect.width,32))
                self.assertNotIn('上节标题',header)
                cap_y=(pymupdf.Point(positions[2]['to'])*page.transformation_matrix).y
                body_y=(pymupdf.Point(positions[3]['to'])*page.transformation_matrix).y
                ys=sorted({round(s['origin'][1],1) for b in page.get_text('dict')['blocks']
                           for line in b.get('lines',[]) for s in line['spans']
                           if cap_y<=s['origin'][1]<body_y-1})
                gaps=[b-a for a,b in zip(ys,ys[1:]) if b-a>1]
                self.assertGreaterEqual(len(gaps),2)
                self.assertLess(max(gaps),16)
