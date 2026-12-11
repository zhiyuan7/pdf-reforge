from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.formula_flow import formula_flow_rows
from book_pipeline.publishing.latex import write_project


class FormulaFlowTests(unittest.TestCase):
    def test_leading_native_panel_label_in_mixed_image_caption_group(self):
        with TemporaryDirectory() as name:
            root=Path(name);base=self.index(root);source=root/'panel.pdf'
            with pymupdf.open(base.source['source_pdf']) as pdf:
                pdf[1].insert_text((60,130),'b)',fontsize=10);pdf.save(source)
            atoms=deepcopy(base.atoms)
            image=next(a for a in atoms if a['id']=='image')
            caption=next(a for a in atoms if a['id']=='caption')
            caption['group']=image['group']
            label=dict(caption,id='label',content='b)',length=2,bbox=[.12,.17,.15,.20])
            atoms.insert(atoms.index(image),label)
            index=SourceIndex(dict(base.source,source_pdf=str(source),atoms=atoms))
            before=deepcopy(index.source)
            row,=formula_flow_rows(index,pages=[1,2])
            self.assertEqual(row['following'],'last')
            self.assertEqual(index.source,before)
            for field,value in [('content','c)'),('content','A real caption.'),
                                ('bbox',[.12,.32,.15,.35]),('role','text')]:
                bad=SourceIndex(deepcopy(index.source))
                bad.atoms[bad.ids['label']][field]=value
                self.assertEqual(formula_flow_rows(bad,pages=[1,2]),[],(field,value))
            for outlined in (True,False):
                path=root/f'outlined-{outlined}.pdf'
                with pymupdf.open(source) as pdf:
                    pdf[1].add_redact_annot(pymupdf.Rect(59,118,76,140))
                    pdf[1].apply_redactions()
                    if outlined:
                        for box in [(61,122,65,133),(68,121,71,135)]:
                            pdf[1].draw_rect(pymupdf.Rect(box),fill=(0,0,0),color=None)
                    pdf.save(path)
                other=SourceIndex(dict(index.source,source_pdf=str(path)))
                self.assertEqual(len(formula_flow_rows(other,pages=[1,2])),int(outlined))

    def index(self,root,paired=False,defect=None):
        path=root/'source.pdf';image=root/'figure.png'
        with pymupdf.open() as pdf:
            first=pdf.new_page(width=500,height=700)
            first.insert_text((40,580),'Define the following function.' if defect=='colon' else 'Define the following function:',fontsize=10)
            if paired:first.insert_text((100,615),'f = z + 1',fontsize=10)
            second=pdf.new_page(width=500,height=700)
            second.draw_rect(pymupdf.Rect(75,120,375,185))
            second.insert_text((75,210),'Figure 1. A separate illustration.',fontsize=10)
            second.insert_text((40,245),'however' if defect=='connector' else 'and',fontsize=10)
            second.insert_text((100,280),'g = z - 1',fontsize=10)
            if defect=='later_display':second.insert_text((100,330),'r = z + 2',fontsize=10)
            pdf.save(path);second.get_pixmap(clip=pymupdf.Rect(75,120,375,185)).save(image)
        def atom(key,page,kind,role,text,box):
            return dict(id=key,group=key,page=page,kind=kind,role=role,block_type=role,
                        content=text,length=max(1,len(text)),bbox=box,extraction_method='native')
        atoms=[atom('intro',0,'text','text','定义以下函数：',[.08,.81,.8,.84])]
        if paired:atoms.append(atom('first',0,'display_math','equation','f=z+1',[.2,.86,.8,.9]))
        atoms.extend([atom('footer',0,'text','footer','Original footer',[.1,.94,.8,.96]),
                      atom('header',1,'text','header','Original header',[.1,.05,.8,.07]),
                      dict(atom('image',1,'image','image','',[.15,.17,.75,.27]),asset=str(image)),
                      atom('caption',1,'text','image_caption','图1 独立插图。',[.15,.29,.8,.31])])
        if paired:atoms.append(atom('and',1,'text','text','和',[.08,.34,.13,.36]))
        atoms.append(atom('last',1,'display_math','equation','g=z-1',[.2,.38,.8,.43]))
        if defect=='later_display':atoms.append(atom('extra',1,'display_math','equation','r=z+2',[.2,.45,.8,.49]))
        if defect=='unknown':atoms.insert(-1,atom('unknown',1,'text','aside_text','Unassigned note',[.8,.33,.95,.36]))
        if defect=='late':atoms[4 if paired else 3]['bbox']=[.15,.52,.75,.62]
        return SourceIndex(dict(source_pdf=str(path),source_page_count=2,atoms=atoms))

    def test_direct_display_and_paired_definitions_keep_source_unchanged(self):
        for paired in (False,True):
            with self.subTest(paired=paired),TemporaryDirectory() as name:
                index=self.index(Path(name),paired);before=deepcopy(index.source)
                rows=formula_flow_rows(index,pages=[1,2]);self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]['prefix_atoms'],['intro','first'] if paired else ['intro'])
                self.assertEqual(rows[0]['following'],'and' if paired else 'last')
                self.assertEqual(rows[0]['figures'],['image']);self.assertEqual(index.source,before)

    def test_unknown_content_source_punctuation_scope_edits_and_structure_abstain(self):
        for defect in ('unknown','colon','connector','late','scope','edit','barrier','occupied'):
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.index(Path(name),True,defect)
                rows=formula_flow_rows(index,pages=[1] if defect=='scope' else [1,2],
                    changed=['intro'] if defect=='edit' else [],
                    registry=[dict(lo=0,hi=index.prefix[1],kind='theorem')] if defect=='barrier' else [],
                    occupied=[dict(lo=index.prefix[-2],hi=index.prefix[-1])] if defect=='occupied' else [])
                self.assertEqual(rows,[])
        with TemporaryDirectory() as name:self.assertEqual(formula_flow_rows(self.index(Path(name))),[])

    def test_long_caption_below_top_figure_keeps_its_introduction_with_display(self):
        with TemporaryDirectory() as name:
            index=self.index(Path(name))
            caption=index.atoms[index.ids['caption']]
            display=index.atoms[index.ids['last']]
            caption['bbox']=[.15,.29,.8,.55]
            display['bbox']=[.2,.60,.8,.64]
            before=deepcopy(index.source)
            row,=formula_flow_rows(index,pages=[1,2])
            self.assertEqual(row['prefix_atoms'],['intro'])
            self.assertEqual(row['following'],'last')
            self.assertEqual(index.source,before)
            # A tall image, a lower caption or a distant display still abstains.
            for defect in ('image','caption','gap'):
                bad=SourceIndex(deepcopy(index.source))
                if defect=='image':bad.atoms[bad.ids['image']]['bbox'][3]=.55
                if defect=='caption':bad.atoms[bad.ids['caption']]['bbox'][3]=.66
                if defect=='gap':bad.atoms[bad.ids['last']]['bbox']=[.2,.72,.8,.76]
                self.assertEqual(formula_flow_rows(bad,pages=[1,2]),[],defect)

    def test_real_pdf_moves_prefix_once_and_keeps_both_displays_on_one_page(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.index(root,True,'later_display');project=root/'latex'
            exclusions=[dict(lo=index.prefix[n],hi=index.prefix[n+1],reason='source_marginal')
                        for n,a in enumerate(index.atoms) if a['role'] in {'header','footer'}]
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=exclusions,
                bold_spans=[dict(start=index.address(0),end=index.address(2,True))],
                reviewed_formula_flow_pages=[1,2]),[],[],dict(title='Formula flow',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            chapter=next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\noindent Padding\\par\\vspace*{\\dimexpr\\textheight-5\\baselineskip\\relax}\n'+chapter.read_text())
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(len([r for r in audit['source_order_layout'] if r['method']=='reviewed_formula_unit_after_figure']),1)
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('定义以下函数'),1)
                self.assertEqual({names['source-'+key]['page'] for key in ['intro','first','and','last']},
                                 {names['source-intro']['page']})
                self.assertLessEqual(names['source-image']['page'],names['source-intro']['page'])
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                if names['source-image']['page']==names['source-intro']['page']:
                    page=pdf[names['source-intro']['page']]
                    self.assertLess(page.search_for('独立插图')[0].y1,page.search_for('定义以下函数')[0].y0)
                page=pdf[names['source-intro']['page']]
                def traces(box):
                    return [t for t in page.get_texttrace() if any(box.contains(((c[3][0]+c[3][2])/2,(c[3][1]+c[3][3])/2)) for c in t['chars'])]
                self.assertTrue(any(t['flags']&16 or t['type']==1 for t in traces(page.search_for('定义')[0])))
                self.assertTrue(all(not t['flags']&16 and t['type']==0 for t in traces(page.search_for('以下函数')[0])))
