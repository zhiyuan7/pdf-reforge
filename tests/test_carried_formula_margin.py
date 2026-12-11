from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.formula_flow import formula_flow_rows
from book_pipeline.publishing.native_margin_notes import observed_note_colors
from book_pipeline.publishing.latex import write_project
from tests import test_formula_flow as fixtures


class CarriedFormulaMarginTests(unittest.TestCase):
    def test_existing_native_palette_still_collects_live_evidence_for_carried_note(self):
        with TemporaryDirectory() as name:
            index,owner=self.source(Path(name),leading=True)
            owner.pop('note_ink_evidence')
            owner.update(page=1,main_bbox=index.atoms[index.ids['intro']]['bbox'],
                         note_colors=[[.2,.45,.6]])
            before=deepcopy(owner)
            enriched,=observed_note_colors(index,[owner])
            self.assertEqual(owner,before)
            self.assertEqual(enriched['note_colors'],before['note_colors'])
            ink,=enriched['note_ink_evidence']
            self.assertEqual(ink['range'],owner['note_ranges'][0])
            self.assertLess(ink['max_font_size'],.9*ink['body_font_size'])
            row,=formula_flow_rows(index,pages=[1,2],owned_notes=[enriched],occupied=[enriched])
            self.assertEqual(row['carried_margin_owner'],owner['main_range'])
            owner['note_colors']=[[.7,.1,.2]]
            conflict,=observed_note_colors(index,[owner])
            self.assertNotIn('note_ink_evidence',conflict)
            self.assertEqual(conflict['note_colors'],owner['note_colors'])
            self.assertEqual(formula_flow_rows(index,pages=[1,2],owned_notes=[conflict],occupied=[conflict]),[])

    def source(self, root, leading=False):
        base=fixtures.FormulaFlowTests().index(root)
        base.atoms[0]['content']='根据完整定义及其数据分布，我们定义以下函数：'
        base.atoms[0]['length']=len(base.atoms[0]['content'])
        path=root/'noted.pdf'
        with pymupdf.open(base.source['source_pdf']) as pdf:
            pdf[0].insert_text((420,580),'Appendix B.1',fontsize=8,color=(.2,.45,.6))
            pdf.save(path)
        note=dict(base.atoms[0],id='note',group='note',role='aside_text',
            block_type='aside_text',content='附录B.1',length=len('附录B.1'),
            bbox=[.84,.81,.99,.84],extraction_method='ocr')
        first=[note,base.atoms[0]] if leading else [base.atoms[0],note]
        index=SourceIndex(dict(base.source,source_pdf=str(path),atoms=[*first,*base.atoms[1:]]))
        main=index.prefix[index.ids['intro']:index.ids['intro']+2]
        aside=index.prefix[index.ids['note']:index.ids['note']+2]
        owner=dict(method='explicit_geometric_side_note',lo=main[0],hi=main[1],
            main_range=main,main_ranges=[main],
            note_ranges=[aside],note_ink_evidence=[dict(
                method='native_owned_note_ink',range=aside,
                max_font_size=8,body_font_size=10,color=[.2,.45,.6])])
        return index,owner

    def test_leading_margin_column_moves_only_with_its_complete_proved_owner(self):
        with TemporaryDirectory() as name:
            index,owner=self.source(Path(name),leading=True)
            before=deepcopy(index.source)
            row,=formula_flow_rows(index,pages=[1,2],owned_notes=[owner],occupied=[owner])
            self.assertEqual(row['carried_margin_owner'],owner['main_range'])
            self.assertEqual(index.source,before)
            for kwargs in [dict(changed=['note']),dict(exclusions=[dict(lo=0,hi=index.prefix[1])]),
                           dict(registry=[dict(lo=0,hi=index.prefix[1],kind='section')])]:
                self.assertEqual(formula_flow_rows(index,pages=[1,2],owned_notes=[owner],
                    occupied=[owner],**kwargs),[])
            for key,value in [('note_ink_evidence',[]),('note_ranges',[[0,index.prefix[1]-1]])]:
                bad=deepcopy(owner);bad[key]=value
                self.assertEqual(formula_flow_rows(index,pages=[1,2],owned_notes=[bad],occupied=[bad]),[])

    def test_complete_carried_note_and_bounded_display_move_together(self):
        with TemporaryDirectory() as name:
            index,owner=self.source(Path(name));before=deepcopy(index.source)
            row,=formula_flow_rows(index,pages=[1,2],owned_notes=[owner],occupied=[owner])
            self.assertEqual(row['carried_margin_owner'],owner['main_range'])
            self.assertEqual(row['independent_margin_notes'],[])
            self.assertEqual(index.source,before)

    def test_partial_edited_unproved_or_complex_container_abstains(self):
        for defect in ['partial','edit','ink','color','following','multiple','unknown']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index,owner=self.source(Path(name));changed=[]
                if defect=='partial':owner['note_ranges'][0][1]-=1
                if defect=='edit':changed=['note']
                if defect=='ink':owner['note_ink_evidence']=[]
                if defect=='color':owner['note_ink_evidence'][0]['color']=[0,0,0]
                if defect=='following':owner['following_range']=[1,2]
                if defect=='multiple':owner['main_ranges'].append([1,2])
                if defect=='unknown':index.atoms[1]['role']='text'
                self.assertEqual(formula_flow_rows(index,pages=[1,2],owned_notes=[owner],
                    occupied=[owner],changed=changed),[])

    def test_final_pdf_keeps_intro_note_and_display_once_after_caption(self):
        with TemporaryDirectory() as name:
            root=Path(name);index,_=self.source(root,leading=True);project=root/'latex'
            exclusions=[dict(lo=index.prefix[n],hi=index.prefix[n+1],reason='source_marginal')
                for n,a in enumerate(index.atoms) if a['role'] in {'header','footer'}]
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=exclusions,
                bold_spans=[],reviewed_formula_flow_pages=[1,2]),[],[],
                dict(title='带旁注的公式引导段',author=''),{**load_config(),'float_assets':True},
                project,sample_mode=True)
            row,=[r for r in audit['source_order_layout'] if r.get('carried_margin_owner')]
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                self.assertEqual(len({names['source-'+k]['page'] for k in ['intro','note','last']}),1)
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('定义以下函数'),1)
                self.assertEqual(text.count('附录B.1'),1)
                self.assertLessEqual(names['source-caption']['page'],names['source-intro']['page'])


if __name__=='__main__':unittest.main()
