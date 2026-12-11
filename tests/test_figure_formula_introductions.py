from collections import defaultdict
from copy import deepcopy
import unittest
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import Renderer


def atom(key, text, kind='text', page=1, role='text', group=None):
    return dict(id=key,group=group or key,page=page,kind=kind,role=role,
                block_type=role,content=text,length=max(1,len(text)),bbox=[.2,.17,.84,.2])


class FigureFormulaIntroductionTests(unittest.TestCase):
    def renderer(self, defect='none'):
        atoms=[atom('image','','image',0,'image_body'),
               atom('caption','Figure 1',page=0,role='image_caption'),
               atom('footer','Copyright',page=0,role='footer'),
               atom('note','Appendix 2',role='aside_text'),
               atom('header','Chapter 1',role='header'),
               atom('intro','To compute '),atom('inline','q(z|x)','math',group='intro'),
               atom('colon',' we use:',group='intro'),
               atom('formula','q=a/b','display_math',role='equation')]
        if defect=='no_colon':atoms[7]['content']=' we use a formula.'
        if defect=='heading':atoms[5]['role']=atoms[5]['block_type']='paragraph_title'
        if defect=='different_page':atoms[-1]['page']=2
        if defect=='late':atoms[5]['bbox']=[.2,.6,.84,.65]
        if defect=='unknown':atoms.insert(5,atom('unknown','Unassigned prose'))
        if defect=='two_paragraphs':atoms[7]['group']='other'
        if defect=='missing_box':atoms[5]['bbox']=None
        if defect=='same_page':
            for a in atoms[3:]:a['page']=0
        index=SourceIndex(dict(atoms=atoms));r=Renderer.__new__(Renderer)
        r.index=index;r.registry=[];r.corrections=defaultdict(list);r.refs=defaultdict(list)
        def span(key):
            i=index.ids[key];return dict(lo=index.prefix[i],hi=index.prefix[i+1])
        r.decisions=dict(exclusions=[span(k) for k in ['footer','header']])
        r.source_order_layout=[dict(method='explicit_geometric_side_note',
            note_ranges=[list(span('note').values())])]
        if defect=='unowned_note':r.source_order_layout=[]
        if defect=='edited':r.corrections['inline']=[{}]
        if defect=='semantic':r.registry=[dict(lo=span('intro')['lo'],hi=span('colon')['hi'])]
        if defect=='recovery':atoms[5]['recovery_issue']='uncertain'
        return r,index.prefix[2]

    def test_drains_complete_figure_before_cross_page_formula_unit(self):
        r,hi=self.renderer();before=deepcopy(r.index.source)
        self.assertEqual(r.figure_display_barrier(0,hi),'\\FloatBarrier\n')
        row=r.source_order_layout[-1]
        self.assertEqual(row['method'],'source_figure_before_formula_introduction')
        self.assertEqual((row['introduction'],row['following']),('intro','formula'))
        self.assertEqual(r.index.source,before)

    def test_abstains_for_unknown_content_structure_and_edits(self):
        for defect in ['no_colon','heading','different_page','late','unknown','two_paragraphs',
                       'missing_box','same_page','unowned_note','edited','semantic','recovery']:
            with self.subTest(defect=defect):
                r,hi=self.renderer(defect)
                self.assertEqual(r.figure_display_barrier(0,hi),'')

    def test_immediate_display_keeps_existing_barrier(self):
        r,_=self.renderer();atoms=[r.index.atoms[0],dict(r.index.atoms[-1],page=0)]
        r.index=SourceIndex(dict(atoms=atoms))
        self.assertEqual(r.figure_display_barrier(0,r.index.prefix[1]),'\\FloatBarrier\n')
        self.assertEqual(r.source_order_layout[-1]['method'],'source_adjacent_figure_before_display')

    def test_excluded_printed_furniture_keeps_display_after_figure(self):
        for defect in ('none', 'not_excluded', 'partial', 'body', 'note', 'page',
                       'edited_header', 'edited_display', 'reference', 'recovery', 'semantic'):
            with self.subTest(defect=defect):
                r,_=self.renderer()
                atoms=[r.index.atoms[0],r.index.atoms[1],
                    atom('printed_header','Chapter 2',page=0,role='header'),
                    atom('printed_number','42',page=0,role='page_number'),
                    dict(r.index.atoms[-1],page=0)]
                if defect=='body':atoms[2]['role']='text'
                if defect=='note':atoms[2]['role']='aside_text'
                if defect=='page':atoms[4]['page']=1
                if defect=='recovery':atoms[4]['recovery_issue']='uncertain'
                r.index=SourceIndex(dict(atoms=atoms));before=deepcopy(r.index.source)
                r.decisions['exclusions']=[dict(lo=r.index.prefix[n],hi=r.index.prefix[n+1])
                                           for n in (2,3)]
                if defect=='not_excluded':r.decisions['exclusions'].pop(0)
                if defect=='partial':r.decisions['exclusions'][0]['lo']+=1
                if defect=='edited_header':r.corrections['printed_header']=[{}]
                if defect=='edited_display':r.corrections['formula']=[{}]
                if defect=='reference':r.refs['formula']=[{}]
                if defect=='semantic':r.registry=[dict(lo=r.index.prefix[4],hi=r.index.prefix[5])]
                result=r.figure_display_barrier(0,r.index.prefix[2])
                self.assertEqual(result,'\\FloatBarrier\n' if defect=='none' else '')
                if defect=='none':
                    self.assertEqual(r.source_order_layout[-1]['excluded_furniture'],
                                     ['printed_header','printed_number'])
                    self.assertEqual(r.source_order_layout[-1]['following'],'formula')
                self.assertEqual(r.index.source,before)

    def test_owned_note_between_introduction_and_display_preserves_order(self):
        for defect in ('none','unknown_note','edited_intro','edited_display'):
            with self.subTest(defect=defect):
                r,_=self.renderer()
                atoms=r.index.atoms
                r.index=SourceIndex(dict(atoms=[*atoms[:3],*atoms[4:-1],atoms[3],atoms[-1]]))
                def span(key):
                    n=r.index.ids[key];return dict(lo=r.index.prefix[n],hi=r.index.prefix[n+1])
                r.decisions['exclusions']=[span(k) for k in ('footer','header')]
                r.source_order_layout=([dict(method='explicit_geometric_side_note',
                    note_ranges=[list(span('note').values())])] if defect!='unknown_note' else [])
                # Renderer lookup caches can contain empty entries after an
                # earlier typography pass; they are not editorial changes.
                r.corrections['intro'];r.refs['formula']
                if defect=='edited_intro':r.corrections['intro'].append({})
                if defect=='edited_display':r.refs['formula'].append({})
                self.assertEqual(r.figure_display_barrier(0,r.index.prefix[2]),
                                 '\\FloatBarrier\n' if defect=='none' else '')
