from collections import defaultdict
from copy import deepcopy
import unittest
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import Renderer
from tests import test_figure_formula_introductions as fixtures


class ReviewedFigureOrderTests(unittest.TestCase):
    def test_empty_lookup_entries_do_not_suppress_reviewed_order(self):
        r,end=self.renderer()
        r.corrections['prose']; r.refs['prose']
        self.assertEqual(r.figure_display_barrier(0,end),'\\FloatBarrier\n')
        r.corrections['prose'].append(dict(replacement='changed'))
        self.assertEqual(r.figure_display_barrier(0,end),'')

    def renderer(self):
        atoms=[fixtures.atom('image','','image',0,'image_body'),
               fixtures.atom('caption','Figure 1',page=0,role='image_caption'),
               fixtures.atom('prose','A complete explanation follows.',page=0)]
        atoms[0]['bbox']=[.15,.17,.78,.4];atoms[1]['bbox']=[.2,.42,.73,.48]
        atoms[2]['bbox']=[.15,.52,.78,.6]
        r=Renderer.__new__(Renderer);r.index=SourceIndex(dict(atoms=atoms));r.registry=[]
        r.corrections=defaultdict(list);r.refs=defaultdict(list);r.source_order_layout=[]
        r.decisions=dict(exclusions=[],reviewed_figure_order_pages=[1])
        return r,r.index.prefix[2]

    def test_complete_reviewed_figure_precedes_its_separate_source_paragraph(self):
        r,end=self.renderer();before=deepcopy(r.index.source)
        self.assertEqual(r.figure_display_barrier(0,end),'\\FloatBarrier\n')
        self.assertEqual(r.source_order_layout[-1]['method'],'reviewed_source_figure_before_prose')
        self.assertEqual(r.source_order_layout[-1]['following'],'prose')
        self.assertEqual(r.index.source,before)

    def test_scope_geometry_heading_edits_and_unknown_ink_abstain(self):
        for defect in ('unreviewed','overlap','gap','page','heading','missing','edit','recovery','panel','semantic'):
            with self.subTest(defect=defect):
                r,end=self.renderer();a=r.index.atoms[2]
                if defect=='unreviewed':r.decisions['reviewed_figure_order_pages']=[]
                if defect=='overlap':a['bbox']=[.15,.45,.78,.6]
                if defect=='gap':a['bbox']=[.15,.8,.78,.85]
                if defect=='page':a['page']=1
                if defect=='heading':a['role']=a['block_type']='paragraph_title'
                if defect=='missing':r.index.atoms[0]['bbox']=None
                if defect=='edit':r.corrections['prose']=[{}]
                if defect=='recovery':a['recovery_issue']='uncertain'
                if defect=='panel':a['source_panel']='panel'
                if defect=='semantic':r.registry=[dict(lo=end,hi=r.index.prefix[-1])]
                self.assertEqual(r.reviewed_figure_prose_barrier(0,end),'')

    def test_already_recovered_continuation_stays_before_figure(self):
        r,end=self.renderer();atoms=r.index.atoms
        following=dict(atoms[2],id='next',group='next',bbox=[.15,.62,.78,.7])
        r.index=SourceIndex(dict(atoms=[*atoms,following]))
        r.source_order_layout=[dict(method='native_sentence_across_figures',moved_range=r.index.prefix[2:4])]
        self.assertEqual(r.figure_display_barrier(0,end),'\\FloatBarrier\n')
        self.assertEqual(r.source_order_layout[-1]['following'],'next')

    def next_page_renderer(self):
        r,end=self.renderer()
        r.index.atoms[0]['bbox']=[.15,.17,.78,.75]
        r.index.atoms[1]['bbox']=[.15,.78,.78,.87]
        r.index.atoms[2].update(page=1,bbox=[.15,.17,.78,.26])
        for a in r.index.atoms:a['extraction_method']='native'
        r.decisions['reviewed_figure_order_pages']=[1,2]
        r.decisions['reviewed_cross_page_figure_order_pages']=[1,2]
        return r,end

    def test_reviewed_full_page_figure_drains_before_next_page_prose(self):
        r,end=self.next_page_renderer();before=deepcopy(r.index.source)
        self.assertEqual(r.figure_display_barrier(0,end),'\\FloatBarrier\n')
        row=r.source_order_layout[-1]
        self.assertEqual(row['method'],'reviewed_source_figure_before_next_page_prose')
        self.assertEqual(row['source_pages'],[1,2])
        self.assertEqual(row['following'],'prose')
        self.assertEqual(r.index.source,before)

    def test_next_page_barrier_requires_both_reviews_native_roles_and_top_prose(self):
        for defect in ('scope','cross_page_scope','far_page','late','narrow','small_figure','figure_prose',
                       'ocr_prose','unknown_font_source','heading','edit','recovery','semantic'):
            with self.subTest(defect=defect):
                r,end=self.next_page_renderer();a=r.index.atoms[2]
                if defect=='scope':r.decisions['reviewed_figure_order_pages']=[1]
                if defect=='cross_page_scope':r.decisions['reviewed_cross_page_figure_order_pages']=[1]
                if defect=='far_page':a['page']=2
                if defect=='late':a['bbox']=[.15,.5,.78,.6]
                if defect=='narrow':a['bbox']=[.15,.17,.3,.26]
                if defect=='small_figure':
                    r.index.atoms[0]['bbox'][3]=.4;r.index.atoms[1]['bbox']=[.15,.42,.78,.48]
                if defect=='figure_prose':r.index.atoms[1]['role']='text'
                if defect=='ocr_prose':a['extraction_method']='ocr'
                if defect=='unknown_font_source':a.pop('extraction_method')
                if defect=='heading':a['role']=a['block_type']='paragraph_title'
                if defect=='edit':r.corrections['prose']=[{}]
                if defect=='recovery':a['recovery_issue']='uncertain'
                if defect=='semantic':r.registry=[dict(lo=end,hi=r.index.prefix[-1])]
                self.assertEqual(r.reviewed_figure_prose_barrier(0,end),'')

    def test_reviewed_opaque_graphic_and_caption_keep_their_ocr_bytes(self):
        r,end=self.next_page_renderer()
        for a in r.index.atoms[:2]:a['extraction_method']='ocr'
        before=deepcopy(r.index.source)
        self.assertEqual(r.reviewed_figure_prose_barrier(0,end),'\\FloatBarrier\n')
        self.assertEqual(r.index.source,before)

    def test_next_page_barrier_skips_only_excluded_page_furniture(self):
        for unknown in (False,True):
            with self.subTest(unknown=unknown):
                r,end=self.next_page_renderer();a=r.index.atoms
                footer=fixtures.atom('footer','Footer',page=0,role='footer')
                header=fixtures.atom('header','Header',page=1,role='header')
                r.index=SourceIndex(dict(atoms=[*a[:2],footer,header,a[2]]))
                r.decisions['exclusions']=[]
                for key in ('footer','header'):
                    if unknown and key=='header':continue
                    n=r.index.ids[key]
                    r.decisions['exclusions'].append(dict(lo=r.index.prefix[n],hi=r.index.prefix[n+1]))
                self.assertEqual(r.reviewed_figure_prose_barrier(0,end),
                                 '' if unknown else '\\FloatBarrier\n')


if __name__=='__main__':unittest.main()
