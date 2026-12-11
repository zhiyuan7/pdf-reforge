from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.formula_flow import captured_continued_formula_rows
from book_pipeline.publishing.latex import write_project
from tests import test_cross_figure_prose as fixtures


class PartitionedContinuationNoteTests(TestCase):
    def source(self, root):
        base=fixtures.CrossFigureProseTests().source(root);path=root/'noted.pdf'
        right_text='interpretation gives the following:'
        with pymupdf.open(base.source['source_pdf']) as pdf:
            pdf[0].insert_text((40,100),'An earlier independent paragraph.',fontsize=10)
            pdf[0].insert_text((440,100),'Appendix A',fontsize=7,color=(.2,.4,.6))
            pdf[0].insert_text((440,530),'Problem 3.2',fontsize=7,color=(.2,.4,.6))
            pdf[2].add_redact_annot(pymupdf.Rect(0,240,500,280));pdf[2].apply_redactions()
            pdf[2].insert_text((40,260),right_text,fontsize=10)
            pdf.save(path)
        atoms=deepcopy(base.atoms)
        prior=dict(atoms[0],id='prior',group='prior',content='先前的独立段落。',length=9,
                   bbox=[.08,.126,.7,.147])
        atoms[0].update(content='我们将其理解为一个',length=10)
        atoms[3].update(content='解释，其完整目标为：',length=10)
        note=dict(atoms[0],id='note',group='note',role='page_footnote',block_type='page_footnote',
                  content='Appendix A\nProblem 3.2',length=22,bbox=[.88,.12,.99,.77])
        note['length']=len(note['content'])
        display=dict(atoms[3],id='display',group='display',kind='display_math',role='equation',
                     block_type='equation',content=r'q=k+1\tag{3.1}',length=15,bbox=[.2,.40,.6,.45])
        display['length']=len(display['content'])
        ordered=[prior,atoms[0],note,*atoms[1:4],display,atoms[4]]
        for atom in ordered:atom['length']=max(1,len(atom['content']))
        index=SourceIndex(dict(base.source,source_pdf=str(path),atoms=ordered))
        cut=len('Appendix A\n');note_lo=index.prefix[2]
        owners=[]
        for n,span in [(0,[note_lo,note_lo+cut]),(1,[note_lo+cut,index.prefix[3]])]:
            owners.append(dict(method='explicit_geometric_side_note',lo=index.prefix[n],hi=index.prefix[n+1],
                main_range=index.prefix[n:n+2],main_ranges=[index.prefix[n:n+2]],note_ranges=[span],
                note_colors=[(.2,.4,.6)],note_top_fractions=[0.],page=1,
                main_left=True,widths=[.8,.15],main_bbox=index.atoms[n]['bbox'],note_bbox=note['bbox'],targets=[]))
        return index,owners

    def test_only_complete_known_partitions_allow_continuation(self):
        with TemporaryDirectory() as name:
            index,owners=self.source(Path(name));before=deepcopy(index.source)
            row,=cross_figure_prose(index,pages=[1,2,3],owned_notes=owners,occupied=owners)
            self.assertEqual(row['side_note_owner_range'],owners[1]['main_range'])
            self.assertTrue(row['continuation_last_line'].endswith(':'))
            for defect in ['gap','unknown_owner','missing_partition','changed_note']:
                bad=deepcopy(owners);changed=[]
                if defect=='gap':bad[1]['note_ranges'][0][0]+=1
                if defect=='unknown_owner':bad[0]['method']='unverified'
                if defect=='missing_partition':bad=bad[1:]
                if defect=='changed_note':changed=['note']
                self.assertEqual(cross_figure_prose(index,pages=[1,2,3],owned_notes=bad,
                    occupied=bad,changed=changed),[])
            self.assertEqual(index.source,before)

    def test_captured_formula_unit_requires_complete_owner_and_review_scope(self):
        with TemporaryDirectory() as name:
            index,owners=self.source(Path(name));before=deepcopy(index.source)
            rows=cross_figure_prose(index,pages=[1,2,3],owned_notes=owners,occupied=owners)
            flow,=captured_continued_formula_rows(index,rows,owners,occupied=owners,pages=[1,3])
            self.assertEqual(flow['render_at'],index.prefix[5])
            self.assertEqual(flow['following_range'],index.prefix[6:8])
            for changed in ['left','right','note','display','figure']:
                self.assertEqual(captured_continued_formula_rows(index,rows,owners,
                    occupied=owners,changed=[changed],pages=[1,3]),[])
            self.assertEqual(captured_continued_formula_rows(index,rows,owners,pages=[1]),[])
            self.assertEqual(captured_continued_formula_rows(index,rows,owners,
                exclusions=[dict(lo=index.prefix[6],hi=index.prefix[7])],pages=[1,3]),[])
            for key in ['table','following_range','prose_prefix_range']:
                bad=deepcopy(owners);bad[1][key]=[1,2]
                self.assertEqual(captured_continued_formula_rows(index,rows,bad,pages=[1,3]),[])
            self.assertEqual(index.source,before)

    def test_pdf_keeps_full_paragraph_note_and_display_after_figure(self):
        with TemporaryDirectory() as name:
            root=Path(name);index,owners=self.source(root);before=deepcopy(index.source)
            project=root/'latex'
            with patch('book_pipeline.publishing.side_notes.explicit_side_note_rows',return_value=deepcopy(owners)):
                audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                    reviewed_cross_figure_pages=[1,2,3],reviewed_captured_continuation_display_pages=[1,3]),
                    [],[],dict(title='跨页旁注与公式',author=''),{**load_config(),'float_assets':True},
                    project,sample_mode=True)
            self.assertTrue(audit['coverage_complete']);self.assertEqual(audit['issues'],[])
            self.assertEqual(len([r for r in audit['source_order_layout'] if r['method']==
                'reviewed_captured_continuation_with_display_after_figures']),1)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                positions={k:(names['source-'+k]['page'],
                    (pymupdf.Point(names['source-'+k]['to'])*pdf[names['source-'+k]['page']].transformation_matrix).y)
                    for k in ['figure','caption','left','right','display']}
                self.assertLess(positions['caption'],positions['left'])
                self.assertEqual(len({positions[k][0] for k in ['left','right','display']}),1)
                self.assertLessEqual(positions['left'],positions['right']);self.assertLess(positions['right'],positions['display'])
                page=pdf[positions['left'][0]]
                self.assertAlmostEqual(page.search_for('一个')[0].y0,page.search_for('解释')[0].y0,delta=1)
                self.assertTrue(page.search_for('Problem 3.2'))
                text=''.join(p.get_text() for p in pdf)
                for value in ['我们将其理解为一个','解释，其完整目标为：','Problem 3.2','Appendix A']:
                    self.assertEqual(text.count(value),1)
            self.assertEqual(index.source,before)
