"""A source-proven rearrangement clause must stay with both relations."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.formula_flow import formula_flow_rows
from book_pipeline.publishing.latex import write_project
from tests import test_bottom_connector_formula_flow as fixtures


class RelativeClauseFormulaFlowTests(unittest.TestCase):
    def source(self, root, clause='which we can rearrange to get:'):
        fixture=fixtures.BottomConnectorFormulaFlowTests()
        base=fixture.source(root)
        path=root/'relative-clause.pdf'
        with pymupdf.open(base.source['source_pdf']) as pdf:
            pdf[0].add_redact_annot(pymupdf.Rect(35,590,400,615))
            pdf[0].apply_redactions()
            pdf[0].insert_text((40,605),clause,fontsize=10)
            pdf.save(path)
        atoms=deepcopy(base.atoms)
        a=next(a for a in atoms if a['id']=='and')
        a.update(content='将其整理，可得：',length=len('将其整理，可得：'),bbox=[.08,.85,.48,.87])
        first=next(a for a in atoms if a['id']=='first')
        first['bbox']=[.2,.81,.8,.83]
        # Only the relative clause is near the foot. The full derivation starts
        # higher, so treating it as a standalone prefix loses its first relation.
        return SourceIndex(dict(base.source,source_pdf=str(path),atoms=atoms))

    def test_native_relative_clause_moves_both_displays_without_source_changes(self):
        for clause in ['which we can rearrange to get:', 'which gives the equivalent expression:']:
            with self.subTest(clause=clause),TemporaryDirectory() as name:
                index=self.source(Path(name),clause);before=deepcopy(index.source)
                row,=formula_flow_rows(index,pages=[1,2],
                    exclusions=fixtures.BottomConnectorFormulaFlowTests().exclusions(index))
                self.assertEqual(row['prefix_atoms'],['intro','first','and'])
                self.assertEqual(row['following'],'last')
                self.assertEqual(index.source,before)

    def test_unknown_text_missing_ink_geometry_and_conflicts_do_not_move_pair(self):
        clauses=['Another relation:', 'which we can rearrange to get.',
                 'which is separate. Define a new expression:',
                 'Which gives another relation:', '']
        for clause in clauses:
            with self.subTest(clause=clause),TemporaryDirectory() as name:
                index=self.source(Path(name),clause)
                rows=formula_flow_rows(index,pages=[1,2],
                    exclusions=fixtures.BottomConnectorFormulaFlowTests().exclusions(index))
                self.assertFalse(any('first' in r['prefix_atoms'] for r in rows))
        for defect in ['wide','tall','indented','gap','translation_colon','scope','edit','owner']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.source(Path(name));a=index.atoms[index.ids['and']]
                if defect=='wide':a['bbox'][2]=.75
                if defect=='tall':a['bbox'][3]=.9
                if defect=='indented':a['bbox'][0]=.12
                if defect=='gap':index.atoms[index.ids['first']]['bbox'][3]=.8
                if defect=='translation_colon':a['content']='将其整理可得。'
                n=index.ids['and']
                rows=formula_flow_rows(index,pages=[1] if defect=='scope' else [1,2],
                    exclusions=fixtures.BottomConnectorFormulaFlowTests().exclusions(index),
                    changed=['first'] if defect=='edit' else [],
                    occupied=[dict(lo=index.prefix[n],hi=index.prefix[n+1])] if defect=='owner' else [])
                self.assertFalse(any('first' in r['prefix_atoms'] for r in rows))

    def test_actual_pdf_keeps_heading_and_complete_derivation_after_figure(self):
        with TemporaryDirectory() as name:
            root=Path(name);base=self.source(root)
            heading=dict(base.atoms[0],id='heading',group='heading',role='paragraph_title',
                block_type='paragraph_title',content='4.2.1 等价变形',length=len('4.2.1 等价变形'),
                bbox=[.08,.64,.8,.67])
            index=SourceIndex(dict(base.source,atoms=[heading,*base.atoms]))
            registry=[dict(kind='section',lo=0,hi=index.prefix[1],anchor='derivation',
                label=heading['content'],heading_level=3,number='4.2.1')]
            audit=write_project(index,dict(corrections=[],joins=[],
                exclusions=fixtures.BottomConnectorFormulaFlowTests().exclusions(index),
                bold_spans=[],reviewed_formula_flow_pages=[1,2]),registry,[],
                dict(title='等价变形分页',author=''),{**load_config(),'float_assets':True},
                root/'latex',sample_mode=True)
            row,=[r for r in audit['source_order_layout'] if r['method']=='reviewed_formula_unit_after_figure']
            self.assertEqual(row['preceding_heading'],'derivation')
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names()
                def point(key):
                    v=names['source-'+key]
                    return v['page'],(pymupdf.Point(v['to'])*pdf[v['page']].transformation_matrix).y
                keys=['heading','intro','first','and','last']
                self.assertEqual(len({point(k)[0] for k in keys}),1)
                self.assertLess(point('second-caption'),point('heading'))
                for a,b in zip(keys,keys[1:]):self.assertLessEqual(point(a),point(b))
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('将其整理'),1)
                self.assertEqual(text.count('定义以下函数'),1)


if __name__=='__main__':unittest.main()
