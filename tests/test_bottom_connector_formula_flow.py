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
from tests import test_formula_flow as fixtures


class BottomConnectorFormulaFlowTests(unittest.TestCase):
    def source(self, root, connector='and'):
        base=fixtures.FormulaFlowTests().index(root, True)
        path=root/'bottom-connector.pdf'
        with pymupdf.open(base.source['source_pdf']) as pdf:
            page=pdf[0]
            page.add_redact_annot(page.rect);page.apply_redactions()
            page.insert_text((40,490),'Define the following function:',fontsize=10)
            page.insert_text((100,550),'f = z + 1',fontsize=10)
            page.insert_text((40,605),connector,fontsize=10)
            pdf.save(path)
        atoms=deepcopy(base.atoms)
        by_id={a['id']:a for a in atoms}
        by_id['intro']['bbox']=[.08,.68,.8,.71]
        by_id['first']['bbox']=[.2,.77,.8,.8]
        by_id['and'].update(page=0,bbox=[.08,.85,.13,.88])
        by_id['header'].update(role='paragraph_title',block_type='paragraph_title')
        # Two figures occupy more than half of the continuation page.
        image=dict(by_id['image'],id='second-image',group='second-image',bbox=[.15,.44,.6,.55])
        caption=dict(by_id['caption'],id='second-caption',group='second-caption',bbox=[.62,.44,.9,.5])
        by_id['last']['bbox']=[.2,.62,.8,.66]
        order=['intro','first','and','footer','header','image','caption']
        atoms=[by_id[key] for key in order]+[image,caption,by_id['last']]
        return SourceIndex(dict(base.source,source_pdf=str(path),atoms=atoms))

    def exclusions(self, index):
        return [dict(lo=index.prefix[n],hi=index.prefix[n+1],reason='source_marginal',
                     **({'method':'native_repeated_ruled_running_header'} if a['id']=='header' else {}))
                for n,a in enumerate(index.atoms) if a['id'] in {'header','footer'}]

    def test_native_bottom_connector_and_proven_header_keep_complete_definition(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name));before=deepcopy(index.source)
            row,=formula_flow_rows(index,exclusions=self.exclusions(index),pages=[1,2])
            self.assertEqual(row['prefix_atoms'],['intro','first','and'])
            self.assertEqual(row['following'],'last')
            self.assertEqual(row['figures'],['image','second-image'])
            self.assertEqual(index.source,before)

    def test_native_evidence_unknown_obstacles_edits_and_owners_block_movement(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root)
            exclusions=self.exclusions(index)
            for atom in index.atoms:
                with self.subTest(edited=atom['id']):
                    self.assertEqual(formula_flow_rows(index,exclusions=exclusions,
                        changed=[atom['id']],pages=[1,2]),[])
            for atom in ['intro','first','and','last']:
                n=index.ids[atom]
                self.assertEqual(formula_flow_rows(index,exclusions=exclusions,
                    occupied=[dict(lo=index.prefix[n],hi=index.prefix[n+1])],pages=[1,2]),[])
            self.assertEqual(formula_flow_rows(index,exclusions=exclusions,pages=[1]),[])
            self.assertEqual(formula_flow_rows(index,exclusions=[dict(r,method='generic')
                for r in exclusions],pages=[1,2]),[])
            # A nearby real paragraph must remain an obstacle even if excluded
            # generically; only the proved running header may be passed.
            extra=dict(index.atoms[0],id='body',group='body',page=1,bbox=[.1,.56,.8,.6])
            blocked=SourceIndex(dict(index.source,atoms=[*index.atoms[:-1],extra,index.atoms[-1]]))
            self.assertEqual(formula_flow_rows(blocked,exclusions=self.exclusions(blocked),pages=[1,2]),[])
        with TemporaryDirectory() as name:
            index=self.source(Path(name),'however')
            self.assertEqual(formula_flow_rows(index,exclusions=self.exclusions(index),pages=[1,2]),[])

    def test_pdf_carries_minor_heading_and_complete_definition_once_after_figures(self):
        with TemporaryDirectory() as name:
            root=Path(name);base=self.source(root)
            heading=dict(base.atoms[0],id='heading',group='heading',role='paragraph_title',
                block_type='paragraph_title',content='4.2.1 定义',length=len('4.2.1 定义'),
                bbox=[.08,.64,.8,.67])
            index=SourceIndex(dict(base.source,atoms=[heading,*base.atoms]))
            registry=[dict(kind='section',lo=0,hi=index.prefix[1],anchor='definition',
                label=heading['content'],heading_level=3,number='4.2.1')]
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=self.exclusions(index),
                bold_spans=[],reviewed_formula_flow_pages=[1,2]),registry,[],
                dict(title='定义链分页',author=''),{**load_config(),'float_assets':True},
                project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            row,=[r for r in audit['source_order_layout'] if r['method']=='reviewed_formula_unit_after_figure']
            self.assertEqual(row['preceding_heading'],'definition')
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                keys=['heading','intro','first','and','last']
                self.assertEqual(len({names['source-'+k]['page'] for k in keys}),1)
                def position(key):
                    loc=names['source-'+key];p=pdf[loc['page']]
                    return loc['page'],(pymupdf.Point(loc['to'])*p.transformation_matrix).y
                self.assertLess(position('second-caption'),position('heading'))
                for left,right in zip(keys,keys[1:]):self.assertLessEqual(position(left),position(right))
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('定义以下函数'),1)


if __name__=='__main__':unittest.main()
