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
from tests import test_cross_figure_prose as fixtures


class ContinuedFormulaFlowTests(unittest.TestCase):
    def source(self, root, *, multiline=False, colon=True, continuation_lines=None):
        index = fixtures.CrossFigureProseTests().source(root)
        path = root/'continued.pdf'
        intro = 'term to produce'+(':' if colon else '.')
        proof = index.atoms[0]['content']
        line_count = continuation_lines or (2 if multiline else 1)
        with pymupdf.open(index.source['source_pdf']) as pdf:
            page = pdf[2]
            page.add_redact_annot(pymupdf.Rect(0, 240, 500, 430))
            page.apply_redactions()
            for n in range(line_count-1):
                page.insert_text((40, 260+12*n), proof.lower(), fontsize=10)
            page.insert_text((40, 260+12*(line_count-1)), intro, fontsize=10)
            for y in (400, 412):
                page.insert_text((40, y), proof, fontsize=10)
            pdf.save(path)
        right = dict(index.atoms[3], content='项，得到：', length=5,
            bbox=[.08, 249.25/700,
                  (40+pymupdf.get_text_length(proof.lower() if line_count>1 else intro,fontsize=10))/500,
                  (263+12*(line_count-1))/700])
        display = dict(id='display', group='display', page=2, kind='display_math',
            role='equation', block_type='equation', content=r'q=k+1\tag{2.3}', length=15,
            bbox=[.2,.52,.6,.55], extraction_method='native')
        column = dict(index.atoms[-1], content=proof+' '+proof, length=2*len(proof)+1,
            bbox=[.08,389.25/700,(40+pymupdf.get_text_length(proof,fontsize=10))/500,415/700])
        left = dict(index.atoms[0], content='在更新中加入一个额外的', length=11)
        return SourceIndex(dict(index.source, source_pdf=str(path),
            atoms=[left, *index.atoms[1:3], right, display, column]))

    def test_short_multiline_continuation_uses_native_last_line_to_keep_display(self):
        for colon in (True, False):
            with self.subTest(colon=colon), TemporaryDirectory() as name:
                index = self.source(Path(name), multiline=True, colon=colon)
                before = deepcopy(index.source)
                rows = cross_figure_prose(index, pages=[1, 2, 3])
                self.assertEqual(len(rows), 1)
                self.assertFalse(rows[0]['source_boundary'][1].endswith(':'))
                self.assertEqual(rows[0]['continuation_last_line'].endswith(':'), colon)
                flows = continued_formula_flow_rows(index, rows, pages=[1, 2, 3])
                self.assertEqual(len(flows), int(colon))
                if flows:
                    self.assertEqual(flows[0]['continuation_join'], ['left', 'right'])
                    self.assertEqual(flows[0]['keep_end'], index.prefix[5])
                self.assertEqual(index.source, before)

    def test_split_introduction_keeps_source_and_abstains_at_owners_or_edits(self):
        with TemporaryDirectory() as name:
            index=self.source(Path(name)); before=deepcopy(index.source)
            rows=cross_figure_prose(index,pages=[1,2,3])
            self.assertEqual(len(rows),1)
            flow,=continued_formula_flow_rows(index,rows,pages=[1,2,3])
            self.assertEqual(flow['prefix_atoms'],['left'])
            self.assertEqual(flow['continuation_join'],['left','right'])
            self.assertEqual(flow['keep_end'],index.prefix[5])
            for changed in ['left','right','figure','display']:
                self.assertEqual(continued_formula_flow_rows(index,rows,
                    pages=[1,2,3],changed=[changed]),[])
            for span in [(0,index.prefix[1]),(index.prefix[3],index.prefix[5])]:
                self.assertEqual(continued_formula_flow_rows(index,rows,pages=[1,2,3],
                    occupied=[dict(zip(('lo','hi'),span))]),[])
            self.assertEqual(continued_formula_flow_rows(index,rows,pages=[1,2]),[])
            for flag in ['side_note_owner_range','continuation_note_owner_range','moved_footnote_ids']:
                self.assertEqual(continued_formula_flow_rows(index,[dict(rows[0],**{flag:[1,2]})],
                    pages=[1,2,3]),[])
            self.assertEqual(index.source,before)

    def test_four_line_continuation_requires_native_line_count_and_bounded_unit(self):
        with TemporaryDirectory() as name:
            index = self.source(Path(name), continuation_lines=4)
            before = deepcopy(index.source)
            row, = cross_figure_prose(index, pages=[1,2,3])
            self.assertEqual(row['continuation_line_count'], 4)
            self.assertGreater(row['source_boxes'][1][3]-row['source_boxes'][1][1], .04)
            flow, = continued_formula_flow_rows(index, [row], pages=[1,2,3])
            self.assertEqual(flow['continuation_join'], ['left','right'])
            for count in [0,2,7]:
                self.assertEqual(continued_formula_flow_rows(index,
                    [dict(row, continuation_line_count=count)], pages=[1,2,3]), [])
            tall = deepcopy(row); tall['source_boxes'][1][3] += .04
            self.assertEqual(continued_formula_flow_rows(index, [tall], pages=[1,2,3]), [])
            self.assertEqual(index.source, before)

    def test_actual_pdf_keeps_complete_introduction_and_equation_after_caption(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root, continuation_lines=4);project=root/'latex'
            heading=dict(index.atoms[0],id='heading',group='heading',role='paragraph_title',
                block_type='paragraph_title',content='2.1.1 条件生成',length=len('2.1.1 条件生成'),
                bbox=[.08,.70,.4,.73])
            index=SourceIndex(dict(index.source,atoms=[heading,*index.atoms]))
            registry=[dict(kind='section',lo=0,hi=index.prefix[1],anchor='conditional',
                label=heading['content'],heading_level=3,number='2.1.1')]
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2,3],reviewed_formula_flow_pages=[1,2,3]),
                registry,[],dict(title='公式引导',author=''),{**load_config(),'float_assets':True},
                project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(len([r for r in audit['source_order_layout']
                if r.get('continuation_join')==['left','right']]),1)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                positions={k:(names['source-'+k]['page'],
                    (pymupdf.Point(names['source-'+k]['to'])*pdf[names['source-'+k]['page']].transformation_matrix).y)
                    for k in ['caption','heading','left','right','display']}
                self.assertLess(positions['caption'],positions['heading'])
                self.assertLess(positions['heading'],positions['left'])
                self.assertLessEqual(positions['left'],positions['right'])
                self.assertLessEqual(positions['right'],positions['display'])
                self.assertEqual({positions[k][0] for k in ['heading','left','right','display']},
                    {positions['left'][0]})
                text=''.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('在更新中加入一个额外的'),1)
                p=pdf[positions['left'][0]]
                self.assertAlmostEqual(p.search_for('额外的')[0].y0,p.search_for('项，得到')[0].y0,delta=1)
                self.assertGreater(p.search_for('(2.3)')[0].y0,p.search_for('项，得到')[0].y1)


if __name__=='__main__':unittest.main()
