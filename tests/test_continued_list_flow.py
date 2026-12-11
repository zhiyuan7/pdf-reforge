"""Keep a cross-page algorithm introduction with its source-proven steps."""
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
from tests import test_continued_formula_flow as fixtures


class ContinuedListFlowTests(unittest.TestCase):
    def source(self, root, defect='none'):
        index = fixtures.ContinuedFormulaFlowTests().source(root)
        path = root/'list.pdf'
        bullets = []
        with pymupdf.open(index.source['source_pdf']) as pdf:
            for n, y in enumerate((300, 320, 340)):
                x = 75 if defect == 'indent' and n == 1 else 50
                size = 14 if defect == 'font' and n == 1 else 10
                native = ('A separate paragraph.' if defect == 'no_native_bullets'
                          else '· Compute the next step.')
                pdf[2].insert_text((x, y), native, fontsize=size)
                text = '• 计算步骤'+str(n+1)+'。'
                bullets.append(dict(id='step'+str(n), group='step'+str(n), page=2,
                    kind='text', role='text', block_type='text', content=text,
                    length=len(text), extraction_method='native',
                    bbox=[x/500, (y-1.075*size)/700,
                          (x+pymupdf.get_text_length(native, fontsize=size))/500,
                          (y+.3*size)/700]))
            pdf.save(path)
        if defect == 'one_bullet':
            bullets = bullets[:1]
        if defect == 'body_barrier':
            bullets.insert(1, dict(bullets[0], id='barrier', group='barrier',
                                  content='独立正文', length=4))
        atoms = [*index.atoms[:4], *bullets, index.atoms[-1]]
        if defect == 'sentence_end':
            atoms[0] = dict(atoms[0], content=atoms[0]['content']+'。')
            # Translated punctuation is deliberately irrelevant; the native
            # unfinished sentence still proves this boundary.
        return SourceIndex(dict(index.source, source_pdf=str(path), atoms=atoms))

    def test_only_live_aligned_bullets_prove_the_short_continuation(self):
        for defect in ['none', 'unreviewed', 'one_bullet', 'indent', 'font',
                       'no_native_bullets', 'body_barrier', 'sentence_end']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index = self.source(Path(name), defect)
                before = deepcopy(index.source)
                rows = cross_figure_prose(index, pages=None if defect == 'unreviewed' else [1,2,3])
                self.assertEqual(len(rows), int(defect in {'none','sentence_end'}))
                if rows:
                    flow, = continued_formula_flow_rows(index, rows, pages=[1,2,3])
                    self.assertEqual(flow['method'], 'reviewed_list_unit_after_figure')
                    self.assertEqual(flow['keep_end'], index.prefix[7])
                    for atom in ['left','right','figure','step0','step1','step2']:
                        self.assertEqual(continued_formula_flow_rows(index, rows,
                            changed=[atom], pages=[1,2,3]), [])
                    self.assertEqual(continued_formula_flow_rows(index, rows,
                        occupied=[dict(lo=index.prefix[5],hi=index.prefix[6])],pages=[1,2,3]), [])
                self.assertEqual(index.source, before)

    def test_searchable_pdf_keeps_caption_then_whole_intro_and_three_steps(self):
        with TemporaryDirectory() as name:
            root = Path(name); index = self.source(root); project = root/'latex'
            audit = write_project(index, dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2,3],reviewed_formula_flow_pages=[1,2,3]),
                [], [], dict(title='完整算法',author=''),
                {**load_config(),'float_assets':True}, project, sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result = compile_project(project, {t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            with pymupdf.open(project/'main.pdf') as pdf:
                names = pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values()) <= names.keys())
                def point(key):
                    loc = names['source-'+key]
                    return loc['page'], (pymupdf.Point(loc['to'])*pdf[loc['page']].transformation_matrix).y
                self.assertLess(point('caption'), point('left'))
                self.assertLessEqual(point('left'), point('right'))
                self.assertLess(point('right'), point('step0'))
                self.assertLess(point('step0'), point('step1'))
                self.assertLess(point('step1'), point('step2'))
                self.assertEqual(len({point(k)[0] for k in ['left','right','step0','step1','step2']}), 1)
                text = ''.join(p.get_text() for p in pdf)
                for term in ['在更新中加入一个额外的','项，得到：','计算步骤1','计算步骤2','计算步骤3']:
                    self.assertEqual(text.count(term), 1)


if __name__ == '__main__':
    unittest.main()
