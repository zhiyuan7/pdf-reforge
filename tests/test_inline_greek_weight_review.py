"""Whole-block Greek evidence must not be compared with single inline leaves."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues


class InlineGreekWeightReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex = executable('xelatex')
        if not tex:
            raise unittest.SkipTest('XeTeX unavailable')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        (cls.root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}Use $\boldsymbol{\phi}$, $\phi$ and
$\boldsymbol{\phi}$ to transform data. Use $\boldsymbol{\mu}$,
$\mu$ and $\boldsymbol{\mu}$ as means.\newpage Second page.\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=cls.root, check=True, capture_output=True, timeout=90)

    def source(self, role='text'):
        values = [('text', '使用'), ('math', r'\phi'), ('text', '以及'),
                  ('math', r'\phi'), ('text', '和'), ('math', r'\phi')]
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'), atoms=[dict(
            id=str(n), group='g', page=0, role=role, kind=kind, content=text,
            length=len(text), bbox=[.05, .05, .95, .95],
            block_bbox=[.05, .05, .95, .95])
            for n, (kind, text) in enumerate(values)]))

    def issues(self, index, corrections=()):
        return [r for r in native_formula_issues(index, corrections)
                if r['reason'] == 'possible_inline_greek_math_weight_mismatch']

    def test_mixed_roles_counts_and_evidence_without_rewriting(self):
        for role in ['text', 'paragraph', 'image_caption']:
            with self.subTest(role=role):
                index = self.source(role); before = deepcopy(index.source)
                row, = self.issues(index)
                self.assertEqual(row['weight_mismatches'], [dict(symbol='ϕ',
                    native_count=3, tex_count=3, native_bold_count=2, tex_bold_count=0)])
                self.assertEqual(len(row['native_glyphs']), 3)
                self.assertEqual(index.source, before)
                for n in [1, 5]: index.atoms[n]['content'] = r'\boldsymbol{\phi}'
                self.assertEqual(self.issues(index), [])
                index.atoms[3]['content'] = r'\boldsymbol{\phi}'
                row, = self.issues(index)
                self.assertEqual(row['weight_mismatches'][0]['tex_bold_count'], 3)

    def test_narrower_leaf_boxes_require_one_complete_parent(self):
        index = self.source()
        index.atoms[1]['bbox'] = [.15, .15, .5, .3]
        index.atoms[5]['bbox'] = [.2, .15, .6, .3]
        self.assertEqual(len(self.issues(index)), 1)
        index.atoms[5]['block_bbox'] = [.2, .15, .6, .3]
        self.assertEqual(self.issues(index), [])

    def test_explicit_algorithm_requires_complete_code_role_and_matching_counts(self):
        index = self.source('algorithm_body')
        for atom in index.atoms:
            atom['block_type'] = 'code'
        before = deepcopy(index.source)
        row, = self.issues(index)
        self.assertEqual(row['weight_mismatches'][0]['native_bold_count'], 2)
        self.assertEqual(index.source, before)
        index.atoms[0]['block_type'] = 'text'
        self.assertEqual(self.issues(index), [])
        index.atoms[0]['block_type'] = 'code'
        index.atoms[-1]['role'] = 'code_body'
        self.assertEqual(self.issues(index), [])
        index.atoms[-1]['role'] = 'algorithm_body'
        index.atoms[-1]['content'] = r'\theta'
        self.assertEqual(self.issues(index), [])

    def test_ambiguous_or_incomplete_groups_abstain(self):
        for defect in ['missing', 'outside', 'box', 'page', 'image', 'header', 'unknown_tex']:
            with self.subTest(defect=defect):
                index = self.source()
                if defect == 'missing': index.atoms[-1]['content'] = r'\theta'
                if defect == 'outside': index.atoms[-1]['bbox'] = [.01, .01, .99, .99]
                if defect == 'box': index.atoms[-1]['bbox'] = None
                if defect == 'page': index.atoms[-1]['page'] = 1
                if defect == 'image': index.atoms[-1]['kind'] = 'image'
                if defect == 'header': index.atoms[-1]['role'] = 'header'
                if defect == 'unknown_tex': index.atoms[-1]['content'] = r'\symbf{\phi}'
                self.assertEqual(self.issues(index), [])

    def test_literal_prose_symbols_and_corrections_block_ambiguous_counts(self):
        index = self.source(); index.atoms[0]['content'] = '符号ϕ'
        self.assertEqual(self.issues(index), [])
        index.atoms[0]['content'] = '原文'
        self.assertEqual(len(self.issues(index)), 1)
        edit = dict(atom='0', start_offset=0, end_offset=2,
                    expected='原文', replacement='符号ϕ')
        self.assertEqual(self.issues(index, [edit]), [])

    def test_native_micro_alias_and_literal_prose_do_not_hide_ambiguity(self):
        index=self.source()
        for atom in index.atoms:
            if atom['kind']=='math':atom['content']=r'\mu'
        row,=self.issues(index)
        self.assertEqual(row['weight_mismatches'],[dict(symbol='μ',
            native_count=3,tex_count=3,native_bold_count=2,tex_bold_count=0)])
        self.assertEqual(len(row['native_glyphs']),3)
        for literal in ['µ','μ']:
            index.atoms[0]['content']='原文'+literal
            self.assertEqual(self.issues(index),[])
        index.atoms[0]['content']='原文'
        for n in [1,5]:index.atoms[n]['content']=r'\boldsymbol{\mu}'
        self.assertEqual(self.issues(index),[])


if __name__ == '__main__':
    unittest.main()
