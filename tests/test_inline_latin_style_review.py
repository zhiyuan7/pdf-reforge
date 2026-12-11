"""A caption's shared inline box must be compared as one complete group."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues


class InlineLatinStyleReviewTests(unittest.TestCase):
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
\begin{document}Samples $\mathbf{z}_j$ generate $\mathbf{x}_i$
and $\mathbf{x}_j$ with $\mathbf{g}[\mathbf{z}_j]$.\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=cls.root, check=True, capture_output=True, timeout=90)

    def source(self, role='image_caption'):
        values = [('text', '样本'), ('math', 'z_j'), ('text', '生成'),
                  ('math', 'x_i'), ('text', '和'), ('math', 'x_j'),
                  ('text', '通过'), ('math', 'g[z_j]')]
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'), atoms=[dict(
            id=str(n), group='g', page=0, role=role, kind=kind, content=text,
            length=len(text), bbox=[.05, .05, .95, .95])
            for n, (kind, text) in enumerate(values)]))

    def test_caption_and_prose_aggregate_leaves_without_changing_source(self):
        for role in ['image_caption', 'text', 'paragraph']:
            with self.subTest(role=role):
                index = self.source(role); before = deepcopy(index.source)
                row, = native_formula_issues(index)
                self.assertEqual(row['reason'], 'possible_inline_latin_math_style_mismatch')
                self.assertEqual({r['symbol'] for r in row['style_mismatches']}, {'z', 'x', 'g'})
                self.assertEqual(len(row['native_glyphs']), 5)
                self.assertEqual(index.source, before)
                for a in index.atoms:
                    if a['kind'] == 'math':
                        for letter in ['x', 'z', 'g']:
                            a['content'] = a['content'].replace(letter, r'\mathbf{'+letter+'}')
                self.assertEqual(native_formula_issues(SourceIndex(index.source)), [])

    def test_partial_boxes_unknown_tex_counts_and_roles_abstain(self):
        for defect in ['box', 'missing_leaf', 'unknown_tex', 'image', 'header']:
            with self.subTest(defect=defect):
                index = self.source()
                if defect == 'box': index.atoms[-1]['bbox'] = [.1, .1, .9, .9]
                if defect == 'missing_leaf': index.atoms[-1]['content'] = 'q'
                if defect == 'unknown_tex': index.atoms[-1]['content'] = r'\foo{g}[z_j]'
                if defect == 'image': index.atoms[-1]['kind'] = 'image'
                if defect == 'header':
                    for a in index.atoms: a['role'] = 'header'
                rows = native_formula_issues(SourceIndex(index.source))
                if defect == 'missing_leaf':
                    self.assertFalse(any(s['symbol'] in {'z', 'g'}
                        for r in rows for s in r.get('style_mismatches', [])))
                else:
                    self.assertEqual(rows, [])

    def test_literal_prose_letter_is_ambiguous_but_other_letters_remain_candidates(self):
        index = self.source()
        index.atoms[0]['content'] = '样本x'
        row, = native_formula_issues(SourceIndex(index.source))
        self.assertEqual({r['symbol'] for r in row['style_mismatches']}, {'z', 'g'})
        index.atoms[0]['content'] = '原始文本'
        correction = dict(atom='0', start_offset=0, end_offset=4,
                          expected='原始文本', replacement='样本z')
        row, = native_formula_issues(SourceIndex(index.source), [correction])
        self.assertEqual({r['symbol'] for r in row['style_mismatches']}, {'x', 'g'})


if __name__ == '__main__':
    unittest.main()
