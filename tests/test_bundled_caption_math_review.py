"""Bundled captions retain separate native glyph evidence for review only."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
import pymupdf

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_inline_greek_weight_issues
from book_pipeline.publishing.native_script_review import (
    native_literal_greek_issues, native_literal_latin_issues)


class BundledCaptionMathReviewTests(unittest.TestCase):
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
\begin{document}
\noindent\textbf{Figure 6.2} Parameters $\boldsymbol{\phi}_1$ and $\boldsymbol{\phi}_2$,
with $\delta=0$ and $\delta=1$, and $x$, $y$, $P(x,y)$.\par
\vspace{2cm}\noindent\rule{5cm}{2cm}
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=cls.root, check=True, capture_output=True, timeout=90)
        with pymupdf.open(cls.root/'source.pdf') as pdf:
            p = pdf[0]
            blocks = p.get_text('blocks')
            b = blocks[0][:4]
            cls.caption_box = [b[0]/p.rect.width-.002, b[1]/p.rect.height-.002,
                               b[2]/p.rect.width+.002, b[3]/p.rect.height+.002]

    def index(self):
        box = self.caption_box
        image_box = [box[0], box[3]+.05, box[2], box[3]+.15]
        parts = [('text','图6.2 参数'), ('math',r'\phi_1'), ('text','和'),
                 ('math',r'\phi_2'), ('text','，在δ=0和δ=1时。')]
        atoms = [dict(id=str(n), group='figure', page=0, kind=kind,
                      role='chart_caption', block_type='chart', bbox=list(box),
                      block_bbox=list(image_box), content=value, length=len(value))
                 for n, (kind, value) in enumerate(parts)]
        image = dict(id='image', group='figure', page=0, kind='image', role='chart_body',
                     block_type='chart', bbox=list(image_box), block_bbox=list(image_box),
                     content='', length=1)
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'),atoms=[*atoms,image]))

    def test_caption_counts_are_found_without_image_box_or_source_changes(self):
        i = self.index(); before = deepcopy(i.source)
        row, = native_inline_greek_weight_issues(i)
        self.assertEqual(row['atoms'], ['1','3'])
        self.assertEqual(row['weight_mismatches'], [dict(symbol='ϕ', native_count=2,
            tex_count=2, native_bold_count=2, tex_bold_count=0)])
        literal, = native_literal_greek_issues(i)
        self.assertEqual((literal['token'],literal['literal_count'],literal['native_count']),('δ',2,2))
        self.assertEqual(i.source,before)
        self.assertNotIn('replacement',row)
        self.assertNotIn('replacement',literal)
        i.atoms[1]['content']=r'\boldsymbol{\phi}_1'
        i.atoms[3]['content']=r'\boldsymbol{\phi}_2'
        self.assertEqual(native_inline_greek_weight_issues(i),[])

    def test_image_order_and_separate_panel_label_do_not_change_evidence(self):
        for first in [False,True]:
            i=self.index();image=i.atoms[-1];caption=i.atoms[:-1]
            label=dict(caption[0],id='panel',content='a)',length=2,bbox=[.01,.01,.03,.03])
            i=SourceIndex({**i.source,'atoms':[label,image,*caption] if first else [label,*caption,image]})
            self.assertEqual(len(native_inline_greek_weight_issues(i)),1)
            self.assertEqual(len(native_literal_greek_issues(i)),1)

    def test_appendix_caption_keeps_its_own_geometry_and_native_math_counts(self):
        for label in ['图B.1', 'Figure A.10.3']:
            i=self.index();i.atoms[0]['content']=label+' 参数'
            before=deepcopy(i.source)
            self.assertEqual(len(native_inline_greek_weight_issues(i)),1)
            self.assertEqual(len(native_literal_greek_issues(i)),1)
            self.assertEqual(i.source,before)

    def latin_index(self):
        i = self.index()
        caption = [dict(i.atoms[0], id='literal', content='图A.2 变量 x 和 y，分布为',
                        length=19),
                   dict(i.atoms[1], id='formula', content='P(x,y)', length=6)]
        return SourceIndex({**i.source, 'atoms': [*caption, i.atoms[-1]]})

    def test_bundled_latin_caption_uses_complete_caption_counts(self):
        i = self.latin_index(); before = deepcopy(i.source)
        rows = native_literal_latin_issues(i)
        self.assertEqual({r['token'] for r in rows}, {'x', 'y'})
        self.assertTrue(all((r['literal_count'], r['existing_math_count'], r['native_count'])
                            == (1, 1, 2) for r in rows))
        self.assertTrue(all('replacement' not in r for r in rows))
        self.assertEqual(i.source, before)
        i.atoms[0]['content'] = '图A.2 变量'
        i.atoms[1]['content'] = 'x+y+P(x,y)'
        self.assertEqual(native_literal_latin_issues(i), [])

    def test_bundled_latin_caption_does_not_borrow_panel_or_image_glyphs(self):
        for defect in ['role', 'label', 'overlap', 'unknown', 'count', 'box', 'extra_image']:
            with self.subTest(defect=defect):
                i = self.latin_index()
                if defect == 'role': i.atoms[0]['role'] = 'text'
                if defect == 'label': i.atoms[0]['content'] = '普通正文 x 和 y'
                if defect == 'overlap': i.atoms[-1]['bbox'] = list(self.caption_box)
                if defect == 'unknown': i.atoms[1]['content'] += r'+\unknown{x}'
                if defect == 'count': i.atoms[1]['content'] += '+x+y'
                if defect == 'box': i.atoms[0]['bbox'] = [.01,.01,.03,.03]
                if defect == 'extra_image': i.atoms.append(dict(i.atoms[-1],id='other'))
                self.assertEqual(native_literal_latin_issues(SourceIndex(i.source)), [])

    def test_incomplete_or_conflicting_caption_evidence_abstains(self):
        for defect in ['role','header','missing_box','different_box','image_overlap','caption_overlap',
                       'page','panel','recovery','label','extra_image','unknown_tex','split']:
            with self.subTest(defect=defect):
                i=self.index();atoms=i.atoms
                if defect=='role':atoms[0]['role']='text'
                if defect=='header':atoms[0]['role']='header'
                if defect=='missing_box':atoms[1]['bbox']=None
                if defect=='different_box':atoms[1]['bbox']=[.01,.01,.03,.03]
                if defect=='image_overlap':atoms[-1]['bbox']=list(self.caption_box)
                if defect=='caption_overlap':atoms.append(dict(atoms[0],id='other',content='b)',length=2))
                if defect=='page':atoms[0]['page']=1
                if defect=='panel':atoms[0]['source_panel']='unverified'
                if defect=='recovery':atoms[0]['recovery_issue']='unverified'
                if defect=='label':atoms[0]['content']='普通正文参数'
                if defect=='extra_image':atoms.append(dict(atoms[-1],id='image2'))
                if defect=='unknown_tex':atoms[1]['content']=r'\symbf{\phi}_1'
                if defect=='split':atoms.insert(2,dict(atoms[-1],id='barrier',group='other'))
                i=SourceIndex({**i.source,'atoms':atoms})
                self.assertEqual(native_inline_greek_weight_issues(i),[])
                self.assertEqual(native_literal_greek_issues(i),[])

    def test_unrelated_native_counts_and_literal_prose_keep_ambiguity(self):
        i=self.index();i.atoms[1]['content']=r'\theta_1'
        self.assertEqual(native_inline_greek_weight_issues(i),[])
        i=self.index();i.atoms[0]['content']+='ϕ'
        self.assertEqual(native_inline_greek_weight_issues(i),[])
        i=self.index();i.atoms[-2]['content']='δ=0'
        self.assertEqual(native_literal_greek_issues(i),[])


if __name__=='__main__':
    unittest.main()
