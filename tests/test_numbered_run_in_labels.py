from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.config import ROOT, executable, load_config
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.structure.recognized_headings import recognized_heading_registry
from book_pipeline.structure.run_in_titles import run_in_title_rows


class NumberedRunInLabelsTests(unittest.TestCase):
    def index(self, root, *, star=False, defect=None):
        path = root / 'source.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            label = 'Exercise 4.12'
            page.insert_text((40, 100), label, fontname='hebo', fontsize=10)
            right = 40 + pymupdf.get_text_length(label, fontname='hebo', fontsize=10)
            if star:
                page.insert_text((right, 97), '*', fontsize=6)
                right += pymupdf.get_text_length('*', fontsize=6)
            page.insert_text((right + 4, 120 if defect == 'below' else 100),
                             'Explain why the two variables are uncorrelated.',
                             fontname='hebo' if defect == 'bold' else 'helv', fontsize=10)
            if defect == 'inline_script':
                page.insert_text((right + 215, 101), 'i', fontsize=6)
            if defect == 'math_vector':
                font = next((ROOT/'.tools').rglob('cmbx10.pfb'), None)
                if not font:
                    self.skipTest('TeX Computer Modern font required')
                page.insert_font(fontname='vector', fontfile=str(font))
                page.insert_text((right + 215, 100), 'x', fontname='vector', fontsize=10)
            if defect == 'wide':
                page.insert_text((40,112),'Continue the full explanation here.',fontsize=10)
            pdf.save(path)
        with pymupdf.open(path) as pdf:
            chars = [c for b in pdf[0].get_text('rawdict')['blocks']
                     for line in b.get('lines', []) for s in line['spans'] for c in s['chars']]
            def box(cs):
                return [min(c['bbox'][0] for c in cs)/500, min(c['bbox'][1] for c in cs)/700,
                        max(c['bbox'][2] for c in cs)/500, max(c['bbox'][3] for c in cs)/700]
            label_box = box([c for c in chars if c['bbox'][0] < right + 1])
            body_box = box([c for c in chars if c['bbox'][0] > right + 1])
            if defect == 'wide':
                label_box = box([c for c in chars if c['origin'][1] == 100])
                body_box = box([c for c in chars if c['origin'][1] == 112])
        title = ('习题 4.13' if defect == 'number' else '习题 4.12') + ('∗' if star else '')
        atoms = []
        for i, (text, role, bounds) in enumerate([(title, 'paragraph_title', label_box),
                                                ('解释这两个变量为何不相关。', 'text', body_box)]):
            atoms.append(dict(id=f'a{i}', group=f'g{i}', page=0, content=text, length=len(text),
                              kind='text', role=role, block_type=role, bbox=bounds,
                              extraction_method='native'))
        if defect == 'math_vector':
            atoms.append(dict(atoms[-1],id='vector',kind='math',content='x',length=1))
        return SourceIndex(dict(source_pdf=str(path), atoms=atoms, source_page_count=1))

    def test_number_and_superscript_star_preserved_as_inline_label(self):
        for star in (False, True):
            with self.subTest(star=star), tempfile.TemporaryDirectory() as tmp:
                index = self.index(Path(tmp), star=star)
                before = [dict(a) for a in index.atoms]
                rows = run_in_title_rows(index)
                self.assertEqual(len(rows), 1)
                self.assertEqual((rows[0]['left'], rows[0]['right']), ('a0', 'a1'))
                self.assertEqual(recognized_heading_registry(index), [])
                self.assertEqual(index.atoms, before)

    def test_standalone_heading_bold_body_and_mismatched_number_abstain(self):
        for defect in ('below', 'bold', 'number'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(run_in_title_rows(self.index(Path(tmp), defect=defect)), [])

    def test_inline_math_script_does_not_promote_exercise_to_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(len(run_in_title_rows(self.index(Path(tmp), star=True,
                                                               defect='inline_script'))), 1)

    def test_bold_math_with_prose_evidence_and_wide_serialized_label(self):
        for defect in ('math_vector','wide'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                index = self.index(Path(tmp),star=True,defect=defect)
                self.assertEqual(len(run_in_title_rows(index)),1)
                self.assertEqual(recognized_heading_registry(index),[])
                if defect == 'math_vector':
                    index = SourceIndex(dict(index.source,atoms=[*index.atoms,
                        dict(index.atoms[1],id='later',group='later',bbox=[.1,.3,.5,.32])]))
                    self.assertEqual(len(run_in_title_rows(index)),1)
                    # Font identity alone must not invent mathematical ownership.
                    index.atoms[-2]['kind']='text'
                    self.assertEqual(run_in_title_rows(index),[])

    def test_inline_math_star_representation_preserves_label_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = self.index(Path(tmp),star=True)
            index.atoms[0].update(content=r'习题4.12{}^{\ast}',length=len(r'习题4.12{}^{\ast}'))
            self.assertEqual(len(run_in_title_rows(SourceIndex(index.source))),1)

    def test_edits_barriers_and_page_boundaries_abstain(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = self.index(Path(tmp))
            self.assertEqual(run_in_title_rows(index, changed=['a0']), [])
            self.assertEqual(run_in_title_rows(index, barriers=[dict(lo=0, hi=1)]), [])
            index.atoms[1]['page'] = 1
            self.assertEqual(run_in_title_rows(index), [])

    def test_formula_introduction_keeps_its_inline_label_on_the_same_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self.index(root, star=True, defect='inline_script')
            index.atoms[1].update(content='考虑以下运算：', length=len('考虑以下运算：'))
            # The superscript is a separate math atom in real saved sources.
            # Its provenance comment used to swallow the bold group's brace.
            label = dict(index.atoms[0],content='习题4.12',length=len('习题4.12'))
            star = dict(label,id='star',kind='math',content=r'{}^{\ast}',length=len(r'{}^{\ast}'))
            index = SourceIndex(dict(index.source, atoms=[label,star,index.atoms[1],
                dict(id='display',group='display',page=0,kind='display_math',role='equation',
                     block_type='equation',content='f=x+1',length=len('f=x+1'),bbox=[.1,.2,.8,.24]),
                dict(id='tail',group='tail',page=0,kind='text',role='text',block_type='text',
                     content='Regular text after equation.',length=len('Regular text after equation.'),
                     bbox=[.1,.3,.8,.34])]))
            project = root/'latex'
            audit = write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                recognized_heading_registry(index),[],dict(title='习题引导段',author=''),
                load_config(),project,sample_mode=True)
            result = compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                page=pdf[names['source-a0']['page']]
                label=page.search_for('习题')[0];body=page.search_for('考虑以下运算')[0]
                self.assertAlmostEqual(label.y1,body.y1,delta=1)
                self.assertLess(label.x1,body.x0)
                self.assertFalse(pdf.get_toc())
                spans=[s for p in pdf for b in p.get_text('dict')['blocks']
                       for line in b.get('lines',[]) for s in line['spans']
                       if 'Regular text after equation.' in s['text']]
                self.assertTrue(spans)
                self.assertTrue(all(not s['flags']&16 for s in spans))


if __name__ == '__main__':
    unittest.main()
