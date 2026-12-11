"""Translated labels retain rows only when every literal value is verified."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_examples import native_examples, literal_example_pairs


class TranslatedLiteralRowsTests(unittest.TestCase):
    def source(self, root, *, bold=True, original_labels=None):
        pdf_path = root/'original.pdf'
        atoms = []
        labels = original_labels or ['Original input:', 'Corrected output:']*4
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            rows = []
            for n, label in enumerate(labels):
                y = 100+18*n
                value = f'Literal value {n}. Keep its punctuation!'
                color = (.1, .5, .7) if n == 7 else (.6, .4, .3)
                font = 'hebo' if bold else 'helv'
                page.insert_text((40, y), label, fontname=font, fontsize=10, color=(.6, .4, .3))
                x = 40+pymupdf.get_text_length(label, fontname=font, fontsize=10)+3
                page.insert_text((x, y), value, fontsize=10, color=color)
                rows.append(('输入内容：' if n % 2 == 0 else '输出内容：')+value)
            pdf.save(pdf_path)
        # Four independent rows followed by a multi-row block with mixed ink.
        for n, indices in enumerate([[0], [1], [2], [3], [4, 5, 6, 7]]):
            text = '\n'.join(rows[k] for k in indices)
            atoms.append(dict(id=str(n), group=str(n), page=0, kind='text', role='text',
                block_type='text', extraction_method='native', content=text, length=len(text),
                bbox=[.08, (100+18*indices[0]-10.75)/700,
                      .97, (100+18*indices[-1]+3)/700]))
        return SourceIndex(dict(source_pdf=str(pdf_path), source_page_count=1, atoms=atoms))

    def test_complete_values_prove_translated_rows_and_mixed_block_ink(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name)); before = deepcopy(index.source)
            ink, labels = native_examples(index, pages=[1])
            self.assertEqual(set(labels), set(index.ids))
            self.assertEqual(sum(len(v) for v in labels.values()), 8)
            self.assertEqual(len(literal_example_pairs(index, labels)), 3)
            self.assertEqual(len(ink['4']), 5)
            self.assertNotEqual(ink['4'][-1]['color'], ink['4'][-2]['color'])
            for atom in index.atoms:
                for run in labels[atom['id']]:
                    self.assertEqual(atom['content'][run['start']:run['end']], run['quote'])
                    self.assertTrue(atom['content'][run['value_start']:run['value_end']].endswith('!'))
            self.assertEqual(index.source, before)
            self.assertEqual(native_examples(index), ({}, {}))

    def test_changed_or_missing_values_and_unrelated_prose_never_supply_partial_rows(self):
        for defect in ['value', 'punctuation', 'trailing', 'prefix', 'inconsistent', 'same_label',
                       'edit', 'barrier', 'ocr', 'missing_box']:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index = self.source(Path(name)); source = deepcopy(index.source)
                a = source['atoms'][4]; kwargs = {}
                if defect == 'value': a['content'] = a['content'].replace('value 7', 'value 8')
                if defect == 'punctuation': a['content'] = a['content'].replace('punctuation!', 'punctuation.')
                if defect == 'trailing': a['content'] += ' Unrelated prose.'
                if defect == 'prefix': a['content'] = 'Introductory prose.\n'+a['content']
                if defect == 'inconsistent': a['content'] = a['content'].replace('输入内容：', '别的标签：', 1)
                if defect == 'same_label': a['content'] = a['content'].replace('输出内容：', '输入内容：')
                if defect == 'edit': kwargs['changed'] = ['4']
                if defect == 'barrier': kwargs['registry'] = [dict(lo=index.prefix[4], hi=index.prefix[5])]
                if defect == 'ocr': a['extraction_method'] = 'ocr'
                if defect == 'missing_box': a['bbox'] = None
                a['length'] = len(a['content'])
                _, labels = native_examples(SourceIndex(source), pages=[1], **kwargs)
                self.assertNotIn('4', labels)

    def test_unproven_bold_or_nonrepeated_native_labels_do_not_form_rows(self):
        for kwargs in [dict(bold=False), dict(original_labels=[f'Unique label {n}:' for n in range(8)]),
                       dict(original_labels=['Identical label:']*8)]:
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as name:
                self.assertEqual(native_examples(self.source(Path(name), **kwargs), pages=[1])[1], {})

    def test_actual_pdf_preserves_values_emphasis_colors_rows_and_destinations(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); index = self.source(root); project = root/'latex'
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                reviewed_ink_pages=[1]), [], [], dict(title='例句', author=''), load_config(),
                project, sample_mode=True)
            chapter = next((project/'chapters').glob('*.tex'))
            chapter.write_text('\\noindent Padding\\par\\vspace*{\\dimexpr\\textheight-2\\baselineskip\\relax}\n'+chapter.read_text())
            result = compile_project(project, {t: executable(t) for t in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names = pdf.resolve_names(); text = ''.join(p.get_text() for p in pdf)
                for n in range(8): self.assertEqual(text.count(f'Literal value {n}.'), 1)
                self.assertEqual(names['source-0']['page'], names['source-1']['page'])
                self.assertEqual(names['source-2']['page'], names['source-3']['page'])
                rows = [s for p in pdf for b in p.get_text('dict')['blocks']
                        for l in b.get('lines', []) for s in l['spans']]
                values = [s for s in rows if 'Literal value' in s['text']]
                self.assertEqual(len(values), 8)
                self.assertTrue(all(not s['flags'] & 16 for s in values))
                self.assertEqual(len({s['color'] for s in values}), 2)
                self.assertTrue(all('source-'+a in names for a in index.ids))
                tex = chapter.read_text()
                self.assertEqual(tex.count('\\textbf{'), 8)
                self.assertEqual(tex.count('\\begin{BookLiteralPair}'), 3)


if __name__ == '__main__': unittest.main()
