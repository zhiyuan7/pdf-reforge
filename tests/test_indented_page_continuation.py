"""A one-line paragraph start needs independent evidence for its body column."""
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class IndentedPageContinuationTests(unittest.TestCase):
    def source(self, root, defect='none'):
        path = root/'original.pdf'
        start = 'The model considers the training and test data'
        indent = pymupdf.get_text_length('The ', fontsize=10)
        width = pymupdf.get_text_length('The '+start, fontsize=10)
        proof = ['The '+start, 'This earlier paragraph ends.']
        if defect == 'no_multiline_proof':
            proof = proof[:1]
        if defect == 'deep_indent':
            indent = 32
        specs = [
            ('previous', 0, 40, 100, proof, 40, width),
            ('left', 0, 40+indent, 600, [start+('.' if defect == 'sentence_end' else '')], 40+indent,
             width-indent+(pymupdf.get_text_length('.', fontsize=10) if defect == 'sentence_end' else 0)),
            ('right', 1, 70+(6 if defect == 'right_indent' else 0), 100,
             ['at the same time. It predicts unknown labels.', 'The '+start], 70,
             width+(25 if defect == 'different_column' else 0)),
        ]
        atoms = []
        with pymupdf.open() as pdf:
            for _ in range(2):
                pdf.new_page(width=500, height=700)
            for name,pn,x,y,lines,bx,bw in specs:
                pdf[pn].insert_text((x,y), '\n'.join(lines), fontsize=10, lineheight=1.4)
                content = {'previous':'前一段保留。', 'left':'模型同时考虑训练数据和测试数据。',
                           'right':'它预测未知标签。'}[name]
                atoms.append(dict(id=name, group=name, page=pn, kind='text', role='text',
                    block_type='text', extraction_method='native', content=content, length=len(content),
                    bbox=[bx/500,(y-10.75)/700,(bx+bw)/500,(y+14*(len(lines)-1)+3)/700]))
            pdf.save(path)
        return SourceIndex(dict(source_pdf=str(path), source_page_count=2, atoms=atoms,
                                translation=dict(target_language='zh')))

    def test_only_proven_indented_first_line_joins_across_facing_margins(self):
        for defect in ['none','no_multiline_proof','deep_indent','sentence_end','right_indent','different_column']:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index = self.source(Path(name), defect)
                rows = cross_figure_prose(index, pages=[1,2])
                self.assertEqual(len(rows), int(defect == 'none'))
                if rows:
                    self.assertEqual(rows[0]['left'], 'left')
                    self.assertEqual(rows[0]['right'], 'right')
                    self.assertEqual(rows[0]['source_pages'], [1,2])
                    self.assertEqual(cross_figure_prose(index, pages=[1]), [])

    def test_compiled_chinese_keeps_sentence_stop_and_one_paragraph(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); index = self.source(root); project = root/'latex'
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                reviewed_cross_figure_pages=[1,2]), [], [], dict(title='跨页段落',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result = compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(project/'main.pdf') as pdf:
                blocks = [''.join(b[4].split()) for p in pdf for b in p.get_text('blocks') if b[6]==0]
                self.assertEqual(blocks.count('模型同时考虑训练数据和测试数据。它预测未知标签。'),1)
                self.assertIn('前一段保留。',blocks)
                self.assertTrue({'source-left','source-right'} <= pdf.resolve_names().keys())
