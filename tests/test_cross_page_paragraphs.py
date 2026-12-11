from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.latex import write_project
from tests import test_cross_figure_prose as fixtures


class CrossPageParagraphTests(unittest.TestCase):
    def test_reviewed_tight_box_excludes_following_independent_paragraph(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            index=fixtures.CrossFigureProseTests().source(root, plain=True)
            path=root/'adjacent-paragraph.pdf'
            with pymupdf.open(index.source['source_pdf']) as pdf:
                pdf[1].insert_text((50,155),'A separate paragraph follows.',fontsize=10)
                pdf.save(path)
            left,right=index.atoms[:2]
            left.update(content='我们讨论了如何',length=7)
            right.update(content='处理多个输出。',length=7)
            end=right['bbox'][3]
            following=dict(right,id='new-paragraph',group='new-paragraph',
                content='下一段保持独立。',length=8,bbox=[.08,144.25/700,right['bbox'][2],158/700])
            right['bbox'][3]=158/700  # Saved recognition accidentally covered the next paragraph.
            index=SourceIndex(dict(index.source,source_pdf=str(path),
                atoms=[left,right,following,*index.atoms[2:]]))
            right['bbox'][3]=end  # Independent review changes geometry, never the two texts.
            row,=cross_figure_prose(index,pages=[1,2])
            self.assertEqual(row['moved_range'],index.prefix[1:3])
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='续段边界',author=''),
                load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                blocks=[''.join(b[4].split()) for page in pdf for b in page.get_text('blocks') if b[6]==0]
                self.assertIn('我们讨论了如何处理多个输出。',blocks)
                self.assertIn('下一段保持独立。',blocks)

    def test_continuation_preserves_true_paragraph_inside_right_source_block(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = fixtures.CrossFigureProseTests().source(root, plain=True, split_word=True)
            path = root/'right-paragraphs.pdf'
            with pymupdf.open(index.source['source_pdf']) as pdf:
                pdf[1].insert_text((40, 160), 'Other methods form an independent paragraph.', fontsize=10)
                pdf.save(path)
            left, right = index.atoms[:2]
            left.update(content='仔细搜索时，方法之间几乎没有', length=len('仔细搜索时，方法之间几乎没有'))
            right.update(content='差异。\n\n其他方法保留独立段落。', length=len('差异。\n\n其他方法保留独立段落。'))
            right['bbox'][3] = 164/700
            index = SourceIndex(dict(index.source, source_pdf=str(path), translation=dict(target_language='zh')))
            project = root/'latex'
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                reviewed_cross_figure_pages=[1, 2]), [], [], dict(title='跨页段落回归', author=''),
                load_config(), project, sample_mode=True)
            result = compile_project(project, {t: executable(t) for t in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(sum(r.get('method') == 'native_sentence_across_pages'
                                 for r in audit['source_order_layout']), 1)
            with pymupdf.open(project/'main.pdf') as pdf:
                blocks = [''.join(b[4].split()) for page in pdf for b in page.get_text('blocks') if b[6] == 0]
                self.assertIn('仔细搜索时，方法之间几乎没有差异。', blocks)
                self.assertIn('其他方法保留独立段落。', blocks)

    def test_continuation_preserves_true_paragraph_inside_left_source_block(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = fixtures.CrossFigureProseTests().source(root, plain=True, split_word=True)
            path = root/'paragraphs.pdf'
            with pymupdf.open(index.source['source_pdf']) as pdf:
                pdf[0].insert_text((40, 500), 'An earlier, complete paragraph.', fontsize=10)
                pdf.save(path)
            left, right = index.atoms[:2]
            left.update(content='前一段应保留。\n\n仔细搜索时，方法之间几乎没有',
                        length=len('前一段应保留。\n\n仔细搜索时，方法之间几乎没有'))
            left['bbox'][1] = 489.25/700
            right.update(content='差异。', length=3)
            index = SourceIndex(dict(index.source, source_pdf=str(path),
                                     translation=dict(target_language='zh')))
            project = root/'latex'
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                reviewed_cross_figure_pages=[1, 2]), [], [], dict(title='跨页段落回归', author=''),
                load_config(), project, sample_mode=True)
            result = compile_project(project, {t: executable(t) for t in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                blocks = [''.join(b[4].split()) for page in pdf for b in page.get_text('blocks') if b[6] == 0]
                self.assertTrue(any(b == '前一段应保留。' for b in blocks), blocks)
                self.assertTrue(any(b == '仔细搜索时，方法之间几乎没有差异。' for b in blocks), blocks)
