from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.structure.recognized_headings import recognized_heading_registry
from book_pipeline.structure.run_in_titles import mixed_run_in_title_spans


class ReviewedBulletPrefixesTests(unittest.TestCase):
    def source(self, root, *, marker='•', label_bold=True, body_bold=False,
               gap=5, below=0, colon=True):
        path = root/'source.pdf'
        label = 'Efficient sampling' + (':' if colon else '.')
        font = 'hebo' if label_bold else 'helv'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            if marker:
                # TextWriter keeps Unicode bullets; insert_text's legacy
                # simple-font encoding substitutes a middle dot for them.
                writer = pymupdf.TextWriter(page.rect)
                writer.append((40, 100), marker, font=pymupdf.Font('helv'), fontsize=10)
                writer.write_text(page)
            page.insert_text((55, 100), label, fontname=font, fontsize=10)
            edge = 55+pymupdf.get_text_length(label, fontname=font, fontsize=10)
            page.insert_text((edge+gap, 100+below), 'Generate ordinary samples efficiently.',
                             fontname='hebo' if body_bold else 'helv', fontsize=10)
            pdf.save(path)
        box = [.078, .12, .92, .18]
        atoms = []
        for key, text, kind in [('label', '• 高效采样：从模型生成的样本', 'text'),
                                ('vector', r'\mathbf{x}', 'math'),
                                ('body', '应在计算上廉价，并利用现代硬件的并行性。', 'text')]:
            atoms.append(dict(id=key, group='item', page=0, content=text, length=len(text),
                              kind=kind, role='text', block_type='text', bbox=box))
        return SourceIndex(dict(source_pdf=str(path), source_page_count=1, atoms=atoms))

    def test_reviewed_bullet_preserves_source_and_excludes_marker_from_bold(self):
        with TemporaryDirectory() as name:
            index = self.source(Path(name)); before = deepcopy(index.source)
            self.assertEqual(mixed_run_in_title_spans(index), [])
            self.assertEqual(mixed_run_in_title_spans(index, reviewed_prose_pages=[2]), [])
            rows = mixed_run_in_title_spans(index, reviewed_prose_pages=[1])
            self.assertEqual(len(rows), 1)
            self.assertEqual(index.text(rows[0]['lo'], rows[0]['mid']), '高效采样：')
            self.assertEqual(index.text(0, rows[0]['lo']), '• ')
            self.assertEqual(recognized_heading_registry(index), [])
            self.assertEqual(index.source, before)

    def test_live_marker_bold_label_plain_body_baseline_and_distance_are_required(self):
        for options in [dict(marker=''), dict(marker='-'), dict(label_bold=False),
                        dict(body_bold=True), dict(gap=35), dict(below=16), dict(colon=False)]:
            with self.subTest(options=options), TemporaryDirectory() as name:
                index = self.source(Path(name), **options)
                self.assertEqual(mixed_run_in_title_spans(index, reviewed_prose_pages=[1]), [])

    def test_edits_and_semantic_boundaries_block_recovery(self):
        with TemporaryDirectory() as name:
            index = self.source(Path(name))
            self.assertEqual(mixed_run_in_title_spans(index, changed=['body'],
                                                     reviewed_prose_pages=[1]), [])
            self.assertEqual(mixed_run_in_title_spans(index, barriers=[dict(lo=0, hi=2)],
                                                     reviewed_prose_pages=[1]), [])

    def test_actual_pdf_retains_one_bullet_bold_label_plain_body_and_vector(self):
        with TemporaryDirectory() as name:
            root = Path(name); index = self.source(root); project = root/'latex'
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                                  reviewed_prose_prefix_pages=[1]), [], [],
                                  dict(title='生成模型列表', author=''), load_config(), project,
                                  sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result = compile_project(project, {k:executable(k) for k in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            with pymupdf.open(project/'main.pdf') as pdf:
                page = next(p for p in pdf if p.search_for('高效采样'))
                self.assertEqual(page.get_text().count('•'), 1)
                traces = page.get_texttrace()
                for needle, bold in [('高效采样', True), ('从模型生成的样本', False),
                                     ('应在计算上廉价', False)]:
                    matches = [t for t in traces if needle in ''.join(chr(c[0]) for c in t['chars'])]
                    self.assertTrue(matches, needle)
                    weights = [bool(t['flags']&16 or t['type']==1) for t in matches]
                    # XeTeX can synthesize CJK bold with a fill and a stroke.
                    self.assertTrue(any(weights) if bold else not any(weights), needle)
                self.assertTrue(any(t['flags']&16 and any(chr(c[0])=='x' for c in t['chars']) for t in traces))
                self.assertNotIn('高效采样', page.get_text(clip=pymupdf.Rect(0, 0, page.rect.width, 40)))
                label = page.search_for('高效采样')[0]; body = page.search_for('从模型生成的样本')[0]
                self.assertAlmostEqual(label.y1, body.y1, delta=3)


if __name__ == '__main__':
    unittest.main()
