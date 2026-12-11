"""A page selection cannot change the source identity used for style review."""
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from book_pipeline.application.pipeline import load_book
from book_pipeline.config import digest, fingerprint, read, save


class DraftSourceStyleTests(unittest.TestCase):
    def make_source(self, root):
        pdf = root/'source.pdf'
        with pymupdf.open() as doc:
            for _ in range(2):
                page = doc.new_page()
                page.insert_text((80, 120), 'Label Ordinary body follows the label.')
            doc.save(pdf)
        source = root/'source'
        source.mkdir()
        save(source/'middle_json.json', dict(schema='docvortex.middle', schema_version='2.0',
            is_full_document=True, pages=[dict(page_idx=p, blocks=[dict(index=0, type='text',
                bbox=[.1,.1,.85,.3], content=[dict(type='text', content='Label Ordinary body follows the label.')])])
                for p in range(2)]))
        save(source/'manifest.json', dict(input_sha256=digest(pdf), method='fixture'))
        index = load_book(pdf, source)
        review = dict(source_sha256=fingerprint(index.source), evidence='synthetic reviewed label',
            runs=[dict(atom=f'p{p:06d}-b000000-s0000', quote='Label', occurrence=0, bold=True, italic=False)
                  for p in (1,2)])
        save(source/'source_style_overrides.json', review)
        config = root/'config.json'
        save(config, dict(toc_pages=[]))
        return pdf, source, config, review

    def run_draft(self, pdf, source, config, output):
        args = ['render_source_draft.py', '--pdf', str(pdf), '--source', str(source), '--config', str(config),
                '--output', str(output), '--pages', '2', '--title', 'Style review']
        with patch('sys.argv', args), patch('book_pipeline.publishing.environment.doctor', return_value={}), \
                patch('book_pipeline.publishing.compiler.compile_project', return_value=dict(success=True, warnings=[])):
            runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/render_source_draft.py'), run_name='__main__')

    def test_full_source_review_applies_to_selected_atom(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf, source, config, _ = self.make_source(root)
            with self.assertRaises(SystemExit) as completed:
                self.run_draft(pdf, source, config, root/'draft')
            self.assertEqual(completed.exception.code, 0)
            tex = '\n'.join(p.read_text() for p in (root/'draft/latex/chapters').glob('*.tex'))
            self.assertIn(r'{\bfseries Label}', tex)
            self.assertIn('Ordinary body follows the label.', tex)
            self.assertIn('p000002-b000000', tex)
            self.assertNotIn('p000001-b000000', tex)

    def test_stale_review_fails_before_creating_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf, source, config, review = self.make_source(root)
            save(source/'source_style_overrides.json', {**review, 'source_sha256':'stale'})
            with self.assertRaisesRegex(ValueError, 'do not match'):
                self.run_draft(pdf, source, config, root/'draft')
            self.assertFalse((root/'draft').exists())

    def test_reviewed_prefix_deletion_reaches_renderer_and_diagnostic_after_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pdf,source,config,_=self.make_source(root)
            (source/'source_style_overrides.json').unlink()
            middle=read(source/'middle_json.json')
            for page in middle['pages']:
                page['blocks'][0]['content']=[dict(type='text',content='Function f'),
                    dict(type='equation_inline',content=r'\mathbf{f}[x]'),
                    dict(type='text',content=' has one output.')]
            save(source/'middle_json.json',middle)
            index=load_book(pdf,source)
            items=[dict(atom=f'p{p:06d}-b000000-s0000',start_offset=9,end_offset=10,
                        expected='f',replacement='') for p in (1,2)]
            save(source/'text_corrections.json',dict(source_sha256=fingerprint(index.source),items=items))
            with self.assertRaises(SystemExit) as completed:self.run_draft(pdf,source,config,root/'draft')
            self.assertEqual(completed.exception.code,0)
            tex='\n'.join(p.read_text() for p in (root/'draft/latex/chapters').glob('*.tex'))
            self.assertNotIn('Function f',tex)
            self.assertIn('Function ',tex)
            self.assertIn(r'\mathbf{f}[x]',tex)
            report=read(root/'draft/formula-prose-review.json')
            self.assertEqual(report['items'],[])
            self.assertEqual(report['applied_text_corrections'],1)
            self.assertEqual(read(root/'draft/draft-scope.json')['applied_text_corrections'],1)
            self.assertEqual(list(report['review_inputs'].values()),[digest(source/'text_corrections.json')])
            self.assertEqual(read(source/'middle_json.json'),middle)

    def test_invalid_correction_on_unselected_page_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pdf,source,config,_=self.make_source(root)
            index=load_book(pdf,source)
            save(source/'text_corrections.json',dict(source_sha256=fingerprint(index.source),
                items=[dict(atom='p000001-b000000-s0000',start_offset=0,end_offset=5,
                            expected='Wrong',replacement='')]))
            with self.assertRaisesRegex(ValueError,'exact source interval'):
                self.run_draft(pdf,source,config,root/'draft')
            self.assertFalse((root/'draft').exists())

    def test_correction_cannot_overlap_reviewed_style(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pdf,source,config,_=self.make_source(root)
            index=load_book(pdf,source)
            save(source/'text_corrections.json',dict(source_sha256=fingerprint(index.source),
                items=[dict(atom='p000002-b000000-s0000',start_offset=0,end_offset=5,
                            expected='Label',replacement='Title')]))
            with self.assertRaisesRegex(ValueError,'overlaps a text correction'):
                self.run_draft(pdf,source,config,root/'draft')
            self.assertFalse((root/'draft').exists())

    def test_formula_boundary_report_uses_selected_source_and_does_not_fix_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf, source, config, _ = self.make_source(root)
            middle = read(source/'middle_json.json')
            for page in middle['pages']:
                page['blocks'][0]['content'] = [dict(type='text', content='参数'),
                    dict(type='equation_inline', content=r'\phi .'),
                    dict(type='text', content='。下一句')]
            save(source/'middle_json.json', middle)
            (source/'source_style_overrides.json').unlink()
            with self.assertRaises(SystemExit) as completed:
                self.run_draft(pdf, source, config, root/'draft')
            self.assertEqual(completed.exception.code, 0)
            report = read(root/'draft/formula-prose-review.json')
            self.assertEqual(report['source_middle_sha256'], digest(source/'middle_json.json'))
            self.assertEqual([r['page'] for r in report['items']], [2])
            self.assertFalse(report['full_book_quality_passed'])
            self.assertIn('require_original_page_comparison', report['status'])
            self.assertEqual(read(source/'middle_json.json'), middle)

    def test_footnote_review_includes_selected_unmatched_notes_without_rewriting_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pdf,source,config,_=self.make_source(root)
            middle=read(source/'middle_json.json')
            for page in middle['pages']:
                page['blocks'].append(dict(index=1,type='page_footnote',bbox=[.1,.8,.85,.85],
                    content=[dict(type='text',content='2 注内公式尚未归并。')]))
            save(source/'middle_json.json',middle)
            (source/'source_style_overrides.json').unlink()
            with self.assertRaises(SystemExit):self.run_draft(pdf,source,config,root/'draft')
            report=read(root/'draft/footnote-review.json')
            self.assertEqual(report['source_middle_sha256'],digest(source/'middle_json.json'))
            self.assertEqual([n['page'] for n in report['items']],[2])
            self.assertEqual(report['items'][0]['reason'],'reference_missing')
            self.assertEqual(report['rendered_note_ids'],[])
            self.assertFalse(report['full_book_quality_passed'])
            self.assertEqual(read(source/'middle_json.json'),middle)

    def test_formula_native_evidence_diagnostic_is_written_for_selected_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pdf,source,config,_=self.make_source(root)
            (source/'source_style_overrides.json').unlink()
            middle=read(source/'middle_json.json')
            for page in middle['pages']:
                page['blocks'][0].update(type='equation',content=[
                    dict(type='equation',content=r'\frac{x}{\sqrt{D}}')])
            save(source/'middle_json.json',middle)
            with self.assertRaises(SystemExit):self.run_draft(pdf,source,config,root/'draft')
            report=read(root/'draft/native-formula-review.json')
            self.assertEqual([(r['page'],r['missing_variables']) for r in report['items']],[(2,['D'])])
            self.assertFalse(report['full_book_quality_passed'])
            self.assertIn('original_page_comparison',report['status'])
            self.assertEqual(read(source/'middle_json.json'),middle)


if __name__ == '__main__':
    unittest.main()
