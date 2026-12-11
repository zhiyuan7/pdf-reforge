from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unicodedata import normalize
import pymupdf
from tests import test_feedback_layout as fixtures
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.structure.run_in_titles import mixed_run_in_title_spans
from book_pipeline.structure.recognized_headings import recognized_heading_registry
from book_pipeline.config import executable,load_config
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project


class ReviewedProsePrefixesTests(unittest.TestCase):
    def test_side_note_owner_preserves_partial_atom_prefix_and_normal_body(self):
        with TemporaryDirectory() as name:
            root=Path(name);idx=self.source(root)
            for a in idx.atoms:a['bbox']=[.08,.12,.80,.18]
            with pymupdf.open(idx.source['source_pdf']) as pdf:
                pdf[0].insert_text((420,110),'Exercise 4.2',fontsize=8,color=(.2,.4,.6))
                pdf.saveIncr()
            idx=SourceIndex({**idx.source,'atoms':[*idx.atoms,
                fixtures.atom('note','习题4.2','aside_text',[.84,.14,.98,.17])]})
            before=deepcopy(idx.source);project=root/'latex'
            audit=write_project(idx,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_prefix_pages=[1]),[],[],dict(title='Captured prefix',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            self.assertTrue(any(r['method']=='explicit_geometric_side_note' for r in audit['source_order_layout']))
            self.assertEqual(idx.source,before)
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();p=pdf[names['source-prefix']['page']]
                self.assertEqual(names['source-prefix']['page'],names['source-note']['page'])
                self.assertGreater(p.search_for('习题4.2')[0].x0,p.search_for('Linear')[0].x1)
                traces=p.get_texttrace()
                self.assertTrue(any(t['flags']&16 and 'Linearandaffine' in ''.join(normalize(
                    'NFKC',''.join(chr(c[0]) for c in t['chars'])).split()) for t in traces))
                self.assertTrue(any(not t['flags']&16 and '这是一段介绍' in ''.join(chr(c[0]) for c in t['chars']) for t in traces))

    def source(self, root, **options):
        index=fixtures.FeedbackLayoutTests().mixed(root,**options)
        for a in index.atoms:a.update(role='text',block_type='text')
        return SourceIndex(index.source)

    def test_only_reviewed_prose_retains_live_bold_prefix_without_source_change(self):
        with TemporaryDirectory() as name:
            idx=self.source(Path(name));before=deepcopy(idx.source)
            self.assertEqual(mixed_run_in_title_spans(idx),[])
            self.assertEqual(mixed_run_in_title_spans(idx,reviewed_prose_pages=[2]),[])
            rows=mixed_run_in_title_spans(idx,reviewed_prose_pages=[1])
            self.assertEqual(len(rows),1)
            self.assertEqual(idx.text(rows[0]['lo'],rows[0]['mid']),'Linear and affine functions:')
            self.assertEqual(recognized_heading_registry(idx),[])
            self.assertEqual(idx.source,before)

    def test_plain_body_font_baseline_edits_and_semantic_boundaries_remain_guards(self):
        for defect in ('bold','below','edit','barrier','role','missing'):
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                idx=self.source(Path(name),body_bold=defect=='bold',below=16 if defect=='below' else 0)
                if defect=='role':
                    for a in idx.atoms:a.update(role='image_caption',block_type='image_caption')
                    idx=SourceIndex(idx.source)
                if defect=='missing':Path(idx.source['source_pdf']).unlink()
                rows=mixed_run_in_title_spans(idx,
                    [dict(lo=0,hi=idx.prefix[-1])] if defect=='barrier' else [],
                    ['tail'] if defect=='edit' else [],reviewed_prose_pages=[1])
                self.assertEqual(rows,[])

    def test_rendered_label_is_bold_with_inline_math_body_in_one_paragraph(self):
        with TemporaryDirectory() as name:
            root=Path(name);idx=self.source(root);project=root/'latex'
            audit=write_project(idx,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_prefix_pages=[1]),[],[],dict(title='Reviewed prefix',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            rows=[r for r in audit['source_order_layout'] if r['method']=='native_mixed_run_in_label']
            self.assertEqual(len(rows),1)
            tex='\n'.join(p.read_text() for p in project.rglob('*.tex'))
            self.assertNotIn(r'\section{Linear and affine functions:',tex)
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();p=pdf[names['source-prefix']['page']]
                label=p.search_for('Linear and affine functions:',flags=0)[0]
                body=p.search_for('这是一段介绍')[0]
                self.assertAlmostEqual(label.y1,body.y1,delta=3)
                traces=p.get_texttrace()
                self.assertTrue(any(t['flags']&16 and 'Linearandaffine' in ''.join(normalize(
                    'NFKC',''.join(chr(c[0]) for c in t['chars'])).split()) for t in traces))
                self.assertTrue(any(not t['flags']&16 and '这是一段介绍' in ''.join(chr(c[0]) for c in t['chars']) for t in traces))

if __name__=='__main__':unittest.main()
