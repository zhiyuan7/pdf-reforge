from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.figure_captions import (preceding_native_caption_rows,
    following_native_caption_rows)
from book_pipeline.publishing.latex import write_project


class PrecedingNativeCaptionTests(unittest.TestCase):
    def source(self, root, *, bold=True, label='Figure 2.7'):
        source, asset = root/'original.pdf', root/'image.png'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            page.draw_rect(pymupdf.Rect(50, 100, 400, 260), fill=(.6, .8, .8))
            page.insert_text((70, 290), label, fontsize=9, fontname='hebo' if bold else 'helv')
            page.insert_text((120, 290), 'The original complete caption.', fontsize=9)
            page.insert_text((70, 302), 'A second caption line.', fontsize=9)
            pdf.save(source)
            page.get_pixmap(clip=pymupdf.Rect(50, 100, 400, 260)).save(asset)
        atoms = [dict(id='caption', group='caption', page=0, kind='text', role='text',
                      block_type='text', content='图2.7 中文图注与', length=10,
                      bbox=[.14, .4, .76, .44], extraction_method='native'),
                 dict(id='math', group='caption', page=0, kind='math', role='text',
                      block_type='text', content='x_i', length=3,
                      bbox=[.14, .4, .76, .44], extraction_method='native'),
                 dict(id='image', group='image', page=0, kind='image', role='image_body',
                      block_type='image', content='', length=1, asset=str(asset),
                      bbox=[.1, 100/700, .8, 260/700], extraction_method='native')]
        atoms[0]['length'] = len(atoms[0]['content'])
        return SourceIndex(dict(atoms=atoms, source_pdf=str(source), source_page_count=1))

    def test_live_bold_label_proves_misordered_translated_caption(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name)); before = deepcopy(index.source)
            row, = preceding_native_caption_rows(index, pages=[1])
            self.assertEqual((row['image'], row['lo'], row['hi']),
                             ('image', 0, index.prefix[2]))
            self.assertEqual(row['source_label'], 'Figure 2.7')
            self.assertEqual(index.source, before)

    def test_scope_live_label_geometry_and_ownership_must_all_agree(self):
        for defect in ('scope', 'bold', 'number', 'mention', 'role', 'changed',
                       'heading', 'overlap', 'column', 'page', 'ocr', 'unknown', 'missing'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                label = 'Figure 2.8' if defect == 'number' else (
                    'See figure 2.7' if defect == 'mention' else 'Figure 2.7')
                index = self.source(Path(name), bold=defect != 'bold', label=label)
                a = index.atoms[0]
                if defect == 'role': a['role'] = 'aside_text'
                if defect == 'overlap': index.atoms[2]['bbox'][3] = .42
                if defect == 'column': index.atoms[2]['bbox'][2] = .6
                if defect == 'page': index.atoms[2]['page'] = 1
                if defect == 'ocr': a['extraction_method'] = 'ocr'
                if defect == 'unknown': a['recovery_issue'] = 'unverified'
                if defect == 'missing': a['bbox'] = None
                rows = preceding_native_caption_rows(index,
                    registry=[dict(lo=0, hi=1)] if defect == 'heading' else [],
                    changed=['math'] if defect == 'changed' else [],
                    pages=[] if defect == 'scope' else [1])
                self.assertEqual(rows, [])

    def test_compiled_caption_follows_image_and_keeps_all_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); index = self.source(root); project = root/'latex'
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                reviewed_figure_order_pages=[1]), [], [], dict(title='图注顺序', author=''),
                {**load_config(), 'float_assets': True}, project, sample_mode=True)
            result = compile_project(project, {t: executable(t) for t in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names = pdf.resolve_names()
                self.assertTrue(all('source-'+a['id'] in names for a in index.atoms))
                self.assertEqual(names['source-image']['page'], names['source-caption']['page'])
                page = pdf[names['source-image']['page']]
                caption = page.search_for('中文图注')[0]
                self.assertLess(page.get_image_info()[0]['bbox'][3], caption.y0)
                self.assertEqual(''.join(p.get_text() for p in pdf).count('中文图注'), 1)

    def following_source(self, root, *, bold=True, label='Figure 2.7'):
        index=self.source(root,bold=bold,label=label)
        atoms=deepcopy(index.atoms)
        # A native page can have gone through OCR, and the complete caption
        # can be plain prose despite separately extracted panel footnotes.
        footnote=dict(atoms[0],id='panel',group='image',role='image_footnote',
            block_type='image',content='原图中的独立提示',length=9,bbox=[.2,.25,.5,.28])
        atoms=[atoms[2],footnote,*atoms[:2]]
        for a in atoms:a['extraction_method']='ocr'
        return SourceIndex({**index.source,'atoms':atoms})

    def test_following_prose_caption_has_independent_live_proof_despite_panel_footnotes(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.following_source(Path(name));before=deepcopy(index.source)
            row,=following_native_caption_rows(index,pages=[1])
            self.assertEqual(row['image'],'image')
            self.assertEqual((row['lo'],row['hi']),(index.prefix[2],index.prefix[-1]))
            self.assertEqual(row['method'],'reviewed_native_caption_after_image')
            self.assertEqual(index.source,before)

    def test_following_ownership_scope_label_and_edit_barriers(self):
        for defect in ('scope','number','bold','edit','registry','role','outside','already_caption'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                index=self.following_source(Path(name),bold=defect!='bold',
                    label='Figure 2.8' if defect=='number' else 'Figure 2.7')
                if defect=='role':index.atoms[1]['role']='text'
                if defect=='already_caption':
                    for a in index.atoms[2:]:a['role']='image_caption'
                if defect=='outside':index.atoms[-1]['bbox']=[.01,.4,.06,.44]
                rows=following_native_caption_rows(index,pages=[] if defect=='scope' else [1],
                    changed=['panel'] if defect=='edit' else [],
                    registry=[dict(lo=0,hi=1)] if defect=='registry' else [])
                self.assertEqual(rows,[])

    def test_complete_following_caption_is_inside_float_with_embedded_labels(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.following_source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_figure_order_pages=[1]),[],[],dict(title='完整图注',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            tex=''.join(p.read_text() for p in (project/'chapters').glob('*.tex'))
            self.assertLess(tex.index('source-caption'),tex.index('\\end{figure}'))
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();p=pdf[names['source-caption']['page']]
                self.assertLess(p.get_image_info()[0]['bbox'][3],p.search_for('中文图注')[0].y0)
                self.assertEqual(len({names['source-'+a['id']]['page'] for a in index.atoms}),1)
