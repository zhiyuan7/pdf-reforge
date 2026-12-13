from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_prose import fragmented_native_prose


class NativeProsePrefixOwnershipTests(unittest.TestCase):
    def source(self, root, defect=None):
        path = root/'source.pdf'
        prefix = 'where n denotes the node.'
        suffix = 'Then we transform the node'
        size = 10
        edge = 100+pymupdf.get_text_length(prefix, fontsize=size)
        top = 100
        start = edge+(30 if defect == 'gap' else 4)
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            page.insert_text((100, top), prefix, fontsize=size)
            page.insert_text((start, top+(5 if defect == 'shift' else 0)), suffix, fontsize=size)
            page.insert_text((100, 112), 'and apply a bias and an activation function.', fontsize=size)
            page.insert_text((100, 124), 'This completes the operation.', fontsize=size)
            pdf.save(path)
        def atom(key, text, box):
            return dict(id=key, group=key, page=0, kind='text', role='text', block_type='text',
                        extraction_method='native', content=text, length=len(text), bbox=box)
        atoms=[atom('prefix', prefix, [.2,89/700,edge/500,103/700]),
               atom('body', suffix+' and apply a bias and an activation function. This completes the operation.',
                    [.2,89/700,.9,127/700])]
        if defect == 'ocr': atoms[1]['extraction_method']='ocr'
        if defect == 'heading': atoms[1]['role']='paragraph_title'
        if defect == 'different_top': atoms[0]['bbox'][1] -= .004
        if defect == 'wide': atoms[0]['bbox'][2] = .87
        if defect == 'page': atoms[1]['page'] = 1
        return SourceIndex(dict(source_pdf=str(path), source_page_count=1, atoms=atoms))

    def test_reviewed_first_line_prefix_owns_its_ink_and_compiles_as_one_paragraph(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);before=deepcopy(index.source)
            self.assertEqual(fragmented_native_prose(index), [])
            rows=fragmented_native_prose(index, reviewed_pages=[1])
            self.assertEqual([(r['left'],r['right'],r['boundary']) for r in rows],
                             [('prefix','body','same_source_baseline')])
            audit=write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[],
                reviewed_prose_pages=[1]), [], [], dict(title='Whole paragraph',author=''),
                load_config(), root/'latex', sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(root/'latex', {t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                self.assertIn('node. Then', pdf[0].get_text())
                self.assertTrue(set(audit['source_anchors'].values()) <= pdf.resolve_names().keys())
            self.assertEqual(index.source, before)

    def test_ambiguous_geometry_edits_and_structure_still_abstain(self):
        for defect in ('gap','shift','ocr','heading','different_top','wide','page','edited','excluded'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),defect)
                changed=['body'] if defect=='edited' else []
                exclusions=[dict(lo=index.prefix[1],hi=index.prefix[2])] if defect=='excluded' else []
                self.assertEqual(fragmented_native_prose(index, reviewed_pages=[1],
                    changed=changed, exclusions=exclusions), [])
