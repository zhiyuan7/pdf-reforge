"""A complete multi-panel chart must not strand its preceding condition."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.formula_flow import formula_flow_rows
from tests import test_formula_flow as fixtures


class MultipanelFormulaFlowTests(unittest.TestCase):
    def index(self, root):
        base = fixtures.FormulaFlowTests().index(root)
        path = root/'panels.pdf'
        atoms = deepcopy(base.atoms)
        image = next(a for a in atoms if a['id'] == 'image')
        caption = next(a for a in atoms if a['id'] == 'caption')
        panels = []
        with pymupdf.open(base.source['source_pdf']) as pdf:
            for n, label in enumerate(['a', 'b）', 'c)']):
                left = .15+n*.21
                pdf[1].insert_text((left*500-9, 130), chr(97+n)+')', fontsize=10)
                body = dict(image, id=f'image{n}', group=f'panel{n}',
                            bbox=[left,.17,left+.19,.27])
                panels.extend([dict(caption, id=f'label{n}', group=body['group'],
                    content=label, length=len(label), bbox=[left-.025,.17,left+.003,.20]), body])
            pdf.save(path)
        caption['group'] = 'panel2'
        atoms[atoms.index(image):atoms.index(image)+1] = panels
        return SourceIndex(dict(base.source, source_pdf=str(path), atoms=atoms))

    def test_three_proved_panels_share_one_caption_without_mutating_source(self):
        with TemporaryDirectory() as name:
            index = self.index(Path(name)); before = deepcopy(index.source)
            row, = formula_flow_rows(index, pages=[1,2])
            self.assertEqual(row['figures'], ['image0','image1','image2'])
            self.assertEqual(row['following'], 'last')
            self.assertEqual(row['prefix_atoms'], ['intro'])
            self.assertEqual(index.source, before)

    def test_competing_label_body_missing_caption_and_edit_remain_barriers(self):
        with TemporaryDirectory() as name:
            index = self.index(Path(name))
            for defect in ['wrong_label','prose','geometry','caption','edit','scope']:
                with self.subTest(defect=defect):
                    bad = SourceIndex(deepcopy(index.source))
                    label = bad.atoms[bad.ids['label1']]
                    if defect == 'wrong_label':label['content'] = 'd)'
                    if defect == 'prose':label['content'] = 'caption text'
                    if defect == 'geometry':label['bbox'][1] = .4
                    if defect == 'caption':bad.atoms[bad.ids['caption']]['role'] = 'text'
                    self.assertEqual(formula_flow_rows(bad,
                        pages=[1] if defect == 'scope' else [1,2],
                        changed=['image1'] if defect == 'edit' else []), [])


if __name__ == '__main__':unittest.main()
