from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import table_tex, write_project
from book_pipeline.publishing.native_tables import native_table_captions


class TableScriptTests(unittest.TestCase):
    def index(self):
        html = ('<table><tr><th>数据</th><th>定义域</th></tr><tr bgcolor="#C7C8CA">'
                '<td>连续<br>多变量</td><td>R<sup><i>K</i></sup></td></tr>'
                '<tr><td>离散</td><td>y<sub>id</sub></td></tr></table>')
        atoms = []
        for ident, content, kind, role, box in [
            ('table', html, 'table', 'table_body', [.2, .2, .8, .5]),
            ('caption', '图1 不同预测类型。', 'text', 'table_caption', [.22, .51, .78, .54]),
            ('body', '表后正文。', 'text', 'text', [.2, .6, .8, .7]),
        ]:
            atoms.append(dict(id=ident, group='table' if ident == 'caption' else ident,
                content=content, length=len(content), kind=kind, role=role, block_type=role,
                page=0, bbox=box, extraction_method='ocr',
                ocr_table_recovery='reviewed_native_wrapped_table_v1'))
        return SourceIndex(dict(atoms=atoms, source_page_count=1))

    def test_plain_scripts_escape_text_and_require_balanced_cell_scopes(self):
        html = '<table><tr><td>R<sup><i>K</i></sup>, y<sub>i&amp;j</sub></td></tr></table>'
        tex = table_tex(html)
        self.assertIn(r'R\textsuperscript{{\itshape K}}', tex)
        self.assertIn(r'y\textsubscript{i\&j}', tex)
        self.assertIn(r'\bfseries $x$', table_tex('<table><tr><td><b><eq>x</eq></b></td></tr></table>'))
        for cell in ['x<sup>2</sub>', 'x<sub>i</sup>', '<sup>x<sub>i</sub></sup>',
                     '<sup><eq>x</eq></sup>', '<eq>x<sup>2</sup></eq>',
                     '<sup class="x">2</sup>', '<sup>2<br>x</sup>', '<sup>2',
                     '<eq>x', '<span>x</span>']:
            with self.subTest(cell=cell):
                self.assertIsNone(table_tex('<table><tr><td>' + cell + '</td></tr></table>'))
        self.assertIsNone(table_tex('<table><tr><td>x</td></tr><sup>2</sup></table>'))

    def test_reviewed_ocr_caption_keeps_existing_geometry_and_edit_guards(self):
        for defect in ['none', 'unreviewed', 'caption_unreviewed', 'page', 'overlap', 'edit', 'semantic']:
            with self.subTest(defect=defect):
                index = self.index(); changed = []; registry = []
                if defect == 'unreviewed': index.atoms[0].pop('ocr_table_recovery')
                if defect == 'caption_unreviewed': index.atoms[1].pop('ocr_table_recovery')
                if defect == 'page': index.atoms[1]['page'] = 1
                if defect == 'overlap': index.atoms[1]['bbox'][1] = .4
                if defect == 'edit': changed = ['table']
                if defect == 'semantic': registry = [dict(lo=0, hi=index.prefix[-1])]
                before = deepcopy(index.source)
                self.assertEqual(len(native_table_captions(index, registry, changed=changed)), int(defect == 'none'))
                self.assertEqual(index.source, before)

    def test_compiled_searchable_cells_scripts_and_caption_share_one_page(self):
        index = self.index()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit = write_project(index, dict(corrections=[], joins=[], exclusions=[], bold_spans=[]),
                [], [], dict(title='Table', author=''), load_config(), root, sample_mode=True)
            result = compile_project(root, {t: executable(t) for t in ['xelatex', 'latexmk']})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            self.assertFalse(any(i['reason'] == 'complex_table_preserved_as_image' for i in audit['issues']))
            with pymupdf.open(root/'main.pdf') as pdf:
                names = pdf.resolve_names()
                self.assertEqual(names['source-table']['page'], names['source-caption']['page'])
                page = pdf[names['source-table']['page']]
                self.assertIn('多变量', page.get_text())
                self.assertEqual(page.get_text().count('不同预测类型'), 1)
                self.assertLess(page.search_for('K')[0].y1, page.search_for('R')[0].y1)
                self.assertGreater(page.search_for('id')[0].y1, page.search_for('y')[0].y1)
                body_page = names['source-body']['page']
                self.assertGreaterEqual(body_page, names['source-caption']['page'])
                if body_page == names['source-caption']['page']:
                    self.assertGreaterEqual(page.search_for('表后正文')[0].y0 -
                        page.search_for('不同预测类型')[0].y1, 6)


if __name__ == '__main__':
    unittest.main()
