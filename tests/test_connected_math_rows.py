from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.math_rows import native_connected_math_rows


DECISIONS = dict(corrections=[], joins=[], exclusions=[], bold_spans=[])


class ConnectedMathRowTests(unittest.TestCase):
    def source(self, root, *, word='and', translated='和', defect=None):
        path = root/'original.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=600, height=800)
            page.insert_text((60, 100), 'Draw the two graphs for the following matrices.', fontsize=11)
            for x in (120, 360):
                page.insert_text((x, 300 if defect != 'staggered' or x == 120 else 330),
                                 'A = [ 0 1 ]', fontsize=11)
                if defect == 'extra_equals' and x == 120:
                    page.insert_text((x+40, 320), '=', fontsize=11)
            if defect != 'missing_word':
                page.insert_text((300, 300), word, fontsize=11)
            pdf.save(path)
        atoms = [dict(id='prompt', group='prompt', page=0, kind='text', role='text',
                      block_type='text', content='画出两个矩阵对应的图：', length=11,
                      bbox=[.1, .1, .9, .15], extraction_method='native')]
        body = r'\left[\begin{array}{ccccccc}' + r'\\'.join(
            ' & '.join(str((r+c)%2) for c in range(7)) for r in range(7)) + r'\end{array}\right]'
        for name, kind, box, content in [
                ('left', 'display_math', [.2, .32, .43, .43], r'\mathbf{A}_1 = '+body),
                ('connector', 'text', [.5, .357, .54, .381], translated),
                ('right', 'display_math', [.6, .32, .83, .43], r'\mathbf{A}_2 = '+body+'.')]:
            atoms.append(dict(id=name, group=name, page=0, kind=kind,
                role='text' if kind=='text' else 'equation',
                block_type='text' if kind=='text' else 'equation', content=content,
                length=len(content), bbox=box, extraction_method='native'))
        if defect=='ocr': atoms[2]['extraction_method']='ocr'
        if defect=='page': atoms[3]['page']=1
        if defect=='caption': atoms[2]['role']='image_caption'
        if defect=='panel': atoms[1]['source_panel']={'id':'panel'}
        if defect=='overlap': atoms[2]['bbox'][0]=.42
        if defect=='off_row': atoms[2]['bbox'][1:4:2]=[.15,.18]
        if defect=='tag':
            atoms[3]['content']+=r'\tag{1}'
            atoms[3]['length']=len(atoms[3]['content'])
        if defect=='no_column': atoms[0]['bbox']=[.1,.1,.15,.15]
        if defect=='shared_group': atoms[2]['group']='left'
        return SourceIndex(dict(atoms=atoms, source_pdf=str(path), source_page_count=1))

    def test_original_baselines_bind_connector_and_preserve_every_source_byte(self):
        for word, translated in [('and','和'), ('or','或'), ('and','and')]:
            with self.subTest(word=word, translated=translated), tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name), word=word, translated=translated)
                before=deepcopy(index.source)
                row, = native_connected_math_rows(index, DECISIONS)
                self.assertEqual(row['native_connector'], word)
                self.assertEqual([c['atom'] for c in row['cells']], ['left','connector','right'])
                self.assertEqual([row['lo'],row['hi']], [index.prefix[1], index.prefix[4]])
                self.assertEqual(index.source,before)

    def test_uncertain_words_geometry_boundaries_and_edits_abstain(self):
        for defect in ['ocr','page','caption','panel','overlap','off_row','tag','no_column',
                       'shared_group','missing_word','staggered','extra_equals','wrong_word',
                       'barrier','partial','skipped','edit','repair']:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),defect=defect,
                                  translated='或' if defect=='wrong_word' else '和')
                decisions=deepcopy(DECISIONS)
                if defect=='edit': decisions['corrections']=[dict(atom='connector')]
                if defect=='repair': decisions['formula_repairs']={'left':'x=1'}
                barriers=([index.prefix[2]] if defect=='barrier' else
                          [index.prefix[1]+1] if defect=='partial' else [])
                skipped=[(index.prefix[2],index.prefix[3],'excluded')] if defect=='skipped' else []
                self.assertEqual(native_connected_math_rows(index,decisions,barriers,skipped),[])

    def test_compiled_matrices_and_connector_share_baseline_and_all_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root)
            audit=write_project(index,DECISIONS,[],[],dict(title='并排矩阵',author=''),
                                load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(sum(r['method']=='native_connected_horizontal_math_row'
                                 for r in audit['source_order_layout']),1)
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                self.assertEqual(len(pdf),1)
                page=pdf[0];equals=page.search_for('=');word=page.search_for('和')
                self.assertEqual(len(equals),2)
                self.assertEqual(len(word),1)
                self.assertLess(abs(equals[0].y0-equals[1].y0),.3)
                self.assertLess(abs((word[0].y0+word[0].y1)/2-
                                    (equals[0].y0+equals[0].y1)/2),4)
                self.assertLess(equals[0].x1,word[0].x0)
                self.assertLess(word[0].x1,equals[1].x0)
                self.assertTrue(all('source-'+a['id'] in pdf.resolve_names() for a in index.atoms))
                # Two complete 7x7 matrices survive as searchable characters.
                text=page.get_text()
                self.assertEqual(text.count('0')+text.count('1'),99)  # 98 cells and A_1


if __name__=='__main__': unittest.main()
