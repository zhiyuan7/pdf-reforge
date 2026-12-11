"""A live hanging list marker must not widen a cross-page text column."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.latex import write_project


class HangingBulletCrossPageTests(unittest.TestCase):
    def source(self, root, defect='none', note=False):
        path = root/'original.pdf'
        width, size = 280, 10
        content_left = 75 if defect == 'wide_marker_gap' else 53
        right_left = 90
        atoms = []
        with pymupdf.open() as pdf:
            for _ in range(2):
                pdf.new_page(width=500, height=700)

            def line(page, x, y, text, justify=False):
                words = text.split()
                natural = pymupdf.get_text_length(text, fontsize=size)
                gap = pymupdf.get_text_length(' ', fontsize=size)
                if justify:
                    gap += (width-natural)/(len(words)-1)
                for word in words:
                    pdf[page].insert_text((x, y), word, fontsize=size)
                    x += pymupdf.get_text_length(word, fontsize=size)+gap

            if defect != 'translated_marker_only':
                pdf[0].insert_text((40, 550), '·', fontsize=size)
            line(0, content_left, 550, 'Deployment: Models are trained on web data.')
            line(0, content_left+(8 if defect == 'misaligned_tail' else 0), 564,
                 'However, when generated outputs are published'+('.' if defect == 'sentence_end' else ''), True)
            line(1, right_left+(8 if defect == 'new_paragraph' else 0), 260,
                 'online, the training data for future models is degraded.', True)
            line(1, right_left, 274, 'This may reinforce existing bias.')
            if note:
                pdf[0].insert_text((370,564),'Problem 2.3',fontsize=8,color=(.2,.45,.6))
            pdf.save(path)
        for key, pg, box, text in [
            ('left', 0, [40/500, 539.25/700, (content_left+width)/500, 567/700],
             ('' if defect == 'native_marker_only' else '• ')+'部署：模型使用网络数据训练，然而当生成的模型输出被'),
            ('right', 1, [right_left/500, 249.25/700,
                          (right_left+width+(30 if defect == 'different_column' else 0))/500, 277/700],
             '发布到网上时，未来训练数据的质量会下降。')]:
            atoms.append(dict(id=key,group=key,page=pg,kind='text',role='text',block_type='text',
                content=text,length=len(text),bbox=box,extraction_method='native'))
        image = root/'figure.png'
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,120,70), False)
        pix.clear_with(180);pix.save(image)
        figure = dict(id='figure',group='figure',page=1,kind='image',role='image_body',
            block_type='image',content='',length=1,asset=str(image),bbox=[.18,.1,.74,.2],
            extraction_method='native')
        caption = dict(id='caption',group='caption',page=1,kind='text',role='image_caption',
            block_type='image',content='完整图注。',length=5,bbox=[.18,.22,.74,.24],
            extraction_method='native')
        aside=dict(id='note',group='note',page=0,kind='text',role='aside_text',
            block_type='aside_text',content='习题2.3',length=5,bbox=[.74,553.25/700,.88,567/700],
            extraction_method='native')
        return SourceIndex(dict(source_pdf=str(path),source_page_count=2,
            atoms=[atoms[0],*([aside] if note else []),figure,caption,atoms[1]],
            translation=dict(target_language='zh')))

    def test_only_live_marker_and_aligned_multiline_text_prove_column(self):
        for defect in ['none','unreviewed','translated_marker_only','native_marker_only',
                       'wide_marker_gap','misaligned_tail','new_paragraph','different_column','sentence_end']:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index = self.source(Path(name), defect); before = deepcopy(index.source)
                rows = cross_figure_prose(index,pages=None if defect=='unreviewed' else [1,2])
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    self.assertAlmostEqual(rows[0]['source_hanging_bullet']['text_left'],53)
                    self.assertEqual(rows[0]['figures'],['figure'])
                    for atom in ['left','right','figure']:
                        self.assertEqual(cross_figure_prose(index,pages=[1,2],changed=[atom]),[])
                    self.assertEqual(cross_figure_prose(index,pages=[1]),[])
                self.assertEqual(index.source,before)

    def test_searchable_pdf_keeps_whole_bullet_before_figure_and_complete_caption(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='列表续句',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                text=''.join(''.join(p.get_text().split()) for p in pdf)
                self.assertEqual(text.count('部署：模型使用网络数据训练，然而当生成的模型输出被发布到网上时，未来训练数据的质量会下降。'),1)
                self.assertEqual(text.count('•'),1)
                self.assertEqual(text.count('完整图注。'),1)
                names=pdf.resolve_names()
                self.assertTrue({'source-'+a['id'] for a in index.atoms}<=names.keys())
                def point(key):
                    loc=names['source-'+key]
                    return loc['page'],(pymupdf.Point(loc['to'])*pdf[loc['page']].transformation_matrix).y
                self.assertLessEqual(point('left'),point('right'))
                self.assertLess(point('right'),point('figure'))
                self.assertLess(point('figure'),point('caption'))

    def test_continued_list_inside_margin_box_keeps_hanging_indent(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root,note=True);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='列表旁注',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            rows=audit['source_order_layout']
            self.assertTrue(any(r['method']=='source_list_inside_side_note' for r in rows),rows)
            self.assertTrue(any(r['method']=='native_sentence_across_figures' for r in rows))
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();p=pdf[names['source-left']['page']]
                self.assertEqual(names['source-left']['page'],names['source-note']['page'])
                self.assertEqual(names['source-left']['page'],names['source-right']['page'])
                text=''.join(p.get_text().split())
                self.assertIn('部署：模型使用网络数据训练，然而当生成的模型输出被发布到网上时，未来训练数据的质量会下降。',text)
                self.assertEqual(text.count('•'),1)
                self.assertEqual(text.count('习题2.3'),1)
                # Source anchors and font switches can split extraction
                # blocks inside a line. Compare live glyph baselines in the
                # whole body region, excluding the independent outer note.
                top=p.search_for('部署：')[0].y0
                bottom=p.search_for('完整图注。')[0].y0
                note_left=p.search_for('习题2.3')[0].x0
                lines={}
                for block in p.get_text('rawdict')['blocks']:
                    for line in block.get('lines',[]):
                        for span in line['spans']:
                            for char in span['chars']:
                                if ('\u3400'<=char['c']<='\u9fff'
                                        and top-.5<=char['bbox'][1]<char['bbox'][3]<bottom
                                        and char['origin'][0]<note_left-1):
                                    lines.setdefault(round(char['origin'][1],1),[]).append(char['origin'][0])
                self.assertGreaterEqual(len(lines),2)
                lefts=[min(xs) for xs in lines.values()]
                self.assertLess(max(lefts)-min(lefts),1)


if __name__=='__main__':
    unittest.main()
