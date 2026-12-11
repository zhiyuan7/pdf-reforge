"""Queued figures must not interrupt an intact mixed text/math paragraph."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class SamePageFigureProseTests(unittest.TestCase):
    def test_pdf_drains_both_figures_before_complete_mixed_paragraph(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            atoms = []
            rows = [
                ('before', 'before', 0, 'text', 'text', '前文用于说明模型的训练与取样过程。' * 32, [.15,.2,.78,.8]),
                ('first', 'first', 1, 'image', 'image_body', '', [.15,.17,.78,.33]),
                ('caption1', 'caption1', 1, 'text', 'image_caption', '图1 第一组完整图像及其说明。', [.2,.36,.73,.41]),
                ('second', 'second', 1, 'image', 'image_body', '', [.15,.44,.78,.56]),
                ('caption2', 'caption2', 1, 'text', 'image_caption', '图2 第二组完整图像及其说明。', [.2,.58,.73,.63]),
                ('prose-start', 'prose', 1, 'text', 'text', '一种常见情况是模型只表示部分数据。这种现象的极端版本会完全忽略潜在变量', [.15,.69,.78,.76]),
                ('vector', 'prose', 1, 'math', 'text', r'\mathbf{z}', [.15,.69,.78,.76]),
                ('prose-end', 'prose', 1, 'text', 'text', '，并将样本映射到少数点上；完整说明至此结束。', [.15,.69,.78,.76]),
            ]
            for key, group, page, kind, role, text, box in rows:
                atom = dict(id=key, group=group, page=page, kind=kind, role=role,
                    block_type='image' if kind=='image' else ('text' if group=='prose' else role),
                    content=text, length=max(1,len(text)), bbox=box, extraction_method='native')
                if kind=='image':
                    asset=root/(key+'.png')
                    pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.Rect(0,0,600,160 if key=='first' else 120),0)
                    pix.clear_with(235);pix.save(asset);atom['asset']=str(asset)
                atoms.append(atom)
            index=SourceIndex(dict(atoms=atoms,source_page_count=2))
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_figure_order_pages=[2]),[],[],dict(title='图后完整段落',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            proof,=[r for r in audit['source_order_layout'] if r['method']=='reviewed_source_figure_before_prose']
            self.assertEqual(proof['following'],'prose-start')
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                def position(key):
                    r=names['source-'+key]
                    return r['page'],(pymupdf.Point(r['to'])*pdf[r['page']].transformation_matrix).y
                ordered=[position(k) for k in ('first','caption1','second','caption2','prose-start','vector','prose-end')]
                self.assertEqual(ordered,sorted(ordered))
                self.assertEqual(len({position(k)[0] for k in ('prose-start','vector','prose-end')}),1)
                text=''.join(page.get_text() for page in pdf)
                self.assertIn('完整说明至此结束',text)
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())


if __name__=='__main__':unittest.main()
