"""A reviewed single OCR corner label stays with the original figure ink."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.image_rows import recover_horizontal_images
from book_pipeline.publishing.latex import write_project


class CornerPanelLabelsTests(unittest.TestCase):
    def source(self, root, defect='none'):
        source = root/'source.pdf'
        with pymupdf.open() as pdf:
            p = pdf.new_page(width=500, height=700)
            if defect != 'raster':
                p.insert_text((100, 330), 'Figure 4.2 Complete caption.')
            # Filled a-like glyph and separate parenthesis: the image box
            # bisects the latter while OCR serializes only the first letter.
            if defect != 'no_ink':
                p.draw_rect((87, 152, 92, 159), fill=(0,0,0))
                p.draw_rect((98, 149, 101, 162), fill=(0,0,0))
            p.draw_rect((105,165,390,300), fill=(.2,.5,.8))
            pdf.save(source)
            p.get_pixmap(clip=pymupdf.Rect(100,150,400,305)).save(root/'image.png')
        def atom(identifier, kind, text, box):
            return dict(id=identifier, group='figure', page=0, kind=kind,
                role='image_body' if kind=='image' else 'image_caption',block_type='image',
                content=text,length=max(1,len(text)),bbox=box,extraction_method='ocr')
        atoms = [atom('label','text','a',[.17,148/700,.205,164/700]),
                 atom('image','image','',[.2,150/700,.8,305/700]),
                 atom('caption','text','图4.2 这是完整的可搜索中文图注。',[.2,.45,.8,.49])]
        atoms[1]['asset'] = str(root/'image.png')
        if defect == 'word': atoms[0]['content']='analysis'
        if defect == 'far': atoms[0]['bbox']=[.1,.2,.13,.22]
        if defect == 'above': atoms[0]['bbox']=[.17,.18,.205,.20]
        if defect == 'unknown': atoms[1]['extraction_method']='other'
        if defect == 'noncaption': atoms[0]['role']='text'
        if defect == 'overlap':
            extra=deepcopy(atoms[0]);extra.update(id='other',group='body',role='text');atoms.append(extra)
        return SourceIndex(dict(source_pdf=str(source),source_page_count=1,atoms=atoms,
                                translation=dict(provider='deepseek')))

    def test_complete_label_pixels_caption_search_and_source_anchors(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);index=self.source(root);before=deepcopy(index.source)
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_vector_label_pages=[1],reviewed_figure_order_pages=[1]),[],[],dict(title='Corner label',author=''),
                {**load_config(),'float_assets':True},root/'latex',sample_mode=True)
            row=next(r for r in audit['source_order_layout'] if r.get('reviewed_corner_panel_label'))
            self.assertEqual(row['members'],['label','image'])
            self.assertEqual(row['native_caption_members'],['caption'])
            self.assertLess(row['bbox'][0],87/500)
            pix=pymupdf.Pixmap(row['asset']);b=row['bbox']
            for x,y in [(89,155),(99,154)]:
                px=round((x/500-b[0])/(b[2]-b[0])*pix.width)
                py=round((y/700-b[1])/(b[3]-b[1])*pix.height)
                self.assertLess(sum(pix.pixel(px,py)[:3]),100)
            tex=''.join(p.read_text() for p in (root/'latex/chapters').glob('*.tex'))
            self.assertNotIn('\n\\centering a',tex)
            self.assertEqual(tex.count('这是完整的可搜索中文图注。'),1)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(len({names['source-'+a['id']]['page'] for a in index.atoms}),1)
                self.assertEqual(sum(p.get_text().count('这是完整的可搜索中文图注。') for p in pdf),1)
                self.assertEqual(sum(len(p.get_image_info()) for p in pdf),1)
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(index.source,before)

    def test_unreviewed_or_ambiguous_corner_labels_remain_searchable_text(self):
        for defect in ['unreviewed','raster','no_ink','word','far','above','unknown',
                       'noncaption','overlap','edit','registry','no_caption']:
            with self.subTest(defect=defect),TemporaryDirectory() as directory:
                root=Path(directory);index=self.source(root,defect)
                if defect=='no_caption':
                    index=SourceIndex(dict(index.source,atoms=index.atoms[:-1]))
                before=deepcopy(index.source)
                registry=[dict(kind='theorem',lo=0,hi=index.prefix[1])] if defect=='registry' else []
                rows=recover_horizontal_images(index,registry,root/'latex',
                    ['label'] if defect=='edit' else [],reviewed_pages=[] if defect=='unreviewed' else [1])
                self.assertFalse(any(r.get('reviewed_corner_panel_label') for r in rows.values()))
                self.assertEqual(index.source,before)


if __name__ == '__main__':
    unittest.main()
