"""Source glyphs at paragraph and illustration edges retain whole ownership."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.figure_recovery import recover_native_vector_labels


class BoundaryLabelTests(unittest.TestCase):
    def test_existing_image_overlap_does_not_hide_unowned_panel_label(self):
        for defect in ('none','growing_overlap','text_overlap'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root=Path(directory);source=root/'source.pdf'
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.draw_rect((200,220,300,320))
                    p.draw_rect((188,220,193,229),fill=(0,0,0))
                    pdf.save(source)
                plot=dict(id='plot',group='plot',page=0,kind='image',role='image_body',
                          block_type='image',content='',length=1,extraction_method='native',
                          bbox=[.4,220/700,.6,320/700])
                neighbor=dict(plot,id='neighbor',group='neighbor',
                              bbox=[.58,215/700,.8,330/700])
                if defect=='growing_overlap':neighbor['bbox']=[.39,230/700,.45,300/700]
                if defect=='text_overlap':neighbor.update(kind='text',role='text',content='Prose')
                result=recover_native_vector_labels(SourceIndex(dict(source_pdf=str(source),
                         atoms=[plot,neighbor])),root/'out')
                if defect!='none':self.assertNotIn('plot',result);continue
                b=result['plot']['bbox'];self.assertLessEqual(b[0],188/500)
                self.assertEqual(b[1:],plot['bbox'][1:])
                with pymupdf.open(source) as pdf:
                    pix=pymupdf.Pixmap(result['plot']['asset'])
                    x=int((190/500-b[0])/(b[2]-b[0])*pix.width)
                    y=int((224/700-b[1])/(b[3]-b[1])*pix.height)
                    self.assertLess(sum(pix.pixel(x,y)[:3]),100)

    def test_run_in_body_wrap_uses_verified_column_before_figure(self):
        for defect in ('none','not_bold','indent','punctuation'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root=Path(directory);source=root/'source.pdf'
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.insert_text((40,580),'Momentum:',fontsize=10,fontname='helv' if defect=='not_bold' else 'hebo')
                    p.insert_text((100,580),'An algorithm improves estimates',fontsize=10)
                    tail='and has a long filled line with further details and important context'
                    if defect=='punctuation':tail+='.'
                    p.insert_text((55 if defect=='indent' else 40,592),tail,fontsize=10)
                    edge=(55 if defect=='indent' else 40)+pymupdf.get_text_length(tail,fontsize=10)
                    p=pdf.new_page(width=500,height=700)
                    p.draw_rect((40,60,edge,180))
                    p.insert_text((40,220),'accelerates convergence of the process.',fontsize=10)
                    pdf.save(source)
                def atom(id,page,role,text,box):
                    return dict(id=id,group=id,page=page,kind='image' if role=='image_body' else 'text',
                                role=role,block_type='image' if role=='image_body' else role,
                                content=text,length=max(1,len(text)),extraction_method='native',
                                bbox=[v/(500 if i%2==0 else 700) for i,v in enumerate(box)])
                atoms=[atom('label',0,'paragraph_title','动量：',[40,569.25,96,583]),
                       atom('body',0,'text','算法的一部分',[100,569.25,edge,595]),
                       atom('figure',1,'image_body','',[40,60,edge,180]),
                       atom('continuation',1,'text','延续同一个句子。',[40,209.25,edge,223])]
                index=SourceIndex(dict(source_pdf=str(source),atoms=atoms))
                rows=cross_figure_prose(index,pages=[1,2])
                self.assertEqual(len(rows),1 if defect=='none' else 0)
                if rows:self.assertEqual(rows[0]['figures'],['figure'])

    def test_adjacent_outlined_glyphs_at_search_edge_are_complete_and_unique(self):
        for defect in ('none','wrong_baseline','owned_prose','ambiguous'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root=Path(directory);source=root/'source.pdf'
                with pymupdf.open() as pdf:
                    p=pdf.new_page(width=500,height=700)
                    p.draw_rect((270,220,390,310))
                    # The right glyph falls in the old 25pt halo; the left
                    # glyph sits just outside it. Both form one outlined label.
                    p.draw_rect((240,220,244,228),fill=(0,0,0))
                    p.draw_rect((246,240 if defect=='wrong_baseline' else 220,249,
                                 248 if defect=='wrong_baseline' else 228),fill=(0,0,0))
                    pdf.save(source)
                plot=dict(id='plot',group='plot',page=0,kind='image',role='image_body',block_type='image',
                          content='',length=1,extraction_method='native',bbox=[.54,220/700,.78,310/700])
                atoms=[plot]
                if defect=='owned_prose':
                    atoms.append(dict(plot,id='text',group='text',kind='text',role='text',
                                      content='Prose',length=5,bbox=[238/500,219/700,250/500,230/700]))
                if defect=='ambiguous':
                    atoms.append(dict(plot,id='other',group='other',bbox=[.4,220/700,.48,310/700]))
                rows=recover_native_vector_labels(SourceIndex(dict(source_pdf=str(source),atoms=atoms)),root/'out')
                if defect=='none':self.assertLess(rows['plot']['bbox'][0],240/500)
                elif defect=='wrong_baseline':
                    self.assertGreater(rows['plot']['bbox'][0],244/500)
                else:self.assertNotIn('plot',rows)
