"""One serialized image group still owns distinct lateral and axis captions."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_lateral import side_caption_rows


class BundledLateralCaptionTests(unittest.TestCase):
    def source(self, root, first=True, note=True, bold=True, label='3.8'):
        path=root/'source.pdf';asset=root/'plot.png'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            p.draw_rect((60,160,270,280),fill=(.8,.9,.9))
            p.insert_text((310,170),'Figure '+label,fontname='hebo' if bold else 'helv',fontsize=10)
            p.insert_text((310,185),'Complete original caption.',fontsize=10)
            p.insert_text((80,294),'Horizontal quantity',fontsize=10)
            p.get_pixmap(clip=(60,160,270,280)).save(asset);pdf.save(path)
        def atom(identifier,kind,role,content,box):
            return dict(id=identifier,group='figure',kind=kind,role=role,content=content,
                length=len(content) if content else 1,page=0,bbox=box,
                block_type='chart',extraction_method='ocr')
        image=atom('plot','image','chart_body','',[.1,.2,.45,.35]);image['asset']=str(asset)
        caption=atom('caption','text','chart_caption','图'+label+' 完整侧置图注。',[.515,.2,.86,.27])
        label=atom('axis','text','chart_footnote','横轴数量',[.13,.352,.4,.37])
        pictures=[image,*([label] if note else [])]
        return SourceIndex(dict(source_pdf=str(path),source_page_count=1,
            atoms=[caption,*pictures] if first else [*pictures,caption]))

    def test_appendix_number_needs_the_same_live_bold_source_label(self):
        for label in ['B.2', 'A.10.3']:
            with self.subTest(label=label),tempfile.TemporaryDirectory() as name:
                i=self.source(Path(name),label=label);before=deepcopy(i.source)
                row,=side_caption_rows(i,pages=[1])
                self.assertEqual(row['source_label'],'Figure '+label)
                self.assertEqual(i.source,before)
                i.atoms[0]['content']='图C.2 完整侧置图注。'
                self.assertEqual(side_caption_rows(i,pages=[1]),[])
        with tempfile.TemporaryDirectory() as name:
            i=self.source(Path(name),label='B.2',bold=False)
            self.assertEqual(side_caption_rows(i,pages=[1]),[])

    def test_orders_with_and_without_axis_preserve_source(self):
        for first in [False,True]:
            for note in [False,True]:
                with self.subTest(first=first,note=note),tempfile.TemporaryDirectory() as name:
                    i=self.source(Path(name),first,note);before=deepcopy(i.source)
                    row,=side_caption_rows(i,pages=[1])
                    self.assertEqual(row['caption_atoms'],['caption'])
                    self.assertEqual(row['image'],'plot')
                    self.assertEqual((row['lo'],row['hi']),(0,i.prefix[-1]))
                    self.assertEqual(bool(row.get('image_note_range')),note)
                    self.assertEqual(i.source,before)

    def test_source_proof_scope_axis_ownership_and_conflicts_are_required(self):
        for defect in ['scope','bold','edit','registry','exclusion','role','far','wide',
                       'long','prose','unknown','middle','second','number','overlap']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                i=self.source(Path(name),bold=defect!='bold');caption,image,note=i.atoms
                if defect=='role':note['role']='chart_caption'
                if defect=='far':note['bbox']=[.13,.4,.4,.42]
                if defect=='wide':note['bbox'][2]=.6
                if defect=='long':note['content']='横'*61
                if defect=='prose':note['content']='正文。'
                if defect=='unknown':note['recovery_issue']='unverified'
                if defect=='middle':i=SourceIndex({**i.source,'atoms':[caption,note,image]})
                if defect=='second':i=SourceIndex({**i.source,'atoms':[caption,image,note,dict(image,id='second')]})
                if defect=='number':caption['content']='图3.9 完整图注'
                if defect=='overlap':caption['bbox'][0]=.4
                conflict=[dict(lo=0,hi=i.prefix[-1],kind='section')]
                self.assertEqual(side_caption_rows(i,pages=[] if defect=='scope' else [1],
                    changed=['axis'] if defect=='edit' else [],
                    registry=conflict if defect=='registry' else [],
                    exclusions=conflict if defect=='exclusion' else []),[])

    def test_compiled_axis_stays_under_image_and_caption_beside_it(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);i=self.source(root);project=root/'latex'
            audit=write_project(i,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_figure_order_pages=[1]),[],[],dict(title='图文归属',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();self.assertEqual(len({names['source-'+a['id']]['page'] for a in i.atoms}),1)
                p=pdf[names['source-plot']['page']];image=p.get_image_info()[0]['bbox']
                caption,=p.search_for('完整侧置图注');axis,=p.search_for('横轴数量')
                self.assertGreater(caption.x0,image[2]);self.assertLess(caption.y0,image[3])
                self.assertGreater(axis.y0,image[3]);self.assertGreaterEqual(axis.x0,image[0])
                self.assertLessEqual(axis.x1,image[2])
                self.assertEqual(''.join(p.get_text() for p in pdf).count('横轴数量'),1)
