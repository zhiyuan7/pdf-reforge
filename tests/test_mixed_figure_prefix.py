"""An independently reviewed prose tail must not belong to a figure's box."""
from copy import deepcopy
import unittest
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.figure_captions import reviewed_mixed_figure_prefix


class MixedFigurePrefixTests(unittest.TestCase):
    def index(self, defect=None):
        rows=[('image','image_body','',[.2,.17,.4,.32]),
              ('text','image_caption','图4.2 完整图注。',[.49,.18,.77,.26]),
              ('text','text','习题4.3 证明：',[.15,.35,.36,.37])]
        if defect=='below_caption':rows[1]=(*rows[1][:3],[.2,.33,.77,.37]);rows[2]=(*rows[2][:3],[.15,.40,.77,.43])
        if defect=='caption_tail':rows[2]=(rows[2][0],'image_caption',*rows[2][2:])
        if defect=='overlap':rows[2]=(*rows[2][:3],[.15,.30,.36,.32])
        if defect=='gap':rows[2]=(*rows[2][:3],[.15,.60,.36,.63])
        if defect=='side':rows[2]=(*rows[2][:3],[.49,.35,.77,.37])
        if defect=='far_caption':rows[1]=(*rows[1][:3],[.49,.55,.77,.59])
        if defect=='second_image':rows[2]=('image','image_body','',[.15,.35,.36,.37])
        atoms=[dict(id=f'a{n}',group='g',page=0,kind=k,role=role,content=text,
                    length=len(text) or 1,bbox=box,extraction_method='native')
               for n,(k,role,text,box) in enumerate(rows)]
        if defect=='page':atoms[-1]['page']=1
        if defect=='unknown':atoms[0]['extraction_method']='unknown'
        if defect=='recovery':atoms[1]['recovery_issue']='unresolved'
        return SourceIndex(dict(atoms=atoms))

    def test_prefix_stops_before_prose_without_changing_roles_or_anchors(self):
        for defect in (None,'below_caption'):
            index=self.index(defect);before=deepcopy(index.source)
            row=reviewed_mixed_figure_prefix(index,index.atoms,pages=[1])
            self.assertEqual(row['hi'],index.prefix[2])
            self.assertEqual(row['body_range'],index.prefix[2:4])
            self.assertEqual(index.source,before)
            for a in index.atoms:a['extraction_method']='ocr'
            self.assertIsNotNone(reviewed_mixed_figure_prefix(index,index.atoms,pages=[1]))

    def test_unreviewed_ambiguous_geometry_roles_or_edits_abstain(self):
        for defect in ['caption_tail','overlap','gap','side','far_caption','second_image','page','unknown','recovery']:
            index=self.index(defect)
            self.assertIsNone(reviewed_mixed_figure_prefix(index,index.atoms,pages=[1]),defect)
        index=self.index()
        self.assertIsNone(reviewed_mixed_figure_prefix(index,index.atoms))
        for a in index.atoms:
            self.assertIsNone(reviewed_mixed_figure_prefix(index,index.atoms,pages=[1],changed=[a['id']]))

    def test_renderer_closes_figure_box_before_independent_body(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import pymupdf
        from book_pipeline.config import digest
        from book_pipeline.publishing.latex import Renderer
        with TemporaryDirectory() as directory:
            root=Path(directory);index=self.index()
            image=root/'figure.png'
            pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.IRect(0,0,80,60),False)
            pix.clear_with(128);pix.save(image)
            for a in index.atoms:a['block_type']='image'
            index.atoms[0].update(asset=str(image),asset_sha256=digest(image))
            output=root/'render';output.mkdir()
            renderer=Renderer(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_figure_order_pages=[1]),[],[],output,dict(float_assets=True))
            tex=''.join(renderer.render())
            self.assertLess(tex.index('完整图注'),tex.index(r'\end{minipage}'))
            self.assertLess(tex.index(r'\end{minipage}'),tex.index('习题4.3'))
            self.assertNotIn(r'\begin{figure}',tex)
            self.assertEqual(set(renderer.source_anchors),{'a0','a1','a2'})
            self.assertEqual([r['method'] for r in renderer.source_order_layout
                if r['method']=='reviewed_mixed_figure_prefix'],['reviewed_mixed_figure_prefix'])
