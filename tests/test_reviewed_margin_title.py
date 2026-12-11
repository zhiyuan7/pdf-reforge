"""Short, explicitly reviewed sidebar titles retain their word boundary."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import Renderer


class ReviewedMarginTitleTests(unittest.TestCase):
    def renderer(self, root, title='向量范数', role='aside_text', rows=None):
        text='附录 B.3.2 向量范数'
        atom=dict(id='note',group='note',page=0,kind='text',role=role,block_type=role,
                  content=text,length=len(text),bbox=[.05,.5,.18,.55])
        decisions=dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
            reviewed_side_note_owners=rows if rows is not None else [dict(
                note_group='note',main_group='body',unbroken_title=title,evidence='Original page and exact translated title reviewed')])
        return Renderer(SourceIndex(dict(atoms=[atom],source_page_count=1)),decisions,[],[],root)

    def test_exact_reviewed_title_is_unbroken_and_source_is_unchanged(self):
        with TemporaryDirectory() as directory:
            renderer=self.renderer(Path(directory));atom=renderer.index.atoms[0]
            before=deepcopy(renderer.index.source)
            tex=renderer.caption_tex([(atom,0,atom['length'])])
            self.assertIn(r'\mbox{向量范数}',tex)
            self.assertIn('附录 B.3.2 ',tex)
            self.assertEqual(renderer.index.source,before)
            bounds=[0,atom['length']]
            row=dict(method='explicit_geometric_side_note',main_range=bounds,
                     note_ranges=[bounds],note_colors=[[.2,.4,.6]],
                     widths=[.8,.15],main_left=False)
            self.assertIn(r'\mbox{向量范数}',renderer.wrapped_figure_tex(row))

    def test_unreviewed_other_group_and_partial_title_stay_in_ordinary_flow(self):
        with TemporaryDirectory() as directory:
            for rows in [[],[dict(note_group='other',unbroken_title='向量范数')]]:
                renderer=self.renderer(Path(directory),rows=rows);a=renderer.index.atoms[0]
                self.assertNotIn(r'\mbox{',renderer.caption_tex([(a,0,a['length'])]))
            renderer=self.renderer(Path(directory));a=renderer.index.atoms[0]
            self.assertNotIn(r'\mbox{',renderer.caption_tex([(a,0,a['length']-1)]))

    def test_invalid_or_ambiguous_explicit_review_fails_closed(self):
        with TemporaryDirectory() as directory:
            for title,role in [('不存在','aside_text'),(True,'aside_text'),
                               (r'\input{x}','aside_text'),('向量范数','image_caption')]:
                renderer=self.renderer(Path(directory),title=title,role=role);a=renderer.index.atoms[0]
                with self.assertRaises(ValueError):renderer.caption_tex([(a,0,a['length'])])
            row=dict(note_group='note',unbroken_title='向量范数')
            renderer=self.renderer(Path(directory),rows=[row,row]);a=renderer.index.atoms[0]
            with self.assertRaises(ValueError):renderer.caption_tex([(a,0,a['length'])])
