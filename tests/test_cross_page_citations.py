from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from tests import test_cross_figure_prose as fixtures


class CrossPageCitationTests(unittest.TestCase):
    def source(self, root, *, prefix='Applications include text (Smith et al.,', suffix='2018; Jones et al., 2020).', indent=0, figure=False):
        index = fixtures.CrossFigureProseTests().source(root, plain=not figure)
        path = root/'citation.pdf'
        right = next(a for a in index.atoms if a['id']=='right')
        width = pymupdf.get_text_length(prefix, fontsize=10)
        with pymupdf.open(index.source['source_pdf']) as pdf:
            for a,text,x,y in [(index.atoms[0],prefix,40,530),
                               (right,suffix,40+indent,260 if figure else 130)]:
                page=pdf[a['page']]
                page.add_redact_annot(pymupdf.Rect(0,y-15,500,y+10));page.apply_redactions()
                page.insert_text((x,y),text,fontsize=10)
                # Both boxes retain the same witnessed column, as in extraction.
                a.update(content=text,length=len(text),bbox=[.08,(y-10.75)/700,(40+width)/500,(y+3)/700])
            pdf.save(path)
        return SourceIndex(dict(index.source,source_pdf=str(path)))

    def test_year_continues_only_live_unclosed_author_date_citation(self):
        for figure in (False,True):
            for suffix in ('2018; Jones et al., 2020).','2018).','2018a).'):
                with self.subTest(figure=figure,suffix=suffix),TemporaryDirectory() as name:
                    index=self.source(Path(name),suffix=suffix,figure=figure)
                    before=deepcopy(index.source)
                    rows=cross_figure_prose(index,pages=[1,2,3])
                    self.assertEqual(len(rows),1)
                    self.assertEqual(rows[0]['right'],'right')
                    self.assertEqual(index.source,before)
                    self.assertEqual(cross_figure_prose(index),[])

    def test_numbers_closed_citations_indents_and_unreviewed_pages_abstain(self):
        for changes in [dict(prefix='Applications include text by Smith et al.,'),
                        dict(prefix='Applications include text (Smith et al.)'),
                        dict(suffix='2018. Start a numbered item.'),
                        dict(suffix='17) Start a numbered item.'),dict(indent=14)]:
            with self.subTest(changes=changes),TemporaryDirectory() as name:
                index=self.source(Path(name),**changes)
                self.assertEqual(cross_figure_prose(index,pages=[1,2,3]),[])
        with TemporaryDirectory() as name:
            index=self.source(Path(name))
            self.assertEqual(cross_figure_prose(index,pages=[1]),[])
            # Translation inventing parentheses cannot supply source evidence.
            index.atoms[0].update(content='译文（',length=3)
            index.source['translation']=dict(target_language='zh')
            self.assertEqual(len(cross_figure_prose(SourceIndex(index.source),pages=[1,2])),1)


if __name__=='__main__':unittest.main()
