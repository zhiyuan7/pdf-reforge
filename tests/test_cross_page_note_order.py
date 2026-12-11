from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from tests import test_cross_figure_prose as fixtures


class CrossPageNoteOrderTests(unittest.TestCase):
    def test_later_owned_note_before_first_body_line_does_not_block_or_move(self):
        with TemporaryDirectory() as name:
            index=fixtures.CrossFigureProseTests().source(Path(name),plain=True)
            aside=dict(index.atoms[1],id='aside',group='aside',role='aside_text',
                       block_type='aside_text',content='Exercise 4.7',length=12,bbox=[.8,.55,.95,.58])
            owner=dict(index.atoms[1],id='owner',group='owner',
                       content='A later paragraph owns the note.',length=32,bbox=[.08,.5,.7,.6])
            index=SourceIndex(dict(index.source,atoms=[index.atoms[0],aside,index.atoms[1],owner,index.atoms[-1]]))
            row=dict(method='explicit_geometric_side_note',lo=index.prefix[3],hi=index.prefix[4],
                     main_range=index.prefix[3:5],note_ranges=[index.prefix[1:3]],page=2)
            before=deepcopy(index.source)
            self.assertEqual(cross_figure_prose(index,pages=[1,2,3]),[])
            rows=cross_figure_prose(index,pages=[1,2,3],owned_notes=[row])
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['moved_range'],index.prefix[2:4])
            self.assertNotIn('continuation_note_owner_range',rows[0])
            self.assertEqual(index.source,before)
            # Unknown or differently located ownership remains an obstacle.
            for bad in [dict(row,page=3),dict(row,main_range=None),
                        dict(row,method='unverified_guess')]:
                self.assertEqual(cross_figure_prose(index,pages=[1,2,3],owned_notes=[bad]),[])


if __name__=='__main__':unittest.main()
