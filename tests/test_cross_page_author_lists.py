from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.ingestion.source import SourceIndex
from tests import test_cross_page_citations as fixtures


class CrossPageAuthorListTests(unittest.TestCase):
    def source(self, root, **changes):
        return fixtures.CrossPageCitationTests().source(root, **{
            'prefix': 'Recent reviews include Smith et al. (2018) and',
            'suffix': 'Jones et al. (2021). Other reviews also exist.', **changes})

    def test_reviewed_live_citations_continue_after_conjunction(self):
        for figure in (False, True):
            with self.subTest(figure=figure), TemporaryDirectory() as name:
                index = self.source(Path(name), figure=figure)
                translated = '最近的综述包括Smith等（2018）和'
                index.atoms[0].update(content=translated, length=len(translated))
                index = SourceIndex(index.source)
                before = deepcopy(index.source)
                rows = cross_figure_prose(index, pages=[1, 2, 3])
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]['right'], 'right')
                self.assertEqual(index.source, before)
                self.assertEqual(cross_figure_prose(index), [])

    def test_ordinary_conjunctions_new_sentences_and_indents_abstain(self):
        for changes in [dict(prefix='Recent reviews include Smith et al. (2018).'),
                        dict(prefix='Recent reviews include various papers and'),
                        dict(prefix='Recent reviews include Smith et al. (2018) or'),
                        dict(suffix='Jones describes a different approach.'),
                        dict(suffix='Jones et al. discuss another approach.'),
                        dict(indent=14)]:
            with self.subTest(changes=changes), TemporaryDirectory() as name:
                index = self.source(Path(name), **changes)
                self.assertEqual(cross_figure_prose(index, pages=[1, 2, 3]), [])


if __name__ == '__main__':
    unittest.main()
