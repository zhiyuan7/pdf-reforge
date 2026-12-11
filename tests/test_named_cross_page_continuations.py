from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from tests import test_cross_page_citations as fixtures


class NamedCrossPageContinuationTests(unittest.TestCase):
    def source(self, root, **changes):
        return fixtures.CrossPageCitationTests().source(root, **{
            'prefix':'The analysis of these results eventually led to the',
            'suffix':'Adam optimizer, which provides a stable update.',
            **changes})

    def test_native_article_and_named_relative_clause_allow_reviewed_continuation(self):
        for figure in (False, True):
            with self.subTest(figure=figure), TemporaryDirectory() as name:
                index=self.source(Path(name),figure=figure)
                # A translated terminal full stop cannot manufacture the
                # English evidence or prevent a proven original continuation.
                index.atoms[0].update(content='这促成了。',length=5)
                before=deepcopy(index.source)
                rows=cross_figure_prose(index,pages=[1,2,3])
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]['right'],'right')
                self.assertEqual(cross_figure_prose(index),[])
                self.assertEqual(index.source,before)

    def test_complete_sentences_unrelated_capitals_and_real_indents_abstain(self):
        for changes in [dict(prefix='The previous detailed explanation is complete.'),
                        dict(prefix='The authors discuss another promising approach'),
                        dict(prefix='The gentle tone and quiet temperature should soothe'),
                        dict(suffix='Another paragraph starts here.'),
                        dict(suffix='Adam optimizer performs stable updates.'),
                        dict(indent=14)]:
            with self.subTest(changes=changes),TemporaryDirectory() as name:
                index=self.source(Path(name),**changes)
                self.assertEqual(cross_figure_prose(index,pages=[1,2,3]),[])


if __name__=='__main__':unittest.main()
