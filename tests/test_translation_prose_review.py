from copy import deepcopy
import unittest

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.translation_prose_review import translation_prose_issues


class TranslationProseReviewTests(unittest.TestCase):
    tail = '网络输出后续词元的概率分布。可以选取概率最高的词元，也可以从此分布采样。'

    def index(self, values):
        return SourceIndex(dict(atoms=[dict(id=str(n), group=str(n), page=page,
            kind=kind, role=role, block_type=role, content=text, length=len(text))
            for n, (page, kind, role, text) in enumerate(values)]))

    def test_completed_fragment_repeats_neighbor_despite_different_prefixes(self):
        index = self.index([(0, 'text', 'text', '输入序列表示开始。'+self.tail),
                            (0, 'text', 'text', '序列开始）'+self.tail)])
        before = deepcopy(index.source)
        row, = translation_prose_issues(index)
        self.assertEqual(row['repeated_text'], self.tail)
        self.assertEqual((row['left_group'], row['right_group']), ('0', '1'))
        self.assertEqual(index.source, before)
        self.assertNotIn('replacement', row)

    def test_corrections_and_whitespace_are_respected(self):
        index = self.index([(0, 'text', 'paragraph', '前缀'+self.tail),
                            (1, 'text', 'paragraph', self.tail[:15]+'\n '+self.tail[15:]+'后续')])
        self.assertEqual(len(translation_prose_issues(index)), 1)
        self.assertEqual(translation_prose_issues(index, [dict(atom='0', start_offset=2,
            end_offset=len(index.atoms[0]['content']), replacement='')]), [])

    def test_short_phrases_and_internal_matches_are_not_continuation_candidates(self):
        for left, right in [('这是一个常见短语。', '这是一个常见短语。'),
                            (self.tail+'不同结尾', self.tail+'另一个结尾'),
                            ('English words repeated several times. '*4,)*2]:
            index = self.index([(0, 'text', 'text', left), (0, 'text', 'text', right)])
            self.assertEqual(translation_prose_issues(index), [])

    def test_structural_math_image_and_distant_page_boundaries_block(self):
        for kind, role in [('math', 'text'), ('image', 'image'), ('text', 'paragraph_title'),
                           ('text', 'header'), ('text', 'image_caption'), ('text', 'code_body')]:
            index = self.index([(0, 'text', 'text', self.tail),
                                (0, kind, role, self.tail), (0, 'text', 'text', self.tail)])
            self.assertEqual(translation_prose_issues(index), [])
        index = self.index([(0, 'text', 'text', self.tail), (2, 'text', 'text', self.tail)])
        self.assertEqual(translation_prose_issues(index), [])

    def test_same_source_repetitions_are_candidates_and_never_automatically_removed(self):
        index = self.index([(0, 'text', 'text', self.tail), (0, 'text', 'text', self.tail)])
        before = deepcopy(index.source)
        self.assertEqual(len(translation_prose_issues(index)), 1)
        self.assertEqual(index.source, before)


if __name__ == '__main__':
    unittest.main()
