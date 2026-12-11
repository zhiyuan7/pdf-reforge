"""Glossary overlap diagnostics retain source text and genuine repetitions."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.formula_prose_review import formula_prose_issues


class GlossarySuffixReviewTests(unittest.TestCase):
    def index(self, parts, role='text', glossary=None):
        return SourceIndex(dict(translation=dict(glossary=glossary or {
            'mixture of gaussians': '高斯混合模型'}), atoms=[dict(
                id=f'a{n}', group='body', page=0, kind=kind, role=role,
                block_type='text', content=text, length=len(text))
                for n, (kind, text) in enumerate(parts)]))

    def test_expanded_suffix_across_prose_leaves_is_only_a_candidate(self):
        index = self.index([('text', '推导高斯混合'), ('text', '模型模型的算法。')])
        before = deepcopy(index.source)
        row, = formula_prose_issues(index)
        self.assertEqual(row['quote'], '高斯混合模型模型')
        self.assertEqual(row['repeated_suffix'], '模型')
        self.assertEqual(row['reasons'], ['possible_repeated_glossary_suffix'])
        self.assertEqual(index.source, before)
        self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
            start_offset=0, end_offset=4, replacement='模型')]), [])

    def test_no_guessing_across_math_roles_groups_or_punctuation(self):
        for parts in [[('text', '高斯混合模型。模型')],
                      [('text', '高斯混合模型'), ('math', 'x'), ('text', '模型')],
                      [('text', '普通模型模型')], [('text', '高斯混合模型')]]:
            self.assertEqual(formula_prose_issues(self.index(parts)), [])
        for role in ['code_body', 'header', 'aside_text', 'image_body']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '高斯混合模型模型')], role)), [])
        index = self.index([('text', '高斯混合模型'), ('text', '模型')])
        index.atoms[-1]['group'] = 'another'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_longest_overlap_is_reported_once_and_real_repetition_is_not_deleted(self):
        index = self.index([('text', '概率分布函数分布函数与概率分布函数分布函数')],
            glossary={'distribution function': '概率分布函数', 'other': '分布函数',
                      'short': '模型', 'mixed': 'REINFORCE算法'})
        before = deepcopy(index.source)
        rows = formula_prose_issues(index)
        self.assertEqual([r['repeated_suffix'] for r in rows], ['分布函数', '分布函数'])
        self.assertEqual(index.source, before)

    def test_mixed_script_names_and_titles_keep_repeated_type_nouns_visible_for_review(self):
        for role in ['text', 'paragraph_title', 'doc_title', 'image_caption']:
            index = self.index([('text', 'Spectral分类器分类器')], role,
                               glossary={'spectral classifier': 'Spectral分类器'})
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertEqual(row['quote'], 'Spectral分类器分类器')
            self.assertEqual(row['repeated_suffix'], '分类器')
            self.assertEqual(index.source, before)
            self.assertNotIn('replacement', row)
        for text in ['Spectral分类器', 'Spectral分类器。分类器', 'Other分类器分类器']:
            self.assertEqual(formula_prose_issues(self.index([('text', text)],
                glossary={'spectral classifier': 'Spectral分类器'})), [])
        self.assertEqual(formula_prose_issues(self.index([('text', 'Spectral分类器分类器')],
            role='header', glossary={'spectral classifier': 'Spectral分类器'})), [])


if __name__ == '__main__':
    unittest.main()
