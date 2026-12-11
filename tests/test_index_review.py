import unittest

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.index_review import index_review, index_term


def source(rows):
    return SourceIndex(dict(atoms=[dict(id=str(n), group=str(n), page=0,
        kind='text', role='index_entry', content=translated, length=len(translated),
        source_index=dict(original_text=original, ancestors=ancestors, locator=''))
        for n, (original, translated, ancestors) in enumerate(rows)]))


class IndexReviewTests(unittest.TestCase):
    def test_repeated_concept_with_same_locators_can_expose_wrong_daily_sense(self):
        index = source([('return, 10', '返回，10', []),
                        ('return, 10', '回报，10', ['reinforcement learning']),
                        ('return, 20', '返回，20', ['programming'])])
        report = index_review(index)
        self.assertEqual(len(report['conflicting_translations']), 1)
        self.assertEqual(report['conflicting_translations'][0]['original'], 'return, 10')
        self.assertEqual(len(report['conflicting_translations'][0]['entries']), 2)
        self.assertEqual(index.atoms[0]['content'], '返回，10')

    def test_reference_uses_root_target_over_unrelated_nested_word(self):
        report = index_review(source([('bias, 2', '偏置，2', ['network']),
            ('fairness, see bias', '公平，见偏置', [])]))
        self.assertEqual(report['cross_references'][0]['reasons'], ['source_target_missing_in_scope'])

    def test_exact_scoped_target_wins_over_global_sense(self):
        report = index_review(source([('value, 2', '数值，2', []),
            ('value, 3', '价值，3', ['learning']),
            ('worth, see value', '价值量，见价值', ['learning'])]))
        self.assertEqual(report['cross_references'][0]['target_names'], ['价值'])
        self.assertEqual(report['cross_references'][0]['reasons'], [])

    def test_english_target_and_same_chinese_alias_are_candidates(self):
        report = index_review(source([('unit, 2', '单元，2', []),
            ('U, see unit', 'U，见unit', []),
            ('cell, see unit', '单元，见单元', [])]))
        a, b = report['cross_references']
        self.assertEqual(a['reasons'], ['target_name_mismatch'])
        self.assertEqual(b['reasons'], ['translated_alias_collision'])

    def test_no_prefix_or_case_folded_target_guess(self):
        report = index_review(source([('Bias and fairness, 2', '偏见与公平，2', []),
            ('fairness, see bias', '公平，见偏见', [])]))
        self.assertEqual(report['cross_references'][0]['target_entries'], [])

    def test_ambiguous_target_and_see_also_relation(self):
        report = index_review(source([('unit, 1', '单元，1', []),
            ('unit, 2', '单位，2', []),
            ('cell, see also unit', '细胞，见单元', [])]))
        self.assertEqual(report['cross_references'][0]['reasons'],
                         ['target_translation_ambiguous', 'reference_relation_changed'])

    def test_current_correction_is_used_and_index_digits_are_not_locators(self):
        index = source([('unit, 1, 2–4', '单元，1，2–4', []),
            ('U, see unit', 'U，见unit', [])])
        row = index_review(index, [dict(atom='1', start_offset=3, end_offset=7, replacement='单元')])
        self.assertEqual(row['cross_references'][0]['reasons'], [])
        self.assertEqual(index_term('ℓ1'), 'ℓ1')
        self.assertEqual(index_term('ℓ1范数，1，2–4'), 'ℓ1范数')


if __name__ == '__main__':
    unittest.main()
