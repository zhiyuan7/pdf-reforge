"""A numeric token alone must not hide a dropped author attribution."""
import unittest

from book_pipeline.ingestion.translation import Translator, protect
from tests.test_auto_ingestion import Client


class TranslationCitationTests(unittest.TestCase):
    def test_parenthetical_and_narrative_authors_stay_bound_to_dates(self):
        source = ('BatchNorm (Dinh et al., 2016) and ActNorm '
                  '(Kingma & Dhariwal, 2018). Tomczak & Welling (2016) used $Q$.')
        text, values = protect(source)
        self.assertEqual(values, ['Dinh et al., 2016', 'Kingma & Dhariwal, 2018',
                                 'Tomczak & Welling (2016)', '$Q$'])
        self.assertEqual(text, 'BatchNorm (⟪KEEP_0⟫) and ActNorm (⟪KEEP_1⟫). '
                              '⟪KEEP_2⟫ used ⟪KEEP_3⟫.')
        client = Client(dict(items=[dict(id='a', text=
            '批归一化（⟪KEEP_0⟫）和ActNorm（⟪KEEP_1⟫）。⟪KEEP_2⟫使用⟪KEEP_3⟫。')], terms={}))
        result = Translator(client).translate([dict(id='a', text=source)])['a']
        for citation in values:
            self.assertEqual(result.count(citation), 1)

    def test_dropped_or_replaced_citation_is_rejected(self):
        for response in ['批归一化（2016）。', '批归一化。',
                         '批归一化（⟪KEEP_0⟫）（⟪KEEP_0⟫）。']:
            with self.subTest(response=response), self.assertRaises(ValueError):
                Translator(Client(dict(items=[dict(id='a', text=response)], terms={}))).translate(
                    [dict(id='a', text='BatchNorm (Dinh et al., 2016).')])

    def test_accents_particles_hyphens_suffixes_and_multiple_citations(self):
        source = ('Results (Köhler et al., 2020; Müller et al., 2019b; '
                  'Tabak & Vanden-Eijnden, 2010). Van den Oord et al. (2018) '
                  'and Noé & D’Arcy (2019) agree.')
        _, values = protect(source)
        self.assertEqual(values, ['Köhler et al., 2020', 'Müller et al., 2019b',
                                 'Tabak & Vanden-Eijnden, 2010',
                                 'Van den Oord et al. (2018)', 'Noé & D’Arcy (2019)'])

    def test_formula_url_and_html_attribute_remain_single_opaque_values(self):
        source = ('$\\text{Smith et al., 2020}$ '
                  'https://example.org/Smith2020 '
                  '<span title="Smith et al., 2020">a</span>')
        _, values = protect(source)
        self.assertEqual(values, ['$\\text{Smith et al., 2020}$',
                                 'https://example.org/Smith2020',
                                 '<span title="Smith et al., 2020">', '</span>'])

    def test_ambiguous_names_incomplete_dates_and_plain_years_stay_separate(self):
        text, values = protect('Smith (2020) and Jones et al. explain the Model 2019. '
                               'Jones et al., 2020draft; data (2021).')
        self.assertEqual(values, ['2020', '2019', '2020draft', '2021'])
        self.assertIn('Jones et al., ⟪KEEP_2⟫', text)
        self.assertIn('Smith (⟪KEEP_0⟫)', text)


if __name__ == '__main__':
    unittest.main()
