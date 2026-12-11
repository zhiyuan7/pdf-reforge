"""A protected math part must also preserve proven scalar/vector weight."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.math_fonts import native_greek_weight_issues
from book_pipeline.ingestion.native import validate_layout


class NativeGreekWeightTests(unittest.TestCase):
    def fixture(self, formula, role='equation'):
        spans = [dict(id='v', text='ϕ', font='ABCDEF+CMMIB10', size=10,
                      color=0, line=0, origin=[.2,.2], bbox=[.2,.18,.22,.21])]
        layout = dict(blocks=[dict(type=role, bbox=[.1,.1,.8,.3],
            parts=[dict(kind='math', spans=['v'], latex=formula)])])
        return layout, spans

    def test_missing_weight_rejected_in_display_inline_caption_and_note(self):
        for role in ['equation','text','paragraph','image_caption','page_footnote']:
            layout, spans = self.fixture(r'\hat{\phi}', role)
            before = deepcopy((layout, spans))
            with self.assertRaisesRegex(ValueError, 'Greek math weight'):
                validate_layout(layout, spans)
            self.assertEqual((layout, spans), before)
            layout['blocks'][0]['parts'][0]['latex'] = r'\hat{\boldsymbol{\phi}}'
            validate_layout(layout, spans)

    def test_mixed_scalar_and_vector_occurrences_keep_their_counts(self):
        spans = [dict(text='ϕ',font='CMMIB10'),dict(text='ϕ',font='CMMI10')]
        self.assertEqual(native_greek_weight_issues(r'\boldsymbol{\phi}+\phi',spans), [])
        for formula in [r'\phi+\phi',r'\boldsymbol{\phi+\phi}']:
            self.assertEqual(native_greek_weight_issues(formula,spans), ['ϕ'])

    def test_scalar_must_not_become_bold_and_capital_mathbf_counts(self):
        self.assertEqual(native_greek_weight_issues(r'\boldsymbol{\phi}',
            [dict(text='ϕ',font='CMMI10')]), ['ϕ'])
        self.assertEqual(native_greek_weight_issues(r'\mathbf{\Omega}',
            [dict(text='Ω',font='CMBX10')]), [])
        self.assertEqual(native_greek_weight_issues(r'\mathbf{\phi}',
            [dict(text='ϕ',font='CMMIB10')]), ['ϕ'])

    def test_unknown_fonts_incomplete_counts_and_unsupported_macros_abstain(self):
        known = dict(text='ϕ',font='CMMIB10')
        for formula, spans in [
                (r'\phi',[dict(text='ϕ',font='Times-Bold')]),
                (r'\phi+\phi',[known,dict(text='ϕ',font='Times-Roman')]),
                (r'\phi+\phi',[known]),
                (r'\symbf{\phi}',[known]),
                (r'\text{\phi}',[known]),
                (r'\boldsymbol{\phi',[known])]:
            self.assertEqual(native_greek_weight_issues(formula,spans), [])

    def test_micro_sign_alias_keeps_mixed_counts_and_unknown_font_guard(self):
        spans=[dict(text='µ',font='CMMIB10'),dict(text='μ',font='CMMI10')]
        before=deepcopy(spans)
        self.assertEqual(native_greek_weight_issues(r'\mu+\mu',spans), ['μ'])
        for formula in [r'\boldsymbol{\mu}+\mu',r'\boldsymbol{µ}+μ']:
            self.assertEqual(native_greek_weight_issues(formula,spans), [])
        self.assertEqual(native_greek_weight_issues(r'\mu',spans), [])
        spans[1]['font']='Unknown'
        self.assertEqual(native_greek_weight_issues(r'\mu+\mu',spans), [])
        self.assertEqual(before[0],spans[0])

    def test_native_micro_sign_is_validated_during_ingestion(self):
        layout,spans=self.fixture(r'\mu')
        spans[0]['text']='µ'
        with self.assertRaisesRegex(ValueError,'Greek math weight'):
            validate_layout(layout,spans)
        layout['blocks'][0]['parts'][0]['latex']=r'\boldsymbol{\mu}'
        validate_layout(layout,spans)

    def test_starred_operator_does_not_hide_parameter_weight_validation(self):
        for operator in [r'\operatorname*{Pr}', r'\operatorname * {Pr}']:
            layout, spans = self.fixture(operator+r'(x|\phi)')
            before = deepcopy((layout, spans))
            with self.assertRaisesRegex(ValueError, 'Greek math weight'):
                validate_layout(layout, spans)
            self.assertEqual((layout, spans), before)
            layout['blocks'][0]['parts'][0]['latex'] = operator+r'(x|\boldsymbol{\phi})'
            validate_layout(layout, spans)

    def test_starred_operator_label_hidden_and_malformed_commands_abstain(self):
        from book_pipeline.ingestion.math_fonts import tex_greek_weight
        from collections import Counter
        for operator in [r'\operatorname*{\phi}', r'\operatorname * {\phi}']:
            self.assertEqual(tex_greek_weight(operator+r'+\phi*\boldsymbol{\phi}'),
                             (Counter({'ϕ': 2}), Counter({'ϕ': 1})))
        for formula in [r'\operatorname**{Pr}\phi', r'\operatorname* Pr\phi',
                        r'\operatorname*{Pr\phi', r'\mathbf*{\phi}',
                        r'\operatorname*{Pr}\symbf{\phi}']:
            self.assertIsNone(tex_greek_weight(formula))


if __name__ == '__main__': unittest.main()
