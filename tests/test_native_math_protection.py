"""Native span coverage alone cannot preserve inline mathematical structure."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.native import validate_layout, roman_subscript_pairs, math_script_pairs


class NativeMathProtectionTests(unittest.TestCase):
    def layout(self, font, text='n', role='text', kind='text'):
        spans = [dict(id='prose', text='The embedding is ', font='LMRoman9-Regular',
                      bbox=[.2,.3,.45,.32]),
                 dict(id='base', text='h', font='CMBX9', bbox=[.45,.3,.47,.32]),
                 dict(id='script', text=text, font=font, bbox=[.47,.31,.48,.325])]
        parts = [dict(kind='text', spans=['prose']),
                 dict(kind=kind, spans=['base','script'], latex=r'\mathbf{h}_n')]
        return dict(blocks=[dict(type=role, bbox=[.2,.3,.48,.325], parts=parts)]), spans

    def test_flattened_math_fonts_rejected_despite_exact_span_coverage(self):
        for font, text in [('CMMI6','n'), ('ABCDEF+CMMIB9','ϕ'),
                           ('CMSY6','∈'), ('LMMathItalic10-Regular','k')]:
            for role in ['text', 'paragraph', 'paragraph_title', 'image_caption',
                         'table_caption', 'page_footnote']:
                with self.subTest(font=font, role=role):
                    layout, spans = self.layout(font, text, role)
                    before = deepcopy((layout, spans))
                    with self.assertRaisesRegex(ValueError, 'must be protected by a math part: script'):
                        validate_layout(layout, spans)
                    self.assertEqual((layout, spans), before)

    def test_math_parts_preserve_scripts_and_image_labels_remain_pixels(self):
        for role, kind in [('text','math'), ('image_caption','math'),
                           ('page_footnote','math'), ('image','text')]:
            with self.subTest(role=role):
                validate_layout(*self.layout('CMMI6', role=role, kind=kind))

    def test_ordinary_italics_bold_markers_and_unknown_fonts_remain_valid(self):
        for font, text in [('LMRoman9-Italic','embedding'), ('CMBX9','Notes'),
                           ('Times-Italic','name'), ('CMSY9','•'), ('CMSY6','†'),
                           ('CMMI9',','), ('UnknownMath','n'), ('','n')]:
            with self.subTest(font=font, text=text):
                validate_layout(*self.layout(font, text))
        for role in ['header', 'footer', 'page_number']:
            validate_layout(*self.layout('CMMI6', role=role))

    def roman_layout(self, script='1', script_font='CMR7', kind='text', role='text'):
        layout, spans = self.layout(script_font, script, role, kind)
        spans[1].update(size=10, line=2, origin=[.45,.32], color=0)
        spans[2].update(size=7, line=2, origin=[.47,.324], color=0)
        return layout, spans

    def test_bold_roman_numeric_and_dot_subscripts_require_one_math_part(self):
        for script, font in [('12','CMR7'), ('•','CMSY6')]:
            for role in ['text', 'image_caption', 'page_footnote']:
                with self.subTest(script=script, role=role):
                    layout, spans = self.roman_layout(script, font, role=role)
                    before = deepcopy((layout, spans))
                    with self.assertRaisesRegex(ValueError, 'roman subscript must share a math part'):
                        validate_layout(layout, spans)
                    self.assertEqual((layout, spans), before)
                    layout['blocks'][0]['parts'][1].update(kind='math')
                    validate_layout(layout, spans)

    def test_protecting_only_one_half_or_separate_math_parts_loses_subscript(self):
        for kinds in [('text','math'), ('math','text'), ('math','math')]:
            layout, spans = self.roman_layout()
            layout['blocks'][0]['parts'][1:] = [
                dict(kind=kinds[0], spans=['base'], latex='h'),
                dict(kind=kinds[1], spans=['script'], latex='1')]
            with self.subTest(kinds=kinds), self.assertRaisesRegex(ValueError, 'roman subscript'):
                validate_layout(layout, spans)

    def test_bold_base_and_math_italic_subscript_stay_in_one_formula(self):
        # A protected italic N alone still leaves the bold x on the baseline.
        for kinds in [('text', 'math'), ('math', 'math')]:
            layout, spans = self.roman_layout('N', 'CMMI6', role='image_caption')
            layout['blocks'][0]['parts'][1:] = [
                dict(kind=kinds[0], spans=['base'], latex='h'),
                dict(kind=kinds[1], spans=['script'], latex='N')]
            with self.subTest(kinds=kinds), self.assertRaisesRegex(ValueError, 'roman subscript'):
                validate_layout(layout, spans)
            layout['blocks'][0]['parts'][1:] = [
                dict(kind='math', spans=['base','script'], latex=r'\mathbf{h}_N')]
            validate_layout(layout, spans)

    def test_math_italic_subscript_pair_needs_baseline_and_font_evidence(self):
        for change in [dict(font='Times-Italic'), dict(text=','),
                       dict(origin=[.47,.316]), dict(line=3), dict(color=123)]:
            layout, spans = self.roman_layout('N', 'CMMI6', kind='math')
            spans[2].update(change)
            self.assertEqual(roman_subscript_pairs(spans), [])

    def test_no_inference_from_bold_prose_footnotes_or_unrelated_small_text(self):
        changes = [dict(text='Notes'), dict(font='LMRoman9-Bold'), dict(origin=[.47,.31]),
                   dict(origin=[.47,.32]), dict(origin=[.47,.34]), dict(line=3),
                   dict(color=123), dict(size=9), dict(bbox=[.5,.31,.51,.325])]
        for change in changes:
            layout, spans = self.roman_layout()
            spans[1 if 'text' in change or 'font' in change else 2].update(change)
            with self.subTest(change=change):
                self.assertEqual(roman_subscript_pairs(spans), [])
                validate_layout(layout, spans)
        layout, spans = self.roman_layout()
        del spans[1]['origin']
        validate_layout(layout, spans)
        for role in ['image', 'header', 'footer', 'page_number']:
            validate_layout(*self.roman_layout(role=role))

    def test_dedicated_math_and_blackboard_scripts_cannot_be_separate_formulas(self):
        for font, base, script, shift in [('CMMI9','x','i',.004),
                ('ABCDEF+MSBM10','R','D',-.008), ('CMMI9','x','T',-.008)]:
            with self.subTest(font=font, script=script):
                layout, spans = self.roman_layout(script, 'CMR7', kind='math')
                spans[1].update(font=font, text=base)
                spans[2].update(origin=[.47,.32+shift])
                validate_layout(layout, spans)
                layout['blocks'][0]['parts'][1:] = [
                    dict(kind='math', spans=['base'], latex=base),
                    dict(kind='math', spans=['script'], latex=script)]
                with self.assertRaisesRegex(ValueError, 'mathematical script must share'):
                    validate_layout(layout, spans)

    def test_blackboard_letter_cannot_be_flattened_into_text(self):
        layout, spans = self.layout('MSBM10', 'R')
        with self.assertRaisesRegex(ValueError, 'math font must be protected'):
            validate_layout(layout, spans)

    def test_math_dot_subscripts_must_share_the_base_math_part(self):
        for base, script in [('x', '•'), ('ω', '••'), ('β', '·')]:
            for role in ['text', 'image_caption', 'page_footnote']:
                with self.subTest(base=base, script=script, role=role):
                    layout, spans = self.roman_layout(script, 'ABCDEF+CMSY7', kind='math', role=role)
                    spans[1].update(font='CMMI10', text=base)
                    validate_layout(layout, spans)
                    layout['blocks'][0]['parts'][1:] = [
                        dict(kind='math', spans=['base'], latex=base),
                        dict(kind='text', spans=['script'])]
                    with self.assertRaisesRegex(ValueError, 'mathematical script must share'):
                        validate_layout(layout, spans)

    def test_dot_pairing_needs_symbol_font_and_lowered_adjacent_script(self):
        for change in [dict(font='LMRoman7-Regular'), dict(font='UnknownSymbol'),
                       dict(text='†'), dict(origin=[.47,.32]), dict(origin=[.47,.316]),
                       dict(line=3), dict(color=123), dict(size=9),
                       dict(bbox=[.51,.31,.52,.325])]:
            with self.subTest(change=change):
                layout, spans = self.roman_layout('•', 'CMSY7', kind='math')
                spans[1].update(font='CMMI10', text='x')
                spans[2].update(change)
                self.assertEqual(math_script_pairs(spans), [])

    def test_script_grouping_abstains_for_prose_and_unrelated_geometry(self):
        layout, spans = self.roman_layout()
        for change in [dict(font='LMRoman9-Regular'), dict(text='word'),
                       dict(line=5), dict(origin=None)]:
            probe = deepcopy(spans)
            probe[1].update(font='CMMI9')
            probe[1].update(change)
            self.assertEqual(math_script_pairs(probe), [])
        for change in [dict(origin=[.47,.32]), dict(origin=[.47,.35]),
                       dict(size=9), dict(bbox=[.51,.31,.52,.325]), dict(color=123)]:
            probe = deepcopy(spans)
            probe[1].update(font='CMMI9')
            probe[2].update(change)
            self.assertEqual(math_script_pairs(probe), [])
