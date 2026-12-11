"""Opaque math can preserve prose defects; audit boundaries without rewriting."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.formula_prose_review import formula_prose_issues


class FormulaProseReviewTests(unittest.TestCase):
    def test_literal_token_labels_request_original_review_without_changing_math(self):
        reason = 'possible_literal_token_label_inside_math'
        for value in ['<cls>', r'<\mathrm{mask}>', r'<\text{start}>']:
            for role in ['text', 'image_caption']:
                index = self.index([('text', '输入词元'), ('math', value),
                                    ('text', '表示序列起点。')], role)
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertIn(reason, row['reasons'])
                self.assertEqual(index.source, before)
                self.assertNotIn('replacement', row)
                corrected = formula_prose_issues(index, [dict(atom='a1',
                    start_offset=0, end_offset=len(value), replacement='x')])
                self.assertFalse(any(reason in r['reasons'] for r in corrected))

    def test_token_hint_requires_complete_label_and_nearby_token_prose(self):
        reason = 'possible_literal_token_label_inside_math'
        for value in [r'<x,y>', r'a<bc>d', r'<x>', r'<a+b>',
                      r'<\mathbf{xy}>', '<cls', '<'+'a'*25+'>']:
            rows = formula_prose_issues(self.index([
                ('text', '输入词元'), ('math', value), ('text', '对应此向量。')]))
            self.assertFalse(any(reason in r['reasons'] for r in rows), value)
        for role in ['code_body', 'header', 'aside_text']:
            rows = formula_prose_issues(self.index([
                ('text', 'token'), ('math', '<cls>')], role))
            self.assertFalse(any(reason in r['reasons'] for r in rows))
        for prefix, kind in [('向量的范数', 'math'), ('输入词元', 'display_math')]:
            rows = formula_prose_issues(self.index([
                ('text', prefix), (kind, '<cls>')]))
            self.assertFalse(any(reason in r['reasons'] for r in rows))

    def test_token_hint_does_not_cross_a_formula_or_group_boundary(self):
        reason = 'possible_literal_token_label_inside_math'
        index = self.index([('text', '输入词元'), ('math', 'x'),
                            ('text', '对应'), ('math', '<cls>')])
        self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(index)))
        index = self.index([('text', 'token'), ('math', '<cls>')])
        index.atoms[1]['group'] = 'another'
        index = SourceIndex(index.source)
        self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(index)))

    def test_outer_relation_bars_are_review_only_including_numbered_displays(self):
        reason = 'possible_entire_relation_inside_absolute_value'
        for formula in [r'\left|d[p\|q]=\sqrt{\min_x f[x]}\right|,\tag{A.2}',
                        r'\left\lvert f[x]=g[y]\right\rvert']:
            index = self.index([('display_math', formula)])
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertIn(reason, row['reasons'])
            self.assertEqual(index.source, before)
            self.assertNotIn('replacement', row)
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
                index,[dict(atom='a0',start_offset=0,end_offset=len(formula),replacement='x=y')])))

    def test_separate_absolute_values_and_nested_equalities_do_not_prove_outer_bars(self):
        reason = 'possible_entire_relation_inside_absolute_value'
        for formula in [r'\left|x\right|=\left|y\right|',r'\left|x-y\right|=0',
                        r'\left|\sum_{i=1}^{n} x_i\right|',
                        r'\left|\text{a=b}\right|',r'\left|\left(x=y\right)\right|',
                        r'\left|f[x=y]\right|',r'\left|(x=y)\right|',
                        r'\left|x=y\right',r'\left|x=y\right|^2',
                        r'\left|x=y%\right|',r'\left|x=y\right|\tag{bad label}',
                        r'\left|\begin{array}{c}x=y\end{array}\right|']:
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
                self.index([('display_math',formula)]))),formula)
        self.assertEqual(formula_prose_issues(self.index([
            ('display_math',r'\left|x=y\right|')],role='code_body')),[])

    def test_caption_panel_range_protected_as_math_requires_full_marker(self):
        reason = 'possible_panel_range_label_inside_math'
        values = [r'\mathrm { e } \mathrm { - f ) }', r'\mathrm{a-b)}',
                  r'\text{c}\text{–d)}']
        for value in values:
            for role in ['image_caption', 'chart_caption']:
                index = self.index([('text', '对角协方差。'), ('math', value),
                                    ('text', '完整协方差。')], role)
                before = deepcopy(index.source)
                self.assertTrue(any(reason in r['reasons'] for r in formula_prose_issues(index)))
                self.assertEqual(index.source, before)
                corrections = [dict(atom='a1', start_offset=0,
                                    end_offset=len(value), replacement='x-y')]
                self.assertFalse(any(reason in r['reasons']
                                     for r in formula_prose_issues(index, corrections)))
        for value in [r'\mathrm{e-f}', r'\mathrm{E-F)}', r'\mathrm{e+f)}',
                      r'\mathrm{e}\mathrm{-f)}+x', r'\mathrm{e-f(x)}',
                      r'\mathrm{e}\mathrm{-f)', r'\\mathrm{e-f)}']:
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
                self.index([('text', '图注'), ('math', value)], 'image_caption'))))
        for role in ['paragraph', 'code_body', 'image_body', 'header']:
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
                self.index([('text', '图注'), ('math', values[0])], role))))
        self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
            self.index([('text', 'caption'), ('math', values[0])], 'image_caption'))))

    def test_split_covariance_delimiters_request_review_without_joining_math(self):
        left = r'\mathbb{E}[(\mathbf{z}-\mathbb{E}[\mathbf{z}])(\mathbf{z}-'
        right = r'\begin{array}{r}{\mathbb{E}[\mathbf{z}])^{T}]=\mathbf{I}.}\end{array}'
        reason = 'possible_split_inline_delimiters'
        for gap in [[], [('text', ' ')], [('text', ' '), ('text', '\n')]]:
            index = self.index([('text', '协方差矩阵'), ('math', left), *gap,
                                ('math', right), ('text', '。')])
            before = deepcopy(index.source)
            rows = [r for r in formula_prose_issues(index) if reason in r['reasons']]
            row, = rows
            self.assertEqual(row['formula'], left)
            self.assertEqual(row['following_formula'], right)
            self.assertEqual(index.source, before)
            corrections = [dict(atom='a1', start_offset=0, end_offset=len(left),
                                replacement='x')]
            self.assertFalse(any(reason in r['reasons']
                                 for r in formula_prose_issues(index, corrections)))

    def test_split_delimiter_hint_abstains_at_semantic_or_unknown_boundaries(self):
        reason = 'possible_split_inline_delimiters'
        for left, gap, right in [
                ('f[x]', [], 'g[y]'), ('[a,b)', [], '(c,d]'),
                ('f[x', [('text', ' 与 ')], 'y]'),
                (r'\text{[}x', [], 'y]'), (r'\left[x', [], r'y\right]'),
                (r'\[x', [], r'y\]'), ('f[x%', [], 'y]'),
                ('f[(x', [], 'y])'), ('f[x', [], 'y')]:
            index = self.index([('text', '给定'), ('math', left), *gap, ('math', right)])
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(index)))
        for role in ['code_body', 'header', 'image_body', 'paragraph_title']:
            index = self.index([('text', '给定'), ('math', 'f[x'), ('math', 'y]')], role)
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(index)))
        index = self.index([('text', '给定'), ('math', 'f[x'), ('math', 'y]')])
        index.atoms[-1]['group'] = 'another-group'
        self.assertFalse(any(reason in r['reasons']
                             for r in formula_prose_issues(SourceIndex(index.source))))
        for prefix, kind in [('given', 'math'), ('给定', 'display_math')]:
            index = self.index([('text', prefix), (kind, 'f[x'), (kind, 'y]')])
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(index)))

    def test_leading_scripts_in_translated_prose_require_original_review(self):
        reason = 'possible_leading_script_without_base'
        for value in [r'^ { \mathrm { a } } \mathrm { n }',
                      r'^ { a } \mathrm { n }', r'_{2}q', r'^3x', r'^{13}C']:
            for role in ['paragraph', 'text', 'image_caption', 'chart_caption']:
                index = self.index([('text', '读作'), ('math', value)], role)
                before = deepcopy(index.source)
                self.assertTrue(any(reason in r['reasons'] for r in formula_prose_issues(index)))
                self.assertEqual(index.source, before)
                self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
                    start_offset=0, end_offset=len(value), replacement='n')]), [])
        for value in [r'n^2', r'{}^{13}C', r'\prescript{13}{}{C}',
                      r'^{a}', r'^{a n', r'^{}n', r'\^a n', r'_{i+1}x',
                      r'^{\mathrm{a}n', r'^{\unknown{a}}n']:
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
                self.index([('text', '读作'), ('math', value)]))))
        for role in ['code_body', 'header', 'image_body', 'paragraph_title']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '读作'), ('math', r'^{a}n')], role)), [])
        self.assertEqual(formula_prose_issues(self.index([
            ('text', 'called'), ('math', r'^{a}n')])), [])
        index = self.index([('text', '读作'), ('math', r'^{a}n')])
        index.atoms[-1]['group'] = 'another-group'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_short_wrapped_connectives_require_adjacent_chinese_and_original_review(self):
        reason = 'possible_short_prose_connective_inside_math'
        for value in [r'\mathrm { B y }', r'\text{by}',
                      r'y\in\mathbb{R}^{+}\mathrm{~as~}y=e^{x}']:
            for role in ['text', 'paragraph', 'image_caption', 'chart_caption']:
                index = self.index([('text', '由定义'), ('math', value)], role)
                before = deepcopy(index.source)
                self.assertTrue(any(reason in r['reasons'] for r in formula_prose_issues(index)))
                self.assertEqual(index.source, before)
                self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
                    start_offset=0, end_offset=len(value), replacement='y=e^x')]), [])
        for value in [r'\mathrm{B}y', r'\mathrm{B y z}', r'\operatorname{as}',
                      r'\\mathrm{as}', r'\mathrm{\alpha s}', r'\mathrm{as']:
            self.assertFalse(any(reason in r['reasons'] for r in formula_prose_issues(
                self.index([('text', '定义'), ('math', value)]))))
        for role in ['code_body', 'header', 'image_body', 'paragraph_title']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '定义'), ('math', r'\mathrm{By}')], role)), [])
        self.assertEqual(formula_prose_issues(self.index([
            ('text', 'By definition'), ('math', r'\mathrm{By}')])), [])
        index = self.index([('text', '定义'), ('math', r'\mathrm{By}')])
        index.atoms[-1]['group'] = 'another-group'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_numeric_power_decorations_require_review_and_preserve_source(self):
        for value in [r'1 0 ^ { \widetilde { 4 0 } }',
                      r'7^{2\overset{\circ}{5}}', r'3^{-\tilde{6}}']:
            for kind, role in [('math', 'paragraph'), ('math', 'image_caption'),
                               ('display_math', 'equation')]:
                index = self.index([(kind, value)], role)
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertEqual(row['reasons'], ['possible_decorated_numeric_exponent'])
                self.assertEqual(index.source, before)
                self.assertEqual(formula_prose_issues(index, [dict(atom='a0',
                    start_offset=0, end_offset=len(value), replacement='7^{25}')]), [])
        for value in [r'10^{40}', r'10^{\tilde{n}}', r'x^{\tilde{4}}',
                      r'0.\overline{3}', r'10^{\overline{40}}',
                      r'10^{\overset{k}{4}}', r'10^{\tilde{4}',
                      r'10^{\\tilde{4}}', r'\text{10^{\tilde{4}}}']:
            self.assertEqual(formula_prose_issues(self.index([('math', value)])), [], value)
        for role in ['code_body', 'image_body', 'header']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', r'10^{\tilde{4}}')], role)), [])

    def test_blank_accented_relation_label_is_a_source_preserving_candidate(self):
        for value in [r'\bar{r[s_t,a_t]}\stackrel{\mathrm{~\scriptsize~\bar{~}~}}{=}0',
                      r'x\overset{\tilde{\,}}{\approx}y']:
            for role in ['paragraph', 'image_caption', 'chart_caption']:
                index = self.index([('math', value)], role)
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertIn('possible_empty_decorated_relation_annotation', row['reasons'])
                self.assertEqual(index.source, before)
                self.assertEqual(formula_prose_issues(index, [dict(atom='a0',
                    start_offset=0, end_offset=len(value), replacement='x=y')]), [])
        for value in [r'\bar{r}[s,a]=0', r'x\stackrel{\bar{k}}{=}y',
                      r'x\stackrel{\text{def}}{=}y', r'x\overset{}{=}y',
                      r'x\overset{\bar{~}}{q}y', r'x\overset{\unknown{\bar{~}}}{=}y',
                      r'x\overset{\bar{~}}{=', r'x\\overset{\bar{~}}{=}y',
                      r'x\overset{\bar{\{}}}{=}y']:
            self.assertEqual(formula_prose_issues(self.index([('math', value)])), [], value)
        for role in ['code_body', 'image_body', 'header']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', r'x\overset{\bar{~}}{=}y')], role)), [])

    def test_consecutive_terminal_numbers_are_review_hints_and_honor_corrections(self):
        for value in [r'x=y\tag {7}\tag{7.12}',
                      r'\begin{array}{l}x\\=y\end{array}\tag*{7.1} \tag{7.2} ']:
            index = self.index([('display_math', value)], 'equation')
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertEqual(row['reasons'], ['possible_consecutive_trailing_equation_tags'])
            self.assertEqual(index.source, before)
            correction = dict(atom='a0', start_offset=0, end_offset=len(value),
                              replacement=r'x=y\tag{7.12}')
            self.assertEqual(formula_prose_issues(index, [correction]), [])
        for value in [r'x=y\tag{7.12}', r'x=y\tag{A}\tag{B}',
                      r'\begin{align}x&=y\tag{7.1}\\z&=w\tag{7.2}\end{align}',
                      r'x=y\tag{7.1} + z\tag{7.2}', r'x\text{\tag{7}\tag{7.2}}',
                      r'x\tag{7}\tag{7.2', r'x\\tag{7}\\tag{7.2}',
                      r'x\tag{7}% comment'+'\n'+r'\tag{7.2}']:
            self.assertEqual(formula_prose_issues(self.index([
                ('display_math', value)], 'equation')), [], value)
        for role in ['code_body', 'image_body', 'header']:
            self.assertEqual(formula_prose_issues(self.index([
                ('display_math', r'x\tag{7}\tag{7.2}')], role)), [])

    def test_truncated_figure_reference_math_is_only_a_source_preserving_hint(self):
        for value in [r'( \mathrm { f i g } _ { - }', r'\text{fig}_{-}',
                      r'(\mathrm{FIG}_{-}']:
            index = self.index([('text', '可以计算'), ('math', value),
                                ('text', '图7.2）。')])
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertIn('possible_truncated_figure_reference_inside_math', row['reasons'])
            self.assertEqual(index.source, before)
            self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
                start_offset=0, end_offset=len(value), replacement='')]), [])
        for value in [r'\mathrm{fig}', r'\mathrm{fig}_{1}', r'\mathrm{fig}_{-1}',
                      r'\mathrm{figure}_{-}', r'x+\mathrm{fig}_{-}']:
            self.assertFalse(any('possible_truncated_figure_reference_inside_math' in r['reasons']
                for r in formula_prose_issues(self.index([('math', value)]))))

    def test_probability_vector_accent_requires_original_review_without_removal(self):
        for value in [r'\vec{q(z|x)}', r'q(z|x)\vec{q(z|y)}',
                      r'\overrightarrow{P r (x|\mathbf{z})}', r'\vec{p[x]}']:
            for role in ['paragraph', 'image_caption', 'chart_caption']:
                index = self.index([('math', value)], role)
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertIn('possible_vector_accent_on_probability', row['reasons'])
                self.assertEqual(index.source, before)
        for value in [r'q(\vec{z}|x)', r'\vec{q}(z|x)', r'\vec{q}',
                      r'\vec{p+q}', r'\vec{q(z|x)', r'\vec{f(x)}']:
            self.assertEqual(formula_prose_issues(self.index([('math', value)])), [])
        for role in ['code_body', 'image_body', 'header']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', r'\vec{q(z|x)}')], role)), [])

    def test_parameter_and_closing_bracket_in_prose_require_original_review(self):
        formula = r'\mathbf{f}[\mathbf{z}^{*}'
        for role in ['text', 'paragraph', 'image_caption', 'chart_caption']:
            for tail in ['、ϕ]，然后加噪声。', ', p] before adding noise.']:
                index = self.index([('math', formula), ('text', ' '), ('text', tail)], role)
                original = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertEqual(row['reasons'], ['possible_split_inline_bracket_argument'])
                self.assertEqual(index.source, original)
                correction = dict(atom='a0', start_offset=0, end_offset=len(formula),
                                  replacement=formula+r',\boldsymbol{\phi}]')
                self.assertEqual(formula_prose_issues(index, [correction]), [])
        for value, tail in [(r'f[z]', ', p] 后续'), ('[0', ', x] 后续'),
                            ('f[z', '，后续'), ('f[z', ', parameter] 后续'),
                            (r'f\[z', ', p] 后续')]:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', value), ('text', tail)])), [])
        for role in ['code_body', 'header', 'image_body']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', formula), ('text', ', p]')], role)), [])
        index = self.index([('math', formula), ('text', ', p]')])
        index.atoms[-1]['group'] = 'other'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_named_function_in_prose_before_protected_argument_requires_review(self):
        for role in ['text', 'paragraph', 'image_caption', 'chart_caption']:
            for name, argument in [('log', r'[Pr(x|\phi)]'),
                                   ('ln', r'\left[x\right]'),
                                   ('exp', '(x)'), ('sin', r'\left(x\right)')]:
                index = self.index([('text', '因为'+name), ('text', ' '),
                                    ('math', argument), ('text', '不依赖于变量。')], role)
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertEqual(row['reasons'], ['possible_split_named_function'])
                self.assertEqual(index.source, before)
                # A reviewed operator moved into math clears the boundary.
                correction = dict(atom='a0', start_offset=0,
                                  end_offset=len('因为'+name), replacement='因为')
                self.assertEqual(formula_prose_issues(index, [correction]), [])
        for text, argument in [('catalog ', '[x]'), ('logarithm ', '[x]'),
                               ('log ', 'x'), ('log ', r'\log[x]'),
                               ('Because log ', '[x]'), (r'因为\log ', '[x]')]:
            index = self.index([('text', text), ('math', argument)])
            self.assertEqual(formula_prose_issues(index), [])
        for role in ['aside_text', 'code_body', 'header', 'image_body']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '因为log '), ('math', '[x]')], role)), [])
        index = self.index([('text', '因为log '), ('math', '[x]')])
        index.atoms[-1]['group'] = 'another-group'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_terminal_separator_before_display_is_only_a_review_hint(self):
        def make(formula=r'\phi;', prose='集中学习参数', role='text', page=4):
            index = self.index([('text', prose), ('math', formula), ('text', ' '),
                                ('display_math', r'\hat{\phi}=0')], role)
            index.atoms[-1].update(group='display', role='equation', page=page)
            return SourceIndex(index.source)
        for value in [r'\phi;', r'\mathbf{x}:']:
            for page in [4, 5]:
                index = make(value, page=page); before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertEqual(row['reasons'], ['possible_prose_separator_before_display'])
                self.assertEqual(row['following_display'], 'a3')
                self.assertEqual(index.source, before)
                self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
                    start_offset=0, end_offset=len(value), replacement=value[:-1])]), [])
        for value in [r'\phi\;', r'x\:', r'f(x;y)', ':', ';', r'\phi']:
            self.assertEqual(formula_prose_issues(make(value)), [])
        for role in ['aside_text', 'image_caption', 'chart_caption', 'code_body', 'header']:
            self.assertEqual(formula_prose_issues(make(role=role)), [])
        self.assertEqual(formula_prose_issues(make(prose='Learning parameters')), [])
        self.assertEqual(formula_prose_issues(make(page=6)), [])
        index = make(); index.atoms[-1]['kind'] = 'text'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])
        index = make(); index.atoms[2]['content'] = '继续正文。'
        self.assertNotIn('possible_prose_separator_before_display',
                         [r for v in formula_prose_issues(index) for r in v['reasons']])

    def test_caption_panel_label_and_split_accented_probability_are_review_only(self):
        for formula, reason in [
                (r'\left( MoG \right). a )', 'possible_panel_label_inside_math'),
                ('b)', 'possible_panel_label_inside_math'),
                (r'\bar{P} r(x,z)', 'possible_accent_on_relation_or_probability'),
                (r'\overline{P} r [x]', 'possible_accent_on_relation_or_probability')]:
            index = self.index([('text', '图示'), ('math', formula), ('text', '分布。')],
                               'chart_caption')
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertIn(reason, row['reasons'])
            self.assertEqual(index.source, before)
            fixed = 'Pr(x,z)'
            self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
                start_offset=0, end_offset=len(formula), replacement=fixed)]), [])
        for formula in [r'f(a)', r'(a)', r'\bar{P}r', r'\bar{P}+r(x)',
                        r'\bar{Q}r(x)', r'\bar{P}_i r(x)', r'\bar{P} r^2']:
            self.assertEqual(formula_prose_issues(self.index([('math', formula)])), [])
        for role in ['code_body', 'header', 'image_body']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', r'\bar{P}r(x)'), ('math', 'a)')], role)), [])

    def test_question_ending_in_protected_formula_is_review_only(self):
        formula = r'\partial\mathbf{g}[\mathbf{v}]/\partial\mathbf{v}?'
        index = self.index([('text', '导数'), ('math', formula),
                            ('text', ' '), ('text', '是什么？')])
        before = deepcopy(index.source)
        row, = formula_prose_issues(index)
        self.assertIn('possible_prose_question_mark_inside_math', row['reasons'])
        self.assertEqual(index.source, before)
        self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
            start_offset=0, end_offset=len(formula), replacement=formula[:-1])]), [])
        for value, tail in [(r'\overset{?}{=}', '表示待证'),
                            (r'f[\text{?}]', '是什么'), ('?', '未知值'),
                            (r'x\?', '是什么'), ('x??', '是什么'),
                            ('x?', ' What follows?')]:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', value), ('text', tail)])), [])
        for role in ['display_math', 'code_body', 'image_body', 'header']:
            if role == 'display_math':
                index = self.index([('display_math', formula), ('text', '是什么？')])
            else:
                index = self.index([('math', formula), ('text', '是什么？')], role)
            self.assertEqual(formula_prose_issues(index), [])

    def test_split_additive_operand_requires_review_without_rewriting(self):
        for formula, tail in [(r'\mathbf{A}\boldsymbol{\mu}+', 'b，且协方差为'),
                              (r'\mathbf{B}\mathbf{v} - ', ' c and continue')]:
            index = self.index([('text', '该均值为'), ('math', formula), ('text', ' '), ('text', tail)])
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertIn('possible_split_inline_additive_operand', row['reasons'])
            self.assertEqual(index.source, before)
            edit = dict(atom='a1', start_offset=0, end_offset=len(formula),
                        replacement=r'\mathbf{B}\mathbf{v}+\mathbf{c}')
            self.assertEqual(formula_prose_issues(index, [edit]), [])
        row, = formula_prose_issues(self.index([('math', r'\mathbf{u}+'), ('text', '。')]))
        self.assertIn('possible_incomplete_inline_sum', row['reasons'])
        for formula, tail in [(r'a+b', '后继续'), ('+', '表示正号'), ('a^-', '指数'),
                              ('x+', 'bias term'), (r'\mathbf{u}+', '12维向量')]:
            self.assertEqual(formula_prose_issues(self.index([('math', formula), ('text', tail)])), [])
        self.assertEqual(formula_prose_issues(self.index([('math', 'a+'), ('math', 'b')])), [])
        for role in ['code_body', 'image_body', 'header']:
            self.assertEqual(formula_prose_issues(self.index([('math', 'a+'), ('text', 'b，随后')], role)), [])
        index = self.index([('math', 'a+'), ('text', 'b，随后')])
        index.atoms[-1]['role'] = 'code_body'
        rows = formula_prose_issues(SourceIndex(index.source))
        self.assertFalse(any('possible_split_inline_additive_operand' in r['reasons'] for r in rows))

    def test_numeric_caption_parameter_with_duplicate_closers_is_review_only(self):
        index = self.index([('text', '划分为若干区域（这里'),
                            ('math', 'N = 7 ) ]'), ('text', '）来构造。')],
                           'image_caption')
        before = deepcopy(index.source)
        row, = formula_prose_issues(index)
        self.assertIn('possible_repeated_closing_prose_delimiter', row['reasons'])
        self.assertEqual(index.source, before)
        self.assertEqual(formula_prose_issues(index, [dict(atom='a1',
            start_offset=0, end_offset=len('N = 7 ) ]'), replacement='N = 7')]), [])
        for formula, after in [('N = 7', '）来构造。'), ('(N = 7)', '）来构造。'),
                               ('x \\in [0,1]', '）来构造。'), ('N = 7 )', '来构造。'),
                               ('N = M )', '）来构造。'), ('N = 7 )', ' and continue')]:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '这里'), ('math', formula), ('text', after)])), [])

    def test_nested_scalable_bar_scope_is_reviewed_without_rewriting(self):
        broken = (r'D\left[P\left\|Q\right]+'
                  r'D\left[P\right\|Q\right]')
        index = self.index([('display_math', broken)])
        before = deepcopy(index.source)
        row, = formula_prose_issues(index)
        self.assertIn('possible_mismatched_scalable_bracket_bar', row['reasons'])
        self.assertEqual(index.source, before)
        fixed = r'D\left[P\middle\|Q\right]+D\left[P\middle\|Q\right]'
        edits = [dict(atom='a0', start_offset=0, end_offset=len(broken), replacement=fixed)]
        self.assertEqual(formula_prose_issues(index, edits), [])
        for valid in [fixed, r'\left\|x\right\|', r'\left[x\right)',
                      r'\left. f(x)\right|_a^b', r'\left\langle x\right|',
                      r'\left[x+\left\|y\right\|\right]']:
            self.assertEqual(formula_prose_issues(self.index([('display_math', valid)])), [])

    def test_fixed_size_bracket_bar_mismatch_requires_original_review(self):
        for size in ['big', 'Big', 'bigg', 'Bigg']:
            broken = rf'D\{size}l[q(x)\{size}r|\{size}|p(x)\{size}r]'
            for kind in ['math', 'display_math']:
                index = self.index([(kind, broken)])
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertEqual(row['reasons'], ['possible_mismatched_scalable_bracket_bar'])
                self.assertEqual(index.source, before)
                fixed = rf'D\{size}l[q(x)\{size}\|p(x)\{size}r]'
                correction = dict(atom='a0', start_offset=0, end_offset=len(broken), replacement=fixed)
                self.assertEqual(formula_prose_issues(index, [correction]), [])
            for valid in [fixed, rf'\{size}l\|x\{size}r\|',
                          rf'\{size}l[x+\{size}l|y\{size}r|\{size}r]',
                          rf'\{size}l[0,1\{size}r)', r'\big|_0^1']:
                self.assertEqual(formula_prose_issues(self.index([('display_math', valid)])), [])

    def test_protected_english_enumeration_in_chinese_is_only_a_hint(self):
        for formula in [r'\mathbf{z}, \mathrm { o r } ( \mathrm { i i } )',
                        r'z,\text{and}(iii)', r'z,\mathrm{or}(i)']:
            index = self.index([('text', '潜在变量'), ('math', formula), ('text', '，或第二项')])
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertEqual(row['reasons'], ['possible_prose_enumeration_inside_math'])
            self.assertEqual(index.source, before)
            self.assertEqual(formula_prose_issues(index, [dict(atom='a1', start_offset=0,
                end_offset=len(formula), replacement=r'\mathbf{z}')]), [])
        for value in [r'z_i', r'f(ii)', r'\mathrm{or}', r'z,\mathrm{or}(x)',
                      r'z,\operatorname{or}(ii)', r'\text{ordinary}(ii)']:
            self.assertNotIn('possible_prose_enumeration_inside_math',
                [reason for row in formula_prose_issues(self.index([
                    ('text', '潜在变量'), ('math', value)])) for reason in row['reasons']])
        formula = r'z,\mathrm{or}(ii)'
        self.assertEqual(formula_prose_issues(self.index([
            ('text', 'Latent variable'), ('math', formula)])), [])
        for role in ['aside_text', 'code_body', 'header', 'image_body']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '潜在变量'), ('math', formula)], role)), [])
        index = self.index([('text', '潜在变量'), ('math', formula)])
        index.atoms[-1]['group'] = 'other'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_incomplete_product_is_reported_with_visible_corrections_and_no_rewrite(self):
        for formula in [r'\times',r'\mathbb{R}^D\times',r'A\otimes ']:
            with self.subTest(formula=formula):
                idx=self.index([('text','矩阵维度为'),('math',formula),('text','。')])
                before=deepcopy(idx.source)
                self.assertIn('possible_incomplete_inline_product',
                              formula_prose_issues(idx)[0]['reasons'])
                correction=dict(atom='a1',start_offset=0,end_offset=len(formula),
                                replacement=r'\mathbb{R}^{D\times D}')
                self.assertEqual(formula_prose_issues(idx,[correction]),[])
                self.assertEqual(idx.source,before)
        for formula in [r'D\times D',r'x\cdot y',r'A\otimes B',r'\times_{i=1}^N A_i',
                        r'f[s,a,\cdot']:
            self.assertEqual(formula_prose_issues(self.index([('math',formula)])),[])
        # Dimensions can legitimately span protected and ordinary leaves.
        # A following operand in the same group proves the operator is not
        # dangling; a new group cannot supply it.
        for tail in [('text','5维输入'),('text','D维输入'),('math','D')]:
            idx=self.index([('text','大小为5'),('math',r'\times'),tail])
            self.assertEqual(formula_prose_issues(idx),[])
            idx.atoms[-1]['group']='other'
            self.assertIn('possible_incomplete_inline_product',
                          formula_prose_issues(SourceIndex(idx.source))[0]['reasons'])
            spaced=self.index([('text','大小为5'),('math',r'\times'),('text',' '),tail])
            self.assertEqual(formula_prose_issues(spaced),[])
        for role in ['code_body','image_body','header']:
            self.assertEqual(formula_prose_issues(self.index([('math',r'\times')],role)),[])

    def test_short_introduction_can_also_have_displaced_math(self):
        prose='单个训练对的二分类损失可以写为：'
        index=self.index([('text',prose),('math','L'),('text',' '),('math',r'\{x,y\}')])
        before=deepcopy(index.source)
        row,=formula_prose_issues(index)
        self.assertEqual(row['reasons'],['possible_appended_inline_math_cluster'])
        self.assertEqual(index.source,before)

    def test_appended_math_cluster_requires_original_position_review(self):
        prose='两个函数用于描述此处的映射，逆映射可以通过反转运算顺序计算，具体的说明和条件如下：'
        index=self.index([('text',prose),('math','f[x]'),('text',' '),('math','g[x]')])
        before=deepcopy(index.source)
        row,=formula_prose_issues(index)
        self.assertEqual(row['reasons'],['possible_appended_inline_math_cluster'])
        self.assertEqual(row['math_atoms'],['a1','a3'])
        self.assertEqual(index.source,before)
        for leaves in [[('text',prose),('math','f[x]')],
                       [('text',prose),('math','f[x]'),('text','和'),('math','g[x]')],
                       [('text','例如：'),('math','f[x]'),('math','g[x]')],
                       [('text',prose[:-1]),('math','f[x]'),('math','g[x]')]]:
            self.assertEqual(formula_prose_issues(self.index(leaves)),[])
        for role in ['code','code_body','header','image_body']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text',prose),('math','f[x]'),('math','g[x]')],role)),[])

    def test_flattened_function_script_is_flagged_without_deletion(self):
        index=self.index([('text','此处取函数qj'),('math',r'\mathbf{q}_j[z]'),('text','的输出。')])
        original=deepcopy(index.source)
        rows=formula_prose_issues(index)
        self.assertEqual(len(rows),1)
        self.assertIn('possible_repeated_function_prefix',rows[0]['reasons'])
        self.assertEqual(index.source,original)

    def index(self, leaves, role='text'):
        return SourceIndex(dict(atoms=[dict(id=f'a{i}', group='g', page=4,
            kind=kind, role=role, content=text, length=len(text))
            for i, (kind, text) in enumerate(leaves)]))

    def test_untranslated_sentence_connective_in_split_caption_is_review_only(self):
        index = self.index([('text', '该区域被拉伸。 Conse'),
                            ('text', 'quently，密度降低。')], 'image_caption')
        before = deepcopy(index.source)
        row, = formula_prose_issues(index)
        self.assertEqual(row['connective'], 'Consequently')
        self.assertEqual(row['atom'], 'a0')
        self.assertEqual(row['text_offset'], len('该区域被拉伸。 '))
        self.assertIn('possible_untranslated_sentence_connective', row['reasons'])
        self.assertEqual(index.source, before)
        corrections = [dict(atom='a0', start_offset=8, end_offset=13, replacement='因此'),
                       dict(atom='a1', start_offset=0, end_offset=7, replacement='')]
        # A validated editorial replacement is inspected rather than stale text.
        self.assertEqual(formula_prose_issues(index, corrections), [])

    def test_connective_residue_requires_chinese_prose_and_sentence_punctuation(self):
        for text in ['Consequently, the density decreases.', '术语（Consequently）',
                     '引文“Consequently, the density decreases.”', 'However模型',
                     '这是However模型。']:
            self.assertEqual(formula_prose_issues(self.index([('text', text)])), [])
        for role in ['code', 'code_body', 'image_body', 'chart_body', 'header', 'footer']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '该区域被拉伸。Consequently，密度降低。')], role)), [])
        for kind in ['math', 'image', 'code']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '该区域被拉伸。Conse'), (kind, 'x'),
                ('text', 'quently，密度降低。')])), [])
        index = self.index([('text', '该区域被拉伸。Conse'), ('text', 'quently，密度降低。')])
        index.atoms[1]['group'] = 'other'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)), [])

    def test_ordinal_suffixes_in_translated_prose_require_review(self):
        for formula in ['r^{th}', r'r^{\text{th}}', r'r^{\mathrm{th}}', r'r^{th}\ ',
                        r'k ^ { t h }', r'k^{\mathrm{t h}}',
                        r'n\text{th}\ ', r'12^{th}\,']:
            index = self.index([('text', '第'), ('math', formula), ('text', '个输入')])
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertIn('english_ordinal_suffix_inside_translated_math', row['reasons'])
            self.assertEqual(index.source, before)
        for formula in ['r^{th}+s', 'r^{tx}', 'r']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text','第'), ('math',formula), ('text','个输入')])), [])
        self.assertEqual(formula_prose_issues(self.index([
            ('text','the '), ('math','r^{th}'), ('text',' output')])), [])

    def test_ordinal_context_in_separate_text_leaves_stays_within_boundaries(self):
        leaves = [('text','第'), ('text',' '), ('math',r'n\text{th}\ '),
                  ('text',' '), ('text','个节点')]
        index = self.index(leaves); before = deepcopy(index.source)
        row, = formula_prose_issues(index)
        self.assertIn('english_ordinal_suffix_inside_translated_math', row['reasons'])
        self.assertEqual(index.source, before)
        for kind in ['math','image','code']:
            split = self.index([('text','中文'), (kind,'x'), ('text',' '),
                                ('math','n^{th}'), ('text',' output')])
            self.assertEqual(formula_prose_issues(split), [])
        split = self.index([('text','中文'), ('text','x'), ('text',' '),
                            ('math','n^{th}'), ('text',' output')])
        split.atoms[1]['role'] = 'code_body'
        self.assertEqual(formula_prose_issues(split), [])
        split = self.index(leaves)
        split.atoms[0]['group'] = split.atoms[-1]['group'] = 'other'
        self.assertEqual(formula_prose_issues(SourceIndex(split.source)), [])

    def test_bare_duplicate_function_in_chinese_prose_is_review_only(self):
        index=self.index([('text','逐点函数q'),('math','q[x, a]')])
        original=deepcopy(index.source)
        self.assertIn('possible_repeated_function_prefix',formula_prose_issues(index)[0]['reasons'])
        self.assertEqual(index.source,original)
        for before,formula in [('函数q','p[x]'),('函数pq','pq[x]'),('of','f[x]'),
                               ('函数 q','q[x]'),('函数q','q+x')]:
            self.assertEqual(formula_prose_issues(self.index([('text',before),('math',formula)])),[])
        correction=dict(atom='a0',start_offset=4,end_offset=5,replacement='')
        self.assertEqual(formula_prose_issues(index,[correction]),[])

    def test_named_function_script_split_needs_original_page_review(self):
        leaves=[('text','正态密度Gaussian'),('math',r'\mathbf{u}'),('math','[m, C]')]
        index=self.index(leaves);original=deepcopy(index.source)
        self.assertIn('possible_split_function_script',formula_prose_issues(index)[0]['reasons'])
        self.assertEqual(index.source,original)
        for formula in [r'\mathbf{u}+v',r'\mathbf{u}_i',r'\mathbf{uv}']:
            self.assertEqual(formula_prose_issues(self.index([leaves[0],('math',formula),leaves[2]])),[])
        index.atoms[2]['group']='other'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)),[])
        for role in ['code_body','image_body','header']:
            self.assertEqual(formula_prose_issues(self.index(leaves,role)),[])

    def test_isolated_duplicate_letter_requires_same_group_chinese_context(self):
        leaves=[('text','该变换保持斜率。'),('text',' q '),('math','q[x]'),('text','上的位置不变。')]
        index=self.index(leaves);original=deepcopy(index.source)
        self.assertIn('possible_repeated_function_prefix',formula_prose_issues(index)[0]['reasons'])
        self.assertEqual(index.source,original)
        for before in ['q','。q','； q']:
            variant=self.index([leaves[0],('text',before),leaves[2],leaves[3]])
            self.assertIn('possible_repeated_function_prefix',formula_prose_issues(variant)[0]['reasons'])
        correction=dict(atom='a1',start_offset=1,end_offset=2,replacement='')
        self.assertEqual(formula_prose_issues(index,[correction]),[])
        self.assertEqual(formula_prose_issues(self.index([leaves[1],leaves[2]])),[])
        for n in [0,3]:index.atoms[n]['group']='other'
        self.assertEqual(formula_prose_issues(SourceIndex(index.source)),[])

    def test_compilable_delimiter_corruption_is_a_source_preserving_candidate(self):
        for kind, formula, reason in [
            ('math', r'\mathbf{u}^{T}\rceil', 'possible_unpaired_named_delimiter'),
            ('math', r'\lfloor t\rceil', 'possible_unpaired_named_delimiter'),
            ('display_math', r'\left|\begin{array}{rcl} A^{T}| &=& A| \\ '
             r'AB| &=& A||B|\end{array}\right|',
             'possible_relation_array_inside_determinant'),
        ]:
            with self.subTest(formula=formula):
                index = self.index([(kind, formula)])
                before = deepcopy(index.source)
                row, = formula_prose_issues(index)
                self.assertIn(reason, row['reasons'])
                self.assertEqual(index.source, before)
                # Validated editorial content, rather than stale source bytes,
                # determines the candidates shown for the current draft.
                correction = dict(atom='a0', start_offset=0,
                    end_offset=len(formula), replacement=r'\mathbf{u}^{T}\mathbf{v}')
                self.assertEqual(formula_prose_issues(index, [correction]), [])

    def test_delimiters_and_determinants_with_real_matrix_entries_stay_clear(self):
        for formula in [r'\lceil x\rceil', r'\lfloor\lceil x\rceil\rfloor',
                        r'\left. f[x]\right\rceil_{x=0}',
                        r'\left\lfloor x\right.',
                        r'\left|\begin{array}{cc}a&b\\c&d\end{array}\right|',
                        r'\begin{aligned}|A^{T}|&=|A|\\|AB|&=|A||B|\end{aligned}',
                        r'\begin{array}{rcl}A&=&B\\C&=&D\end{array}']:
            with self.subTest(formula=formula):
                self.assertEqual(formula_prose_issues(self.index([('math', formula)])), [])

    def test_punctuation_abbreviation_and_split_operator_candidates(self):
        for leaves, reason in [
            ([('text', '参数'), ('math', r'\phi .'), ('text', '。下一句')],
                'math_period_before_prose_punctuation'),
            ([('text', '已知'), ('math', r'\phi .'), ('text', '的情况下')],
                'math_period_before_prose_continuation'),
            ([('math', r'(\mathrm{e . g . , mlp}[x])')],
                'prose_abbreviation_inside_math'),
            ([('math', r'\scriptstyle{\left(\mathrm{e.g.}\right.}')],
                'prose_abbreviation_inside_math'),
            ([('math', r'(\mathrm { i . e . } ,')],
                'prose_abbreviation_inside_math'),
            ([('text', '函数mi '), ('math', r'\mathrm{a}_{u}[f[u]]')],
                'possible_split_operator'),
            ([('text', '，那么minx '), ('math', r'{\mathrm{_{c}}}[f[u]]')],
                'possible_split_operator'),
            ([('text', '，那么minv '), ('math', r'{\mathrm{_{c}}}[f[v]]')],
                'possible_split_operator'),
            ([('text', '和argma '), ('math', r'\mathrm{x}_{u}[f[u]]')],
                'possible_split_operator')]:
            with self.subTest(reason=reason):
                index = self.index(leaves); before = deepcopy(index.source)
                rows = formula_prose_issues(index)
                self.assertEqual(len(rows), 1)
                self.assertIn(reason, rows[0]['reasons'])
                self.assertEqual(rows[0]['page'], 5)
                self.assertEqual(index.source, before)

    def test_decimals_ellipses_balanced_math_and_separate_groups_stay_clear(self):
        for formula in ['0.25', 'x...', r'x\ldots', r'\dot{x}',
                        r'\left[2^{n}\right.', r'\left. f[x]\right|_{x=0}',
                        r'\operatorname{argmin}_{u}[f[u]]']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '函数'), ('math', formula), ('text', '。')])), [])
        index = self.index([('math', 'x.'), ('text', '。')])
        index.atoms[1]['group'] = 'other'
        index = SourceIndex(index.source)
        self.assertEqual(formula_prose_issues(index), [])

    def test_ocr_words_panel_labels_and_decorated_relations_are_review_only(self):
        for formula, reason in [
            (r'\quad q u a l i t y .', 'possible_prose_word_inside_math'),
            (r'Pr(x)\; (\mathrm { r i g h t })', 'possible_prose_word_inside_math'),
            (r'\mathrm{a)}', 'possible_panel_label_inside_math'),
            (r's_t . \mathrm { \quad a ) }', 'possible_panel_label_inside_math'),
            (r's_t . \mathrm { ~ a ) }', 'possible_panel_label_inside_math'),
            (r'x+\text{\qquad b)}', 'possible_panel_label_inside_math'),
            (r'\log[y]>\bar{\mathbb{E}}[\log[y]]', 'possible_accent_on_expectation'),
            (r'\bar{P r}(x|z)', 'possible_accent_on_relation_or_probability'),
            (r'Pr(y=1|x)\bar{<}0.5', 'possible_accent_on_relation_or_probability'),
            (r'Pr(z|x)\propto\widetilde{Pr(x|z)}Pr(z)',
             'possible_accent_on_relation_or_probability'),
            (r'Pr(y\widetilde{=}1|x)', 'possible_accent_on_relation_or_probability')]:
            with self.subTest(formula=formula):
                index = self.index([('math', formula)], 'chart_caption')
                before = deepcopy(index.source)
                rows = formula_prose_issues(index)
                self.assertIn(reason, rows[0]['reasons'])
                self.assertEqual(index.source, before)

    def test_separators_require_same_group_visible_prose(self):
        for formula, after, reason in [
            ('x=0,', '、', 'math_separator_before_prose_punctuation'),
            ('x;', '的区域', 'math_separator_before_prose_continuation'),
            (r'\theta,', '，我们得到', 'math_separator_before_prose_punctuation')]:
            rows = formula_prose_issues(self.index([('math', formula), ('text', after)]))
            self.assertIn(reason, rows[0]['reasons'])
        self.assertEqual(formula_prose_issues(self.index([('math', 'x,')])), [])
        for formula in [r'x\,', r'x\;']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', formula), ('text', '的概率')])), [])

    def test_legitimate_math_commands_accents_and_short_products_stay_clear(self):
        for formula in [r'\bar{x}<0', r'\widetilde{f}[x]=y', r'\overline{AB}',
                        r'\dot{\mathbf{f}}', r'\operatorname{argmax}_x f[x]',
                        r'\mathrm{mlp}[x]', 'xyz', r'\tilde{\mu}',
                        r'\widetilde{\mathbf{x}}\geq 0']:
            with self.subTest(formula=formula):
                self.assertEqual(formula_prose_issues(self.index([('math', formula)])), [])
        for formula in [r'\bar{x}\mathbb{E}[y]', r'\overline{\mathbf{E}}',
                        r'\mathrm{pie.g.}', r'\mathrm{a+b)}',
                        r'\text{\quad a + b)}']:
            with self.subTest(formula=formula):
                self.assertEqual(formula_prose_issues(self.index([('math', formula)])), [])

    def test_code_images_displays_and_unrelated_word_suffixes_are_excluded(self):
        for role in ['code', 'code_body', 'image_body', 'chart_body', 'header', 'footer']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', 'x.'), ('text', '。')], role)), [])
        self.assertEqual(formula_prose_issues(self.index([
            ('display_math', 'x.'), ('text', '。')])), [])
        self.assertEqual(formula_prose_issues(self.index([
            ('text', 'programmi '), ('math', r'\mathrm{a}_{u}')])), [])
        # A caption nested in an image group is visible prose, unlike the
        # image body's extraction metadata, and must still be reviewed.
        self.assertEqual(len(formula_prose_issues(self.index([
            ('math', 'x.'), ('text', '。')], 'image_caption'))), 1)

    def test_fragmented_function_and_script_candidates_preserve_source(self):
        for leaves, reason in [
            ([('text', '神经网络 f'), ('math', r'\mathrm{f}[\mathbf{x},\phi]')],
             'possible_repeated_function_prefix'),
            ([('text', 'output f'), ('math', '_1'), ('math', '[x]')],
             'possible_script_without_base'),
            ([('math', ' _{2}')], 'possible_script_without_base')]:
            index = self.index(leaves); before = deepcopy(index.source)
            rows = formula_prose_issues(index)
            self.assertEqual(len(rows), 1)
            self.assertIn(reason, rows[0]['reasons'])
            self.assertEqual(index.source, before)
        for before, formula in [('of', r'\mathrm{f}[x]'),
                                ('f', r'\mathrm{g}[x]'),
                                ('f', r'\mathrm{f}+1'), ('f', 'f[x]')]:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', before), ('math', formula)])), [])
        for formula in ['^1', '^*', r'^{\ast}']:
            self.assertEqual(formula_prose_issues(self.index([
                ('text', '习题'), ('math', formula)])), [])

    def test_accented_operator_before_probability_is_review_only(self):
        for formula in [r'\tilde { \mathbf { \nabla } } P r (y|x)',
                        r'\widetilde{\nabla}Pr[y|x]']:
            index = self.index([('math', formula)], 'image_caption')
            before = deepcopy(index.source)
            self.assertIn('possible_decorated_probability_prefix',
                          formula_prose_issues(index)[0]['reasons'])
            self.assertEqual(index.source, before)
        for formula in [r'\nabla Pr(y|x)', r'\tilde{\mathbf{x}}Pr(y|x)',
                        r'\tilde{\nabla}f[x]', r'\tilde{\nabla}+Pr(y|x)']:
            self.assertEqual(formula_prose_issues(self.index([('math', formula)])), [])

    def test_duplicate_named_function_with_script_is_a_source_preserving_candidate(self):
        for formula in [r'\mathrm{Special}_0[x]', r'\mathrm {Special}_{n}^{2}[x]']:
            index = self.index([('text', '函数Special'), ('math', formula), ('text', '是归一化项。')])
            before = deepcopy(index.source)
            row, = formula_prose_issues(index)
            self.assertIn('possible_repeated_function_prefix', row['reasons'])
            self.assertEqual(index.source, before)
        for before, formula in [('Special', r'\mathrm{Different}_0[x]'),
                                ('MySpecial', r'\mathrm{Special}_0[x]'),
                                ('Special', r'\mathrm{Special}_0+1'),
                                ('Special', r'\mathrm{Special}_{\alpha}[x]')]:
            rows = formula_prose_issues(self.index([('text', before), ('math', formula)]))
            self.assertFalse(any('possible_repeated_function_prefix' in r['reasons'] for r in rows))

    def test_prefixed_angle_tuple_requests_review_without_rewriting(self):
        reason = 'possible_prose_prefix_inside_inline_tuple'
        for formula in [
                r'\begin{aligned}{\operatorname{a b c}<}&{x_i,y_i,z_{i+1}>}\\\end{aligned}',
                r'\mathrm{frag}<u,v,w>',
                r'\text{named}<u,v,w>']:
            index = self.index([('text', '元组'), ('math', formula)])
            before = deepcopy(index.source)
            self.assertTrue(any(reason in r['reasons'] for r in formula_prose_issues(index)))
            self.assertEqual(index.source, before)
        for formula in [r'<u,v,w>', r'\operatorname{Pr}[u,v,w]',
                        r'\mathrm{rank}<n', r'\mathrm{f}<u,v,w>',
                        r'\operatorname{op}<u,v>', r'\mathrm{word}+<u,v,w>']:
            self.assertFalse(any(reason in r['reasons'] for r in
                formula_prose_issues(self.index([('math', formula)]))))
        for role in ['code', 'code_body', 'image_body', 'header', 'footer']:
            self.assertEqual(formula_prose_issues(self.index([
                ('math', r'\mathrm{frag}<u,v,w>')], role)), [])
        self.assertEqual(formula_prose_issues(self.index([
            ('display_math', r'\operatorname{map}<u,v,w>')])), [])
