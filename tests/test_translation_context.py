"""Protected formulas remain legible to the translator and immutable in output."""
import json
from pathlib import Path
import tempfile
import unittest

from book_pipeline.ai.client import DeepSeekClient, DecisionUncertain
from book_pipeline.config import fingerprint, load_config, save
from book_pipeline.ingestion.translation import PROMPT, Translator, source_phrase


class TranslationContextTests(unittest.TestCase):
    def test_source_or_alias_keeps_one_name_and_marks_both_as_seen(self):
        glossary = {'trust-region policy optimization':'信赖域策略优化',
                    'trpo':'信赖域策略优化'}
        item = dict(text='Use trust-region policy optimization or TRPO to control the update.')
        for full in ['⟪TERM:trust-region policy optimization⟫','信赖域策略优化']:
            with self.subTest(full=full):
                t = Translator(None, glossary)
                self.assertEqual(t.render(item, full+'或⟪TERM:trpo⟫以控制更新。'),
                                 '信赖域策略优化或TRPO以控制更新。')
                self.assertEqual(t.seen, set(glossary))
                self.assertEqual(t.render(dict(text='TRPO controls the next update.'),
                    '⟪TERM:trpo⟫控制下一次更新。'), '信赖域策略优化控制下一次更新。')

    def test_or_alias_requires_exact_definition_and_equal_meaning(self):
        for source in ['Use full model and FM.', 'Use full model or FMVariant.',
                       'Use full model or fm.', 'Use other full models or FM.']:
            with self.subTest(source=source):
                t = Translator(None, {'full model':'完整模型','fm':'完整模型'})
                self.assertEqual(t.render(dict(text=source),
                    '⟪TERM:full model⟫或⟪TERM:fm⟫。'),
                    '完整模型（full model）或完整模型（'+('FM' if ' FM.' in source else 'fm')+'）。')
        t = Translator(None, {'full model':'完整模型','fm':'不同方法'})
        self.assertEqual(t.render(dict(text='Use full model or FM.'),
            '⟪TERM:full model⟫或⟪TERM:fm⟫。'), '完整模型（full model）或不同方法（FM）。')

    def test_marked_mixed_script_name_owns_its_chinese_type_suffix(self):
        translator = Translator(None, {'spectral classifier':'Spectral分类器'},
                                seen={'spectral classifier'})
        self.assertEqual(translator.render(dict(text='Use a spectral classifier.'),
            '使用⟪TERM:spectral classifier⟫分类器。'), '使用Spectral分类器。')
        # Repeated source terms and independent prose are not a marker suffix.
        self.assertEqual(translator.render(dict(text='Compare spectral classifier spectral classifier.'),
            '⟪TERM:spectral classifier⟫分类器。'), 'Spectral分类器分类器。')
        self.assertEqual(translator.render(dict(text='Use a spectral classifier.'),
            '⟪TERM:spectral classifier⟫的分类器。'), 'Spectral分类器的分类器。')
        self.assertEqual(translator.render(dict(text='Use a spectral classifier. Classifier outputs follow.'),
            '⟪TERM:spectral classifier⟫\n\n分类器输出如下。'), 'Spectral分类器\n\n分类器输出如下。')
        self.assertEqual(Translator(None, {'spectral classifier':'谱分类器'}).render(
            dict(text='Use a spectral classifier.'), '⟪TERM:spectral classifier⟫分类器。'),
            '谱分类器（spectral classifier）分类器。')

    def test_configured_glossary_and_seen_use_canonical_term_keys(self):
        translator = Translator(None, {'  Modeling   Densities ': '密度建模',
                                       'GLOW': '生成流', 'Examples': '例题'},
                                seen={' MODELING densities ', 'EXAMPLES'})
        self.assertEqual(translator.glossary,
                         {'modeling densities': '密度建模', 'glow': '生成流'})
        self.assertEqual(translator.seen, {'modeling densities'})
        self.assertEqual(translator.render(dict(text='Modeling densities with GLOW.'),
                         '密度建模使用⟪TERM:GLOW⟫。'),
                         '密度建模使用生成流（GLOW）。')

    def test_mixed_case_glossary_is_validated_before_cached_reply_is_rendered(self):
        class CachedReply:
            def ask(self, task, prompt, payload, validator):
                self.payload = payload
                answer = dict(items=[dict(id='a', text='⟪TERM:Modeling densities⟫。')],
                              terms={})
                validator(answer)
                return answer
        client = CachedReply()
        translator = Translator(client, {'Modeling Densities': '密度建模'},
                                seen={'MODELING DENSITIES'})
        self.assertEqual(translator.translate([dict(id='a', text='Modeling densities.')]),
                         {'a': '密度建模。'})
        self.assertEqual(client.payload['glossary'], {'modeling densities': '密度建模'})

    def test_source_acronym_annotation_keeps_case_and_avoids_adjacent_duplicate(self):
        source = 'A generative adversarial network or GAN creates new samples.'
        for suffix in ['（GAN）', '(GAN)', '']:
            with self.subTest(suffix=suffix):
                translator = Translator(None, {'gan':'生成对抗网络'})
                result = translator.render(dict(text=source), '⟪TERM:gan⟫'+suffix+'生成新样本。')
                self.assertEqual(result, '生成对抗网络'+(suffix or '（GAN）')+'生成新样本。')
                self.assertEqual(translator.seen, {'gan'})
        self.assertEqual(Translator(None, {'gan':'生成对抗网络'}).render(
            dict(text=source), '生成对抗网络（GAN）生成新样本。'),
            '生成对抗网络（GAN）生成新样本。')

    def test_acronym_annotation_preserves_separate_source_repetitions_and_options(self):
        translator = Translator(None, {'mlp':'多层感知机'})
        item = dict(text='MLP and MLP are separate models.')
        self.assertEqual(translator.render(item, '⟪TERM:mlp⟫和⟪TERM:mlp⟫是两个模型。'),
                         '多层感知机（MLP）和多层感知机是两个模型。')
        self.assertEqual(Translator(None, {'mlp':'多层感知机'}).render(
            dict(text='MLP is a model.', annotate=False), '⟪TERM:mlp⟫是一个模型。'),
            '多层感知机是一个模型。')

    def test_multiword_annotation_preserves_embedded_source_acronym(self):
        for spelling in ['Probabilistic PCA', 'probabilistic PCA', 'Probabilistic\nPCA']:
            with self.subTest(spelling=spelling):
                translator = Translator(None, {'probabilistic pca': '概率主成分分析'})
                item = dict(text=spelling+' adds Gaussian noise.')
                self.assertEqual(translator.render(item, '⟪TERM:probabilistic pca⟫加入高斯噪声。'),
                    '概率主成分分析（'+' '.join(spelling.split())+'）加入高斯噪声。')
                self.assertEqual(translator.render(item, '⟪TERM:probabilistic pca⟫。'),
                                 '概率主成分分析。')
        self.assertEqual(Translator(None, {'linear models': '线性模型'}).render(
            dict(text='Linear models are useful.'), '⟪TERM:linear models⟫很有用。'),
            '线性模型（linear models）很有用。')

    def test_phrase_acronym_spelling_requires_complete_term_boundaries(self):
        self.assertEqual(Translator(None, {'pca model': '主成分模型'}).render(
            dict(text='XPCA models are different.'), '⟪TERM:pca model⟫。'),
            '主成分模型（pca model）。')

    def test_parenthetical_source_alias_is_not_a_nested_chinese_definition(self):
        glossary = {'generative adversarial networks': '生成对抗网络', 'gans': '生成对抗网络'}
        for seen in [set(), {'generative adversarial networks'}]:
            for left, right in [('（', '）'), ('(', ')')]:
                for full in ['⟪TERM:generative adversarial networks⟫', '生成对抗网络']:
                    with self.subTest(seen=seen, brackets=left, full=full):
                        translator = Translator(None, glossary, seen=seen)
                        result = translator.render(dict(text='Combine generative adversarial networks (GANs) with other models.'),
                            '结合'+full+left+'⟪TERM:gans⟫'+right+'的思想。')
                        self.assertEqual(result, '结合生成对抗网络'+left+'GANs'+right+'的思想。')
                        self.assertEqual(translator.render(dict(text='GANs create samples.'), '⟪TERM:gans⟫生成样本。'),
                                         '生成对抗网络生成样本。')

    def test_parenthetical_alias_requires_matching_meaning_and_source_definition(self):
        template = '⟪TERM:full model⟫（⟪TERM:fm⟫）。'
        for source in ['Use full model and FM.', 'Use other full models (FM).', 'Use full model (fm).']:
            with self.subTest(source=source):
                self.assertEqual(Translator(None, {'full model':'完整模型', 'fm':'完整模型'}).render(
                    dict(text=source), template), '完整模型（full model）（完整模型（'+('fm' if '(fm)' in source else 'FM')+'））。')
        self.assertEqual(Translator(None, {'full model':'完整模型', 'fm':'不同含义'}).render(
            dict(text='Use full model (FM).'), template), '完整模型（full model）（不同含义（FM））。')

    def test_source_definition_does_not_remove_separate_term_repetition(self):
        translator = Translator(None, {'full model':'完整模型', 'fm':'完整模型'})
        self.assertEqual(translator.render(dict(text='A full model (FM) differs from another full model.'),
            '⟪TERM:full model⟫（⟪TERM:fm⟫）不同于另一个⟪TERM:full model⟫。'),
            '完整模型（FM）不同于另一个完整模型。')
        self.assertEqual(Translator(None, {'full model':'完整模型', 'fm':'完整模型'}).render(
            dict(text='FM precedes the full model (FM) definition.'),
            '⟪TERM:fm⟫在⟪TERM:full model⟫（⟪TERM:fm⟫）定义前。'),
            '完整模型（FM）在完整模型（FM）定义前。')

    def test_mixed_case_source_alias_has_one_annotation(self):
        source = 'Use spherical linear interpolation or Slerp for the images.'
        for suffix in ['（Slerp）', '(Slerp)', '或Slerp', '']:
            with self.subTest(suffix=suffix):
                translator = Translator(None, {'slerp': '球面线性插值'})
                self.assertEqual(translator.render(dict(text=source),
                    '使用⟪TERM:slerp⟫'+suffix+'生成图像。'),
                    '使用球面线性插值'+(suffix or '（Slerp）')+'生成图像。')

    def test_alias_annotation_requires_exact_source_and_output_boundaries(self):
        for source, suffix in [('Use Slerp and another method.', '或Slerp'),
                               ('Use interpolation or Slerp.', '或SlerpVariant')]:
            with self.subTest(source=source, suffix=suffix):
                self.assertEqual(Translator(None, {'slerp': '球面线性插值'}).render(
                    dict(text=source), '⟪TERM:slerp⟫'+suffix),
                    '球面线性插值（Slerp）'+suffix)

    def test_spaced_url_underscores_preserve_identifier_but_do_not_exempt_prose(self):
        url = 'https : / / www . cs . toronto . edu / ~tijmen / csc321 / slides / lecture _ slides _ lec6.pdf'
        for source, valid in [(url, True), ('Please read the slides at '+url, False)]:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                config = {**load_config(), 'budget': None, 'attempts': 1}
                def transport(task, messages, settings):
                    payload = json.loads(messages[1]['content'][0]['text'])
                    return dict(content=json.dumps(dict(items=payload['items'],terms={})),
                        finish_reason='stop', usage=dict(prompt_tokens=20,completion_tokens=20))
                client = DeepSeekClient(config, directory, transport=transport, sleep=lambda _:None)
                if valid:
                    self.assertEqual(Translator(client).translate([dict(id='a',text=source)]), {'a':source})
                else:
                    with self.assertRaises(DecisionUncertain):
                        Translator(client).translate([dict(id='a',text=source)])

    def test_symbol_feedback_repairs_spelled_out_mathematical_names(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {**load_config(), 'budget': None, 'attempts': 2}
            feedback = []
            def transport(task, messages, settings):
                feedback.append(messages[-1]['content'])
                text = ('每个δ函数的面积为一。' if len(feedback)==1
                        else '每个⟪TERM:delta-functions⟫的面积为一。')
                return dict(content=json.dumps(dict(items=[dict(id='a',text=text)],
                    terms={'delta-functions':'狄拉克δ函数'} if len(feedback)>1 else {})),
                    finish_reason='stop', usage=dict(prompt_tokens=20,completion_tokens=20))
            client = DeepSeekClient(config, directory, transport=transport, sleep=lambda _:None)
            result = Translator(client).translate([dict(id='a',text='The delta-functions each have area one.')])
            self.assertEqual(result, {'a':'每个狄拉克δ函数（delta-functions）的面积为一。'})
            self.assertIn("unexpected literal values=['δ']", feedback[-1])
            self.assertIn('source-attested TERM markers', feedback[-1])

    def test_possessive_term_typography_keeps_source_attestation(self):
        for quote in ("'", '’', '‘', 'ʼ'):
            with self.subTest(quote=quote):
                self.assertTrue(source_phrase("Stirling's formula", 'Use Stirling'+quote+'s formula.'))
                self.assertTrue(source_phrase('Stirling'+quote+'s formula', "Use Stirling's formula."))
                self.assertFalse(source_phrase("Newton's formula", 'Use Stirling'+quote+'s formula.'))

    def test_typographic_possessive_translation_preserves_math(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {**load_config(), 'budget': None, 'attempts': 1}
            def transport(*args):
                return dict(content=json.dumps(dict(items=[dict(id='a',
                    text='利用⟪TERM:Stirling\'s formula⟫证明直径为一的球体体积⟪KEEP_0⟫趋于零。')],
                    terms={"Stirling's formula":'斯特林公式'})), finish_reason='stop',
                    usage=dict(prompt_tokens=20,completion_tokens=20))
            client = DeepSeekClient(config, directory, transport=transport, sleep=lambda _:None)
            result = Translator(client).translate([dict(id='a',
                text='Use Stirling’s formula to show the volume $V_d$ of a sphere of diameter one tends to zero.')])
            self.assertEqual(result, {'a':"利用斯特林公式（Stirling's formula）证明直径为一的球体体积$V_d$趋于零。"})

    def test_native_adjacent_coefficient_identifier_retains_exact_source_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {**load_config(), 'budget': None, 'attempts': 1}
            def transport(task, messages, settings):
                return dict(content=json.dumps(dict(items=[dict(id='a',
                    text='输出为⟪KEEP_0⟫h1 + ⟪KEEP_1⟫h2。')],terms={})),
                    finish_reason='stop', usage=dict(prompt_tokens=20,completion_tokens=20))
            client = DeepSeekClient(config, directory, transport=transport, sleep=lambda _:None)
            self.assertEqual(Translator(client).translate([dict(id='a',text='The output is φ1h1 + φ2h2.')]),
                             {'a':'输出为φ1h1 + φ2h2。'})
            for literal in ('h1 + h1','h3'):
                def bad(*args):
                    return dict(content=json.dumps(dict(items=[dict(id='a',
                        text='输出为⟪KEEP_0⟫'+literal+' + ⟪KEEP_1⟫h2。')],terms={})),
                        finish_reason='stop',usage=dict(prompt_tokens=20,completion_tokens=20))
                bad_client=DeepSeekClient(config,Path(directory)/literal,transport=bad,sleep=lambda _:None)
                with self.subTest(literal=literal),self.assertRaises(DecisionUncertain):
                    Translator(bad_client).translate([dict(id='a',text='The output is φ1h1 + φ2h2.')])

    def test_month_digits_are_rejected_then_retried_as_source_faithful_chinese(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {**load_config(), 'budget': None, 'attempts': 2}
            feedback = []
            def transport(task, messages, settings):
                feedback.append(messages[-1]['content'])
                text = ('于⟪KEEP_0⟫年12月出版。' if len(feedback)==1
                        else '于⟪KEEP_0⟫年十二月出版。')
                return dict(content=json.dumps(dict(items=[dict(id='a',text=text)],terms={})),
                            finish_reason='stop', usage=dict(prompt_tokens=20,completion_tokens=20))
            client = DeepSeekClient(config, directory, transport=transport, sleep=lambda _:None)
            result = Translator(client).translate([dict(id='a',text='Published in December 2023.')])
            self.assertEqual(result, {'a':'于2023年十二月出版。'})
            self.assertIn('Chinese numerals', feedback[-1])

    def test_per_item_formula_context_invalidates_opaque_cache_and_preserves_values(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {**load_config(), 'budget': None, 'attempts': 1}
            items = [dict(id='a', text='If $x<2$, then $y=3$.'),
                     dict(id='b', text='If $u>4$, then $v=5$.')]
            old_payload = dict(items=[dict(id=i['id'], text='If ⟪KEEP_0⟫, then ⟪KEEP_1⟫.')
                                      for i in items], glossary={})
            settings = dict(task='translate-book-zh', system=PROMPT, payload=old_payload,
                            images=[], model=config['model'], url=config['base_url'],
                            thinking=config['thinking'], max_tokens=config['max_tokens'])
            key = fingerprint(settings)
            wrong = dict(items=[dict(id=i['id'], text='无语义上下文的旧译文⟪KEEP_0⟫⟪KEEP_1⟫。')
                                for i in items], terms={})
            save(Path(directory)/(key+'.json'), dict(key=key, result=wrong, result_sha256=fingerprint(wrong)))
            calls = []
            def transport(task, messages, settings):
                payload = json.loads(messages[1]['content'][0]['text']); calls.append(payload)
                return dict(content=json.dumps(dict(items=[dict(id=i['id'], text='若⟪KEEP_0⟫，则⟪KEEP_1⟫。')
                                                            for i in items], terms={})), finish_reason='stop',
                            usage=dict(prompt_tokens=20, completion_tokens=20))
            client = DeepSeekClient(config, directory, transport=transport)
            result = Translator(client).translate(items)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['items'][0]['protected_values'], {'⟪KEEP_0⟫': '$x<2$', '⟪KEEP_1⟫': '$y=3$'})
            self.assertEqual(calls[0]['items'][1]['protected_values'], {'⟪KEEP_0⟫': '$u>4$', '⟪KEEP_1⟫': '$v=5$'})
            self.assertEqual(result, {'a': '若$x<2$，则$y=3$。', 'b': '若$u>4$，则$v=5$。'})
            # The same signature can resume without another request.
            self.assertEqual(Translator(client).translate(items), result)
            self.assertEqual(len(calls), 1)

    def test_readable_context_does_not_allow_literal_formula_instead_of_placeholder(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {**load_config(), 'budget': None, 'attempts': 1}
            def transport(*args):
                return dict(content=json.dumps(dict(items=[dict(id='a', text='若$x<2$，则$y=3$。')], terms={})),
                            finish_reason='stop', usage=dict(prompt_tokens=20, completion_tokens=20))
            client = DeepSeekClient(config, directory, transport=transport)
            with self.assertRaises(DecisionUncertain):
                Translator(client).translate([dict(id='a', text='If $x<2$, then $y=3$.')])

    def test_context_cannot_be_duplicated_beside_valid_tokens(self):
        for leaked in ('$x<2$', '2', '<em>', 'https://example.org'):
            with self.subTest(leaked=leaked), tempfile.TemporaryDirectory() as directory:
                config = {**load_config(), 'budget': None, 'attempts': 1}
                def transport(*args):
                    return dict(content=json.dumps(dict(items=[dict(id='a', text='若⟪KEEP_0⟫，则⟪KEEP_1⟫。 '+leaked)], terms={})),
                                finish_reason='stop', usage=dict(prompt_tokens=20, completion_tokens=20))
                client = DeepSeekClient(config, directory, transport=transport)
                with self.assertRaises(DecisionUncertain):
                    Translator(client).translate([dict(id='a', text='If $x<2$, then $y=3$.')])


if __name__ == '__main__':
    unittest.main()
