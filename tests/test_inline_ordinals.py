"""Ordinal prose reaches translation while real mathematical powers stay opaque."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.config import digest, load_config, read
from book_pipeline.ingestion.source import load_source
from book_pipeline.ingestion.translation import inline_ordinal, literal_inline_ordinals, translate_source
from tests.test_auto_ingestion import Client, middle_source


class InlineOrdinalTests(unittest.TestCase):
    def test_spaced_ocr_suffix_is_exposed_with_original_formula_audited(self):
        for formula, suffix in [(r'k ^ { t h }', 'th'),
                                (r'2^{\mathrm{n d}}', 'nd'),
                                (r'j\text{r d}', 'rd'),
                                ('1^{s\nt}', 'st')]:
            node = dict(type='text', content=[dict(type='equation_inline', content=formula),
                                             dict(type='text', content=' column')])
            row, = literal_inline_ordinals(node)
            self.assertEqual(row['suffix'], suffix)
            self.assertEqual(row['original']['content'], formula)
            self.assertEqual(node['content'][1]['content'], '-'+suffix)
        for formula in [r'k^{t h+x}', r'k^{t\,h}', r'k^{t{h}}',
                        r'k_i^{t h}', r'k^{t h}y', r'k^{t h}_i']:
            self.assertIsNone(inline_ordinal(formula), formula)
        node = dict(type='text', content=[dict(type='equation_inline', content='x^{t h}'),
                                         dict(type='text', content=' is a power')])
        before = deepcopy(node)
        self.assertEqual(literal_inline_ordinals(node), [])
        self.assertEqual(node, before)

    def test_native_whitespace_leaves_and_tex_spacing_keep_original_paths(self):
        for formula in [r'n\text{th}\ ', r'k^{\mathrm{th}}\,', r'12^{th}\quad']:
            node = dict(type='text', content=[dict(type='equation_inline', content=formula),
                dict(type='text', content=' '), dict(type='text', content='nearest '),
                dict(type='text', content='neighbor')])
            row, = literal_inline_ordinals(node)
            self.assertEqual(row['path'], ['content', 0])
            self.assertEqual(row['original']['content'], formula)
            self.assertEqual(node['content'][0]['content'], row['index'])
            self.assertEqual(''.join(c['content'] for c in node['content'][1:]), '-th nearest neighbor')

    def test_ordinal_of_a_count_preserves_both_math_nodes(self):
        node = dict(type='text', content=[dict(type='equation_inline', content='b^{th}'),
            dict(type='text', content=' of the '), dict(type='equation_inline', content='B'),
            dict(type='text', content=' '),dict(type='text', content='batches in an epoch')])
        row, = literal_inline_ordinals(node)
        self.assertEqual(row['index'], 'b')
        self.assertEqual([c['content'] for c in node['content'] if c['type']=='equation_inline'], ['b','B'])

    def test_compound_object_and_ambiguous_count_boundaries(self):
        node = dict(type='text', content=[dict(type='equation_inline', content='h^{th}'),
            dict(type='text', content=' self-attention mechanism')])
        self.assertEqual(len(literal_inline_ordinals(node)), 1)
        for middle, tail in [('B+1', ' batches'), ('B', ' powers'), ('B', ' batchwise')]:
            node = dict(type='text', content=[dict(type='equation_inline', content='b^{th}'),
                dict(type='text', content=' of the '), dict(type='equation_inline', content=middle),
                dict(type='text', content=tail)])
            before = deepcopy(node)
            self.assertEqual(literal_inline_ordinals(node), [])
            self.assertEqual(node,before)
        node = dict(type='text', content=[dict(type='equation_inline', content='n^{th}'),
            dict(type='text', content=' '),dict(type='image_body',content=''),
            dict(type='text',content='output')])
        self.assertEqual(literal_inline_ordinals(node), [])

    def test_complete_formula_guard_for_baseline_and_superscript_forms(self):
        for formula in [r'n\text{th}+k',r'n\text{th}_i',r'n^{th}x',r'n_i^{th}',
                        r'0^{th}',r'\mathbf{n}^{th}',r'n^{ab}',r'n^{th}\times']:
            self.assertIsNone(inline_ordinal(formula), formula)

    def test_suffix_is_exposed_only_for_complete_index_and_following_object(self):
        for formula in ['j^{th}', r'j^{\text{th}}', r'2^{\mathrm{nd}}']:
            node = dict(type='text', content=[dict(type='text', content='the '),
                dict(type='equation_inline', content=formula, bbox=[.1,.2,.3,.4]),
                dict(type='text', content=' output')])
            before = deepcopy(node)
            row, = literal_inline_ordinals(node)
            self.assertEqual(row['original'], before['content'][1])
            self.assertEqual(row['path'], ['content', 1])
            self.assertEqual(node['content'][1]['content'], formula[0])
            self.assertEqual(node['content'][2]['content'], '-'+row['suffix'])
            self.assertEqual(node['content'][1]['bbox'], before['content'][1]['bbox'])
            self.assertEqual(literal_inline_ordinals(node), [])

    def test_real_math_ambiguous_context_and_opaque_containers_stay_unchanged(self):
        for formula, after in [('j^{th}+k', ' output'), ('j_i^{th}', ' output'),
                               ('x^{th}', ' is positive'), ('x^{th}', '次'),
                               ('x^{ab}', ' output'), ('x^{th}', ' outputting'),
                               ('j^{th}', '')]:
            node = dict(type='text', content=[dict(type='equation_inline',content=formula),
                                            dict(type='text',content=after)])
            before = deepcopy(node)
            self.assertEqual(literal_inline_ordinals(node), [])
            self.assertEqual(node, before)

    def test_object_modifiers_keep_the_suffix_out_of_math(self):
        for noun in [' hidden unit', ' training input', ' test example', ' nearest neighbor', ' batch',
                     ' pair', ' edge']:
            node = dict(type='image_caption', content=[dict(type='equation_inline', content='k^{th}'),
                                                     dict(type='text', content=noun)])
            row, = literal_inline_ordinals(node)
            self.assertEqual(row['index'], 'k')
            self.assertEqual(node['content'][1]['content'], '-th')
            self.assertEqual(node['content'][2]['content'], noun)

    def test_opaque_containers_do_not_expose_nested_suffixes(self):
        for role in ['equation', 'code', 'code_body', 'header', 'footer']:
            node = dict(type=role, content=[dict(type='equation_inline', content='j^{th}'),
                                           dict(type='text', content=' output')])
            before = deepcopy(node)
            self.assertEqual(literal_inline_ordinals(node), [])
            self.assertEqual(node, before)

    def test_full_translation_preserves_index_and_original_source_with_audited_suffix(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            pdf, source = middle_source(root, [('text', [dict(type='text', content='The '),
                dict(type='equation_inline', content=r'j^{\text{th}}'),
                dict(type='text', content=' output equals '),
                dict(type='equation_inline', content='x^{th}+y'),
                dict(type='text', content='.')])])
            before = digest(source/'middle_json.json')
            def answer(payload):
                row, = payload['items']
                self.assertIn('⟪KEEP_0⟫-th output', row['text'])
                return dict(items=[dict(id=row['id'], text='第⟪KEEP_0⟫个输出等于⟪KEEP_1⟫。')], terms={})
            client = Client(answer)
            out = translate_source(pdf, source, root/'translated', load_config(), client=client)
            atoms = load_source(pdf, out)['atoms']
            self.assertEqual([a['content'] for a in atoms if a['kind']=='math'], ['j', 'x^{th}+y'])
            self.assertEqual(''.join(a['content'] for a in atoms), '第j个输出等于x^{th}+y。')
            row, = read(out/'manifest.json')['translation']['literal_inline_ordinals']
            self.assertEqual(row['original']['content'], r'j^{\text{th}}')
            self.assertEqual(digest(source/'middle_json.json'), before)
            translate_source(pdf, source, out, load_config(), client=client)
            self.assertEqual(len(client.calls), 1)

    def test_native_split_count_translates_as_a_complete_paragraph(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            pdf, source = middle_source(root, [('text', [dict(type='text', content='The '),
                dict(type='equation_inline', content=r'b^{th}\ '),
                dict(type='text', content=' '), dict(type='text', content='of the '),
                dict(type='equation_inline', content='B'), dict(type='text', content=' '),
                dict(type='text', content='batches has '),
                dict(type='equation_inline', content='s^2'), dict(type='text', content=' values.')])])
            def answer(payload):
                row, = payload['items']
                self.assertIn('⟪KEEP_0⟫-th of the ⟪KEEP_1⟫ batches', row['text'])
                return dict(items=[dict(id=row['id'],text='共⟪KEEP_1⟫个批次中的第⟪KEEP_0⟫个有⟪KEEP_2⟫个值。')], terms={})
            out = translate_source(pdf, source, root/'translated', load_config(), client=Client(answer))
            atoms = load_source(pdf, out)['atoms']
            self.assertEqual([a['content'] for a in atoms if a['kind']=='math'], ['B','b','s^2'])
            row, = read(out/'manifest.json')['translation']['literal_inline_ordinals']
            self.assertEqual(row['original']['content'], r'b^{th}\ ')
