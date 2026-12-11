"""Reviewed prose edits cannot consume mathematics or overlap each other."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from book_pipeline.config import fingerprint
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import Renderer
from book_pipeline.publishing.text_corrections import validate_corrections, function_prefix_layout_edits, repeated_function_prefix


class TextCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.text = r'\text{Since } x/y=1 \quad \text{by (2.3).}'
        self.index = SourceIndex(dict(atoms=[dict(id='a', group='g', page=0,
            kind='display_math', content=self.text, length=len(self.text))]))

    def correction(self, expected, replacement, **changes):
        start = self.text.index(expected)
        return dict(atom='a', start_offset=start, end_offset=start+len(expected),
                    expected=expected, replacement=replacement, **changes)

    def validate(self, *items, source=None):
        return validate_corrections(self.index, dict(
            source_sha256=fingerprint(self.index.source) if source is None else source, items=list(items)))

    def test_source_bound_complete_labels_keep_math_and_input_verbatim(self):
        rows = [self.correction('by (2.3).', 'by (2.8).'), self.correction('Since ', 'Therefore ')]
        original = deepcopy(rows)
        accepted = self.validate(*rows)
        # Exercise the renderer's actual reverse-offset application, including
        # a length change before a second label and source-atom boundaries.
        with tempfile.TemporaryDirectory() as folder:
            renderer=Renderer(self.index,dict(corrections=accepted,joins=[],exclusions=[],bold_spans=[]),
                              [],[],Path(folder),{})
            result=renderer.content_fragment(self.index.atoms[0],0,len(self.text),False)
        self.assertIn(r'\text{Therefore } x/y=1 \quad \text{by (2.8).}',result)
        self.assertEqual(rows,original)
        self.assertEqual(self.index.atoms[0]['content'],self.text)
        accepted[0]['replacement']='changed'
        self.assertEqual(rows,original)

    def test_cross_label_or_partial_label_cannot_erase_formula(self):
        for expected in ('Since } x/y=1 \\quad \\text{by (2.3).', 'by (2.3)', 'x/y'):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError,'complete plain text label'):
                self.validate(self.correction(expected,'one label'))

    def test_raw_tex_syntax_cannot_change_math_outside_label(self):
        for replacement in ('new}x{', r'\frac{x}{y}', '$x$', 'a%b', 'a&b', 'a#b', 'a_b', 'a^b', 'a~b'):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError,'complete plain text label'):
                self.validate(self.correction('by (2.3).',replacement))

    def test_duplicate_nested_and_partial_overlap_rejected_but_adjacent_text_edits_allowed(self):
        self.text='abcdef'
        self.index.atoms[0].update(kind='text',content=self.text,length=len(self.text))
        for left,right in (('abc','abc'),('abcd','bc'),('abcd','cdef')):
            with self.subTest(left=left,right=right), self.assertRaisesRegex(ValueError,'overlap'):
                self.validate(self.correction(left,'x'),self.correction(right,'y'))
        self.assertEqual(len(self.validate(self.correction('abc','x'),self.correction('def','y'))),2)

    def test_stale_source_mismatched_text_unknown_atom_and_invalid_offsets_fail_closed(self):
        valid=self.correction('by (2.3).','by (2.8).')
        with self.assertRaisesRegex(ValueError,'edited source'):self.validate(valid,source='stale')
        for changes in (dict(atom='unknown'),dict(start_offset=True),dict(start_offset=1.0),
                        dict(end_offset=None),dict(expected='different'),dict(replacement=None)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.validate({**valid,**changes})
        for kind in ('image','table'):
            self.index.atoms[0]['kind']=kind
            with self.assertRaises(ValueError):self.validate(valid)

    def test_only_exact_native_duplicate_prefix_deletion_preserves_layout(self):
        atoms=[dict(id='text',group='g',page=0,kind='text',role='text',block_type='text',
                    extraction_method='native',content='模型 f',length=4),
               dict(id='math',group='g',page=0,kind='math',role='text',content=r'\mathbf{f}[x]',length=13)]
        index=SourceIndex(dict(atoms=atoms))
        row=dict(atom='text',start_offset=3,end_offset=4,expected='f',replacement='')
        self.assertEqual(function_prefix_layout_edits(index,[row]),{'text'})
        for changes in (dict(replacement='g'),dict(start_offset=2,expected=' f'),dict(end_offset=3)):
            self.assertEqual(function_prefix_layout_edits(index,[{**row,**changes}]),set())
        self.assertEqual(function_prefix_layout_edits(index,[row,row]),set())
        for key,value in [('kind','math'),('extraction_method','ocr'),('role','footnote'),('block_type','paragraph_title')]:
            other=deepcopy(index.source);other['atoms'][0][key]=value
            self.assertEqual(function_prefix_layout_edits(SourceIndex(other),[row]),set())
        other=deepcopy(index.source);other['atoms'][1]['group']='separate'
        self.assertEqual(function_prefix_layout_edits(SourceIndex(other),[row]),set())

    def test_scripted_function_requires_reviewed_deletion_of_the_complete_name(self):
        text='归一化项Special'
        formula=r'\mathrm{Special}_{0}[x]'
        atoms=[dict(id='text',group='g',page=0,kind='text',role='text',block_type='text',
                    extraction_method='native',content=text,length=len(text)),
               dict(id='math',group='g',page=0,kind='math',role='text',content=formula,length=len(formula))]
        index=SourceIndex(dict(atoms=atoms));original=deepcopy(index.source)
        row=dict(atom='text',start_offset=4,end_offset=len(text),expected='Special',replacement='')
        validated=validate_corrections(index,dict(source_sha256=fingerprint(index.source),items=[row]))
        self.assertEqual(function_prefix_layout_edits(index,validated),{'text'})
        for changes in [dict(start_offset=5,expected='pecial'),dict(replacement='特殊函数')]:
            self.assertEqual(function_prefix_layout_edits(index,[{**row,**changes}]),set())
        self.assertEqual(index.source,original)

    def test_reviewed_bare_function_deletion_retains_native_layout(self):
        text='可逆函数q'
        atoms=[dict(id='text',group='g',page=0,kind='text',role='text',block_type='text',
                    extraction_method='native',content=text,length=len(text)),
               dict(id='math',group='g',page=0,kind='math',role='text',content='q[x]',length=4)]
        index=SourceIndex(dict(atoms=atoms));original=deepcopy(index.source)
        row=dict(atom='text',start_offset=4,end_offset=5,expected='q',replacement='')
        validated=validate_corrections(index,dict(source_sha256=fingerprint(index.source),items=[row]))
        self.assertEqual(function_prefix_layout_edits(index,validated),{'text'})
        for changes in [dict(replacement='p'),dict(start_offset=3,expected='数q')]:
            self.assertEqual(function_prefix_layout_edits(index,[{**row,**changes}]),set())
        self.assertEqual(index.source,original)

    def test_flattened_subscript_duplicate_needs_exact_complete_reviewed_deletion(self):
        text='可逆映射qj'
        formula=r'\mathbf{q}_{j}[z]'
        atoms=[dict(id='text',group='g',page=0,kind='text',role='text',block_type='text',
                    extraction_method='native',content=text,length=len(text)),
               dict(id='math',group='g',page=0,kind='math',role='text',content=formula,length=len(formula))]
        index=SourceIndex(dict(atoms=atoms));original=deepcopy(index.source)
        self.assertEqual(repeated_function_prefix(text,formula),(4,6))
        row=dict(atom='text',start_offset=4,end_offset=6,expected='qj',replacement='')
        validated=validate_corrections(index,dict(source_sha256=fingerprint(index.source),items=[row]))
        self.assertEqual(function_prefix_layout_edits(index,validated),{'text'})
        for patch in [dict(end_offset=5,expected='q'),dict(start_offset=5,expected='j'),dict(replacement='q')]:
            self.assertEqual(function_prefix_layout_edits(index,[{**row,**patch}]),set())
        self.assertEqual(index.source,original)

    def test_flattened_script_candidate_abstains_for_mismatch_power_and_compound_scripts(self):
        for formula in [r'\mathbf{q}_k[z]',r'\mathbf{q}^j[z]',r'\mathbf{q}_j^2[z]',
                        r'\mathbf{q}_{j+1}[z]',r'q_j[z]']:
            self.assertIsNone(repeated_function_prefix('可逆映射qj',formula))
        self.assertIsNone(repeated_function_prefix('可逆映射q j',r'\mathbf{q}_j[z]'))

    def test_flattened_simple_numeric_and_alphanumeric_subscripts(self):
        for text,formula in [('映射q2',r'\mathbf{q}_2[z]'),
                             ('映射qj2',r'\mathrm{q}_{j2}[z]')]:
            self.assertEqual(repeated_function_prefix(text,formula),(2,len(text)))
        for text in ['映射q3','映射2q2','映射q2plus']:
            self.assertIsNone(repeated_function_prefix(text,r'\mathbf{q}_2[z]'))


if __name__ == '__main__':
    unittest.main()
