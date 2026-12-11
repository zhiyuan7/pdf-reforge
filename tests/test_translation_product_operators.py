"""Protected operator context must not create another visible operator."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.translation import Translator, protect
from book_pipeline.publishing.formula_prose_review import formula_prose_issues
from tests.test_auto_ingestion import Client
from book_pipeline.ingestion.source import SourceIndex


def make_index(leaves, role="text"):
    return SourceIndex(dict(atoms=[dict(id=f"a{i}",group="g",page=4,
        kind=kind,role=role,content=text,length=len(text))
        for i,(kind,text) in enumerate(leaves)]))


class TranslationProductOperatorTests(unittest.TestCase):
    def test_latin1_operators_are_protected_with_their_operand_counts(self):
        for operator in ['×', '÷']:
            text = f'A grid has 7 {operator} 5 cells and 7 {operator} 5 values.'
            protected, values = protect(text)
            self.assertEqual(values, ['7', operator, '5', '7', operator, '5'])
            self.assertNotIn(operator, protected)
            client = Client(lambda p:dict(items=[dict(id='caption',
                text='网格包含'+''.join(f'⟪KEEP_{n}⟫' for n in range(3))+
                     '个单元和'+''.join(f'⟪KEEP_{n}⟫' for n in range(3,6))+'个值。')],terms={}))
            result = Translator(client).translate([dict(id='caption',text=text)])
            self.assertEqual(result['caption'], f'网格包含7{operator}5个单元和7{operator}5个值。')

    def test_readable_formula_context_cannot_be_copied_beside_placeholder(self):
        for command, glyph in [('times','×'),('div','÷')]:
            source = 'Each patch has 7$\\'+command+'$5 cells.'
            for prefix, suffix in [(glyph,''),('',glyph),(glyph,glyph)]:
                client = Client(dict(items=[dict(id='caption',
                    text='每个补丁包含⟪KEEP_0⟫'+prefix+'⟪KEEP_1⟫'+suffix+'⟪KEEP_2⟫个单元。')],terms={}))
                with self.subTest(command=command,prefix=prefix,suffix=suffix):
                    with self.assertRaisesRegex(ValueError,'unexpected literal values'):
                        Translator(client).translate([dict(id='caption',text=source)])
            client = Client(dict(items=[dict(id='caption',
                text='每个补丁包含⟪KEEP_0⟫⟪KEEP_1⟫⟪KEEP_2⟫个单元。')],terms={}))
            translated = Translator(client).translate([dict(id='caption',text=source)])
            self.assertEqual(translated['caption'],'每个补丁包含7$\\'+command+'$5个单元。')

    def test_repeated_boundary_operators_are_diagnostic_and_source_bound(self):
        for command, glyph in [('times','×'),('div','÷'),('cdot','⋅'),('otimes','⊗')]:
            for left, formula, right in [
                    ('尺寸为7'+glyph, '\\'+command, '5。'),
                    ('尺寸为7', '\\'+command, glyph+'5。'),
                    ('张量'+glyph, '\\'+command+' B', '。'),
                    ('张量', 'A\\'+command, glyph+'B。')]:
                with self.subTest(command=command,left=left,formula=formula,right=right):
                    index = make_index([('text',left),('math',formula),('text',right)],
                                       role='image_caption')
                    before = deepcopy(index.source)
                    row, = formula_prose_issues(index)
                    self.assertIn('possible_repeated_boundary_operator',row['reasons'])
                    self.assertEqual(index.source,before)
            index = make_index([('text','尺寸为7'+glyph),('math','\\'+command),('text','5。')])
            left = index.atoms[0]['content']
            correction = dict(atom='a0',start_offset=len(left)-1,end_offset=len(left),
                              expected=glyph,replacement='')
            self.assertEqual(formula_prose_issues(index,[correction]),[])

    def test_distinct_operators_code_and_group_boundaries_are_not_duplicates(self):
        for left, formula, right in [('尺寸为7',r'\times','5。'),
                                     ('尺寸为7×','A', '×5。'),
                                     ('张量⊗',r'\times B','。')]:
            index = make_index([('text',left),('math',formula),('text',right)])
            self.assertFalse(any('possible_repeated_boundary_operator' in r['reasons']
                                 for r in formula_prose_issues(index)))
        for role in ['code_body','image_body','header']:
            index = make_index([('text','7×'),('math',r'\times'),('text','×5')],role)
            self.assertEqual(formula_prose_issues(index),[])
        index = make_index([('text','7×'),('math',r'\times'),('text','5')])
        index.atoms[0]['group']='other'
        self.assertFalse(any('possible_repeated_boundary_operator' in r['reasons']
                             for r in formula_prose_issues(SourceIndex(index.source))))
