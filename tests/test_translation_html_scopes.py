"""Chinese syntax may reorder math within an HTML scope, never across one."""
from copy import deepcopy
import unittest

from book_pipeline.ingestion.translation import Translator


class TranslationHTMLScopeTests(unittest.TestCase):
    def translate(self, source, answer):
        class Reply:
            def ask(self, task, prompt, payload, validator):
                result = dict(items=[dict(id='a', text=answer)], terms={})
                validator(result)
                return result
        return Translator(Reply()).translate([dict(id='a', text=source)])['a']

    def test_math_reorders_inside_paragraph_without_crossing_display(self):
        source = '<p>Apply $a$ to $b$.</p><div>$c$</div>'
        answer = '⟪KEEP_0⟫对⟪KEEP_2⟫应用⟪KEEP_1⟫。⟪KEEP_3⟫⟪KEEP_4⟫⟪KEEP_5⟫⟪KEEP_6⟫'
        self.assertEqual(self.translate(source, answer),
                         '<p>对$b$应用$a$。</p><div>$c$</div>')
        for bad in [answer.replace('KEEP_1', 'KEEP_x').replace('KEEP_5', 'KEEP_1').replace('KEEP_x', 'KEEP_5'),
                    answer.replace('KEEP_3', 'KEEP_x').replace('KEEP_4', 'KEEP_3').replace('KEEP_x', 'KEEP_4')]:
            with self.assertRaisesRegex(ValueError, 'HTML table tags reordered'):
                self.translate(source, bad)

    def test_cells_allow_local_word_order_but_preserve_inventory(self):
        source = '<table><tr><td>Apply $a$ to $b$.</td><td>Use $c$.</td></tr></table>'
        answer = ('⟪KEEP_0⟫⟪KEEP_1⟫⟪KEEP_2⟫对⟪KEEP_4⟫应用⟪KEEP_3⟫。'
                  '⟪KEEP_5⟫⟪KEEP_6⟫使用⟪KEEP_7⟫。⟪KEEP_8⟫⟪KEEP_9⟫⟪KEEP_10⟫')
        self.assertEqual(self.translate(source, answer),
            '<table><tr><td>对$b$应用$a$。</td><td>使用$c$。</td></tr></table>')
        crossed = answer.replace('KEEP_3', 'KEEP_x').replace('KEEP_7', 'KEEP_3').replace('KEEP_x', 'KEEP_7')
        with self.assertRaisesRegex(ValueError, 'HTML table tags reordered'):
            self.translate(source, crossed)

    def test_formatting_scope_cannot_lose_or_gain_a_formula(self):
        source = '<p>Use <em>$u$ and $v$</em> with $w$.</p>'
        answer = '⟪KEEP_0⟫使用⟪KEEP_1⟫⟪KEEP_3⟫与⟪KEEP_2⟫⟪KEEP_4⟫及⟪KEEP_5⟫。⟪KEEP_6⟫'
        self.assertEqual(self.translate(source, answer),
                         '<p>使用<em>$v$与$u$</em>及$w$。</p>')
        crossed = answer.replace('KEEP_2', 'KEEP_x').replace('KEEP_5', 'KEEP_2').replace('KEEP_x', 'KEEP_5')
        with self.assertRaisesRegex(ValueError, 'HTML table tags reordered'):
            self.translate(source, crossed)


if __name__ == '__main__':
    unittest.main()
