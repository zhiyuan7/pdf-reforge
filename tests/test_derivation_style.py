"""Displayed derivations retain readable fractions without changing matrices."""
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.derivation_style import display_derivation_arrays
from book_pipeline.publishing.latex import write_project


class DerivationStyleTests(unittest.TestCase):
    def test_only_style_declarations_added_with_delimiters_and_row_bytes_preserved(self):
        for column in ('l', 'c', 'r'):
            tex = (r'\left|\begin{array} { '+column+r' } \frac{1}{2}\sum_{i=1}^n x_i '
                   r'\\ = \frac{n}{2} \\ \leq n \end{array}\right|')
            styled, count = display_derivation_arrays(tex)
            self.assertEqual(count, 1)
            self.assertEqual(styled.count(r'\displaystyle '), 3)
            self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
            self.assertEqual(display_derivation_arrays(styled), (styled, 0))

    def test_matrices_cases_nested_explicit_styles_and_uncertain_rows_abstain(self):
        for body, column in [
                (r'1\\2', 'l'), (r'x&=\frac{1}{2}\\y&=2', 'll'),
                (r'x&\frac{1}{2}\\=y&2', 'l'),
                (r'\frac{1}{2}\\x=2', 'c'),
                (r'\textstyle\frac{1}{2}\\=2', 'l'),
                (r'\frac{1}{2}\\[2pt]=2', 'l'),
                (r'\frac{1}{2}\\*=2', 'l'),
                (r'\frac{1}{2}\\', 'l'),
                (r'\frac{1}{2}\\=\begin{matrix}1\\2\end{matrix}', 'l'),
                (r'\frac{1}{2} % comment'+'\n'+r'\\=2', 'l'),
                (r'\frac{1}{2}\\=2}', 'l')]:
            tex = r'\begin{array}{'+column+'}'+body+r'\end{array}'
            with self.subTest(tex=tex):
                self.assertEqual(display_derivation_arrays(tex), (tex, 0))
        tex = r'\begin{cases}\frac{1}{2}\\=2\end{cases}'
        self.assertEqual(display_derivation_arrays(tex), (tex, 0))
        inner = r'\begin{array}{l}\frac{1}{2}\\=2\end{array}'
        for tex in [r'x^{'+inner+'}', r'\textstyle '+inner,
                    r'\begin{pmatrix}'+inner+r'\end{pmatrix}',
                    r'\begin{cases}'+inner+r'\end{cases}', '{'+inner+'}',
                    inner+'+'+inner]:
            self.assertEqual(display_derivation_arrays(tex), (tex, 0))

    def test_relation_alignment_cells_receive_style_without_changing_math(self):
        tex = (r'\begin{array}{l c l}p(x)&=&\int p(x,z)dz\\'
               r'&=&\frac{1}{N}\sum_{n=1}^{N}p(x,z_n)\\'
               r'&\approx&\frac{1}{3}\end{array}')
        styled, count = display_derivation_arrays(tex)
        self.assertEqual(count, 1)
        self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
        self.assertEqual(styled.count(r'\displaystyle '), 9)
        self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for body in [r'a&b&\frac{1}{2}\\c&d&e',
                     r'\hline a&=&\frac{1}{2}\\b&=&c',
                     r'a&=&\frac{1}{2}\\\cline{1-3}b&=&c',
                     r'a&=&\frac{1}{2}\\b&c&d',
                     r'a&=&\frac{1}{2}\\b&=&',
                     r'a&=&\frac{1}{2}\\b&=&c&d']:
            matrix = r'\begin{array}{ccc}'+body+r'\end{array}'
            self.assertEqual(display_derivation_arrays(matrix), (matrix, 0))

    def test_proportional_derivations_keep_display_style_and_math_bytes(self):
        for column, body in [
                ('rcl', r'q&=&\frac{a}{b}\\&\propto&p\\&=&\frac{c}{d}'),
                ('c', r'\frac{a}{b}\\\propto p\\=\frac{c}{d}')]:
            tex = r'\begin{array}{'+column+'}'+body+r'\end{array}'
            styled, count = display_derivation_arrays(tex)
            self.assertEqual(count, 1)
            self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
            self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for relation in (r'\proptoExtra', r'\propto+x', r'\text{proportional}'):
            tex = r'\begin{array}{rcl}q&=&\frac{a}{b}\\&'+relation+r'&p\end{array}'
            self.assertEqual(display_derivation_arrays(tex), (tex, 0))

    def test_assignment_then_equal_rhs_derivation_restores_display_style(self):
        for arrow in (r'\leftarrow', r'\gets'):
            tex = (r'\begin{array}{rcl}\boldsymbol{w}&'+arrow+
                   r'&\boldsymbol{w}+\alpha\int\frac{\partial p}{\partial w}dw'
                   r'\\&=&w+\alpha\mathbb{E}[g]\\&\approx&\frac1N\sum_i g_i\end{array}')
            styled, count = display_derivation_arrays(tex)
            self.assertEqual(count, 1)
            self.assertEqual(styled.count(r'\displaystyle '), 9)
            self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
            self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for body in (r'w&\leftarrow&\frac{a}{b}\\x&=&y',
                     r'w+x&\leftarrow&\frac{a}{b}\\&=&y',
                     r'w&\leftarrowExtra&\frac{a}{b}\\&=&y',
                     r'w&\leftarrow&\frac{a}{b}\\&\leftarrow&y',
                     r'&\leftarrow&\frac{a}{b}\\&=&y'):
            uncertain = r'\begin{array}{rcl}'+body+r'\end{array}'
            self.assertEqual(display_derivation_arrays(uncertain), (uncertain, 0))

    def test_indented_relations_keep_spacing_and_display_sized_math(self):
        for spacing in (r'\quad ', r'\qquad\, ', r'\!\;\:\ ', '  '):
            tex = (r'\begin{array}{l}\frac{a}{b}\\'+spacing+
                   r'=\frac{c}{d}\\'+spacing+r'\approx\sum_{k=1}^n x_k\end{array}')
            styled, count = display_derivation_arrays(tex)
            self.assertEqual(count, 1, tex)
            self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
            self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for prefix in (r'\quadExtra ', r'\qquadExtra ', r'\phantom{x}',
                       r'{\quad}', r'\hspace{2em}', r'\quad x', r'\displaystyle '):
            tex = r'\begin{array}{l}\frac{a}{b}\\'+prefix+r'=c\end{array}'
            self.assertEqual(display_derivation_arrays(tex), (tex, 0))

    def test_hanging_equality_keeps_entire_right_side_in_display_style(self):
        tex = r'\begin{array}{l}D[p\Vert q] = \\\quad \frac{103}{107}\|x-y\|^2+C\end{array}'
        styled, count = display_derivation_arrays(tex)
        self.assertEqual(count, 1)
        self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
        self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for body in (r'X\\\frac{1}{2}', r'=\\\frac{1}{2}',
                     r'X=\\\frac{1}{2}\\C', r'X=\\[2pt]\frac{1}{2}',
                     r'X=\\\textstyle\frac{1}{2}', r'X=\\a&\frac{1}{2}'):
            uncertain = r'\begin{array}{l}'+body+r'\end{array}'
            self.assertEqual(display_derivation_arrays(uncertain), (uncertain, 0))

    def test_additive_continuation_requires_initial_relation_and_empty_left_cells(self):
        for sign in ('+', '-', r'\pm ', r'\mp '):
            tex = (r'\begin{array}{rcl}F(x)&=&\sum_{k=1}^n a_k\\& &\quad '
                   + sign + r'\frac{17}{19}\sum_{j=1}^m b_j\end{array}')
            styled, count = display_derivation_arrays(tex)
            self.assertEqual(count, 1)
            self.assertEqual(styled.count(r'\displaystyle '), 6)
            self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
            self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for body in (r'F& &\frac{1}{2}\\& &+x',
                     r'F&=&\frac{1}{2}\\G& &+x',
                     r'F&=&\frac{1}{2}\\&+&x',
                     r'F&=&\frac{1}{2}\\& &x',
                     r'F&=&\frac{1}{2}\\& &+',
                     r'F&=&\frac{1}{2}\\& &\pmExtra x'):
            uncertain = r'\begin{array}{rcl}'+body+r'\end{array}'
            self.assertEqual(display_derivation_arrays(uncertain), (uncertain, 0))

    def test_invisible_parenthesis_continuation_keeps_sum_display_style(self):
        tex = (r'\begin{array}{rcl}F&=&\sum_{k=1}^n\left(\frac{17}{19}\right.'
               r'\\&&\left. +\sum_{j=1}^m\frac{23}{29}\right).\end{array}')
        styled, count = display_derivation_arrays(tex)
        self.assertEqual(count, 1)
        self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
        self.assertEqual(styled.count(r'\displaystyle '), 6)
        self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for value in [tex.replace(r'\right.\\', r'\right)\\'),
                      tex.replace(r'\left. +', r'\left. '),
                      tex.replace(r'\right).', r'\right].'),
                      tex.replace(r'\\&&', r'\\G&&'),
                      tex.replace(r'\left. +', r'\phantom{x}+'),
                      tex.replace(r'+\sum_{j=1}^m\frac{23}{29}', '+'),
                      tex.replace(r'+\sum_{j=1}^m\frac{23}{29}', r'+\quad\, '),
                      tex.replace(r'\left(\frac', r'\left[\frac')]:
            self.assertEqual(display_derivation_arrays(value), (value, 0))

    def test_indented_update_rows_restore_fractions_without_changing_assignments(self):
        for relation in (r'\leftarrow', r'\gets'):
            for wrap in (False, True):
                rows = [r'\boldsymbol{\phi}_1 '+relation+r' x+\frac{a}{b}',
                        r'\boldsymbol{\phi}_2 '+relation+r' y+\frac{c}{d}']
                if wrap:
                    rows = ['{'+v+'}' for v in rows]
                tex = r'\begin{array}{rl}&'+rows[0]+r'\\&'+rows[1]+r'\end{array}'
                styled, count = display_derivation_arrays(tex)
                self.assertEqual(count, 1, tex)
                self.assertEqual(styled.count(r'\displaystyle '), 4)
                self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
                self.assertEqual(display_derivation_arrays(styled), (styled, 0))
        for body in (r'x&=\frac{a}{b}\\y&=\frac{c}{d}',
                     r'&\frac{a}{b}\\&x',
                     r'&x\leftarrow\frac{a}{b}\\y&z\leftarrow q',
                     r'&{x_{a\leftarrow b}\frac{a}{b}}\\&y\leftarrow q',
                     r'&x\leftarrowExtra\frac{a}{b}\\&y\leftarrow q',
                     r'&x\leftarrow\frac{a}{b}\\&\leftarrow q',
                     r'&x\leftarrow\frac{a}{b}\\&y\leftarrow',
                     r'&x\leftarrow\frac{a}{b}\\&y\leftarrow z\leftarrow q',
                     r'&[x\leftarrow\frac{a}{b}]\\&[y\leftarrow z]',
                     r'&x+z\leftarrow\frac{a}{b}\\&y\leftarrow q',
                     r'&{x}\leftarrow{\frac{a}{b}}\\&{y}',
                     r'&x\leftarrow\frac{a}{b}\\&\textstyle y\leftarrow q'):
            tex = r'\begin{array}{rl}'+body+r'\end{array}'
            self.assertEqual(display_derivation_arrays(tex), (tex, 0))

    def test_compiled_array_fraction_matches_standalone_display_size_and_source_coverage(self):
        formulas = [r'\begin{array}{l}\frac{17}{19}\\=\frac{23}{29}\end{array}\tag{4.2}',
                    r'\frac{31}{37}', r'\begin{pmatrix}41\\43\end{pmatrix}',
                    r'\begin{array}{rcl}Q&=&\frac{47}{53}\\&=&\frac{59}{61}\end{array}',
                    r'\begin{array}{rcl}S&=&\sum_{k=1}^{7}k\\&=&\sum_{k=1}^{9}k\end{array}',
                    r'\sum_{k=1}^{11}k',
                    r'\begin{array}{rcl}T&=&\iint f(x,y)dxdy\\&=&\iint g(x,y)dxdy\end{array}',
                    r'\iint h(x,y)dxdy',
                    r'\begin{array}{rcl}U&=&\frac{67}{71}\\&\propto&\frac{73}{79}\end{array}',
                    r'\begin{array}{l}\frac{83}{89}\\\quad=\frac{97}{101}\end{array}',
                    r'\begin{array}{l}D=\\\quad\frac{103}{107}\|x-y\|^2+C\end{array}',
                    r'\begin{array}{rcl}G&=&\frac{109}{113}\\& &+\frac{127}{131}\end{array}',
                    r'\begin{array}{rcl}H&=&\sum_{k=1}^n\left(\frac{137}{139}\right.'
                    r'\\&&\left. +\sum_{j=1}^m\frac{149}{151}\right).\end{array}',
                    r'\begin{array}{rl}&{\boldsymbol{\phi}_1\leftarrow x+\frac{157}{163}}'
                    r'\\&{\boldsymbol{\phi}_2\leftarrow y+\frac{167}{173}}\end{array}']
        atoms = [dict(id=str(n), group=str(n), kind='display_math', role='equation',
                      block_type='equation', page=0, content=t, length=len(t),
                      bbox=[.1, .1+n*.15, .8, .2+n*.15]) for n, t in enumerate(formulas)]
        source = SourceIndex(dict(atoms=atoms))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            audit = write_project(source, dict(corrections=[], joins=[], exclusions=[], bold_spans=[]),
                [], [], dict(title='Derivation style', author=''), load_config(), root, sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(audit['accounted_units'], source.prefix[-1])
            result = compile_project(root, {t: executable(t) for t in ('xelatex', 'latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            with pymupdf.open(root/'main.pdf') as pdf:
                spans = [dict(s, page=n) for n,p in enumerate(pdf) for b in p.get_text('dict')['blocks']
                         for line in b.get('lines', []) for s in line['spans']]
                def size(word):
                    found = [s['size'] for s in spans if s['text'] == word]
                    self.assertEqual(len(found), 1, (word, spans))
                    return found[0]
                for number in ('17', '19', '23', '29', '47', '53', '59', '61',
                               '67', '71', '73', '79', '83', '89', '97', '101', '103', '107',
                               '109', '113', '127', '131', '137', '139', '149', '151',
                               '157', '163', '167', '173'):
                    self.assertAlmostEqual(size(number), size('31'), delta=.02)
                self.assertAlmostEqual(size('41'), size('43'), delta=.02)
                operators = [s for s in spans if '∑' in s['text']]
                self.assertEqual(sum(s['text'].count('∑') for s in operators), 5)
                self.assertLess(max(s['size'] for s in operators)-min(s['size'] for s in operators), .02)
                # Type3 ligatures share the font's global box even when
                # their ink sizes differ. Measure rendered ink within each
                # array row, excluding the following row's glyph.
                integrals = [s for s in spans if s['font'].startswith('Type3')]
                self.assertEqual(len(integrals), 3)
                heights=[]
                for s in integrals:
                    box=pymupdf.Rect(s['bbox'])
                    peers=[abs(z['origin'][1]-s['origin'][1]) for z in integrals
                           if z is not s and z['page']==s['page']
                           and abs(z['origin'][0]-s['origin'][0])<.1]
                    if peers:box.y1=min(box.y1,box.y0+min(peers))
                    pix=pdf[s['page']].get_pixmap(dpi=720,colorspace=pymupdf.csGRAY,clip=box)
                    ink=[n//pix.stride for n,value in enumerate(pix.samples) if value<128]
                    self.assertTrue(ink)
                    heights.append((max(ink)-min(ink)+1)/10)
                self.assertLess(max(heights)-min(heights), .21)
                names = pdf.resolve_names()
                self.assertTrue(all('source-'+a['id'] in names for a in atoms))
                self.assertEqual(sum(len(p.search_for('(4.2)')) for p in pdf), 1)
            self.assertEqual([a['content'] for a in source.atoms], formulas)

    def test_scripted_operators_are_commands_and_longer_names_abstain(self):
        for operator in ('sum', 'prod', 'int', 'iint', 'iiint', 'iiiint', 'idotsint', 'oint'):
            for script in ('_{j=1}^M', '_ {j=1} ^ {M}', '^{M}_{j=1}'):
                tex = (r'\begin{array}{rcl}S&=&'+'\\'+operator+script+
                       r'a_j\\&=&b\end{array}')
                styled, count = display_derivation_arrays(tex)
                self.assertEqual(count, 1, tex)
                self.assertEqual(styled.replace(r'\displaystyle ', ''), tex)
                self.assertEqual(display_derivation_arrays(styled), (styled, 0))
            tex = r'\begin{array}{rcl}S&=&'+'\\'+operator+r'Extra_j\\&=&b\end{array}'
            self.assertEqual(display_derivation_arrays(tex), (tex, 0))


if __name__ == '__main__':
    unittest.main()
