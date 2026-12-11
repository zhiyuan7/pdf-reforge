from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.native_math_rows import native_math_rows


class NativeMathRowTests(unittest.TestCase):
    def source(self, root, single_line=False, count=3):
        path = root/'source.pdf'
        with pymupdf.open() as pdf:
            p = pdf.new_page(width=500, height=700)
            for i in range(count):
                p.insert_text((80+i*80 if single_line else 80, 100 if single_line else 100+i*20),
                              f'{chr(120+i)} = {i+1}', fontsize=11)
            pdf.save(path)
        text = 'x = 1\ny = 2\nz = 3, \\tag{7.2}'
        atom = dict(id='eq', group='eq', page=0, kind='display_math', role='equation',
                    block_type='equation', content=text, length=len(text),
                    extraction_method='native', bbox=[.1,.1,.8,.3])
        return path, atom

    def test_explicit_rows_and_tag_keep_tokens_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as name:
            path, atom = self.source(Path(name)); before = deepcopy(atom)
            rendered = native_math_rows(atom, atom['content'], path)
            self.assertEqual(rendered, r'\begin{aligned}x &= 1\\y &= 2\\z &= 3,\end{aligned}\tag{7.2}')
            self.assertEqual(atom, before)

    def test_source_baselines_and_equal_sign_count_are_required(self):
        for options in (dict(single_line=True), dict(count=2), dict(count=4)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name), **options)
                self.assertIsNone(native_math_rows(atom, atom['content'], path))

    def test_spacing_becomes_rows_only_with_independent_aligned_native_relations(self):
        for single_line in (False, True):
            with self.subTest(single_line=single_line), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name), single_line=single_line)
                atom['content'] = r'x=1\qquad y=2\qquad z=3, \tag{7.2}'
                before = deepcopy(atom)
                result = native_math_rows(atom, atom['content'], path)
                if single_line:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result, r'\begin{aligned}x&=1\\ y&=2\\ z&=3,\end{aligned}\tag{7.2}')
                self.assertEqual(atom, before)

    def test_nested_spacing_missing_relation_and_staggered_rows_abstain(self):
        for content in (r'x={1\qquad y=2}\qquad z=3',
                        r'x=1\qquad y\qquad z=3'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name))
                atom['content'] = content
                self.assertIsNone(native_math_rows(atom, content, path))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'source.pdf'
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=500,height=700)
                for i in range(3):
                    page.insert_text((80+i*40,100+i*20),f'{chr(120+i)}={i+1}',fontsize=11)
                pdf.save(path)
            content = r'x=1\qquad y=2\qquad z=3'
            atom = dict(kind='display_math',extraction_method='native',page=0,
                        bbox=[.1,.1,.8,.3],content=content)
            self.assertIsNone(native_math_rows(atom,content,path))

    def test_quad_separated_definitions_keep_each_original_left_hand_side(self):
        for single_line in (False,True):
            with self.subTest(single_line=single_line), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name),single_line=single_line)
                atom['content'] = r'x=1,\quad y=2,\quad z=3\tag{7.2}'
                result = native_math_rows(atom,atom['content'],path)
                if single_line: self.assertIsNone(result)
                else: self.assertEqual(result,r'\begin{aligned}x&=1,\\ y&=2,\\ z&=3\end{aligned}\tag{7.2}')

    def test_small_equals_in_summation_limits_do_not_count_as_equation_rows(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path, atom = self.source(root)
            extra = root/'with-limits.pdf'
            with pymupdf.open(path) as pdf:
                for i in range(3):
                    pdf[0].insert_text((125, 107+i*20), 'i=1', fontsize=7)
                pdf.save(extra)
            atom['content'] = 'x=\\sum_{i=1}^n i\ny=2\nz=3'
            self.assertEqual(native_math_rows(atom, atom['content'], extra),
                r'\begin{aligned}x&=\sum_{i=1}^n i\\y&=2\\z&=3\end{aligned}')

    def test_edited_scan_nested_and_ambiguous_inputs_abstain(self):
        for defect in ('edited', 'scan', 'missing', 'recovery', 'unbalanced', 'prose',
                       'environment', 'rowbreak', 'comment', 'ampersand', 'multiple_tags',
                       'tag_in_middle', 'relation', 'empty_rhs'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name)); content = atom['content']
                if defect == 'edited': content += ' '
                if defect == 'scan': atom['extraction_method'] = 'ocr'
                if defect == 'missing': path.unlink()
                if defect == 'recovery': atom['recovery_issue'] = 'unreviewed'
                changes = dict(unbalanced='x = {1\ny = 2\nz = 3', prose='x = 1\nordinary prose\nz = 3',
                    environment=r'\begin{aligned}x &=1\\y &=2\end{aligned}', rowbreak='x=1\\\\\ny=2\nz=3',
                    comment='x=1%\ny=2\nz=3', ampersand='x&=1\ny=2\nz=3',
                    multiple_tags='x=1\\tag{a}\ny=2\nz=3\\tag{b}',
                    tag_in_middle='x=1\\tag{a}\ny=2\nz=3', relation='x<=1\ny=2\nz=3',
                    empty_rhs='x=\ny=2\nz=3')
                if defect in changes: atom['content'] = content = changes[defect]
                self.assertIsNone(native_math_rows(atom, content, path))

    def test_operator_led_continuations_keep_every_relation(self):
        with tempfile.TemporaryDirectory() as name:
            path, atom = self.source(Path(name))
            atom['content'] = 'x=1\n=2\ny=3'
            self.assertEqual(native_math_rows(atom, atom['content'], path),
                             r'\begin{aligned}x&=1\\&=2\\y&=3\end{aligned}')

    def test_flattened_chain_requires_aligned_full_size_native_relations(self):
        for defect in (None, 'horizontal', 'staggered', 'distant', 'missing', 'extra', 'independent_lhs'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                path = Path(name)/'chain.pdf'
                with pymupdf.open() as pdf:
                    page = pdf.new_page(width=500, height=700)
                    page.insert_text((110, 100), '=', fontsize=11)
                    if defect != 'missing':
                        page.insert_text((180 if defect in {'horizontal','staggered'} else 110,
                                          100 if defect=='horizontal' else 165 if defect=='distant' else 130),
                                         '=', fontsize=11)
                    # These equal signs belong to summation limits, not rows.
                    for y in (107,137): page.insert_text((145,y), 'i=1', fontsize=7)
                    if defect=='extra': page.insert_text((210,130), '=', fontsize=11)
                    if defect=='independent_lhs': page.insert_text((80,130), "g'",fontsize=11)
                    pdf.save(path)
                text = r'L[\boldsymbol{\phi}]=-\sum_{i=1}^I\log[p_i]=-\sum_{i=1}^I(f_i-\log[z_i]),\tag{2.3}'
                atom = dict(kind='display_math',extraction_method='native',page=0,
                            bbox=[.1,.1,.8,.3],content=text)
                before = deepcopy(atom)
                result = native_math_rows(atom,text,path)
                if defect is None:
                    self.assertEqual(result, r'\begin{aligned}L[\boldsymbol{\phi}]&=-\sum_{i=1}^I\log[p_i]\\&=-\sum_{i=1}^I(f_i-\log[z_i]),\end{aligned}\tag{2.3}')
                else: self.assertIsNone(result)
                self.assertEqual(atom,before)

    def test_flattened_chain_does_not_split_nested_or_incomplete_relations(self):
        for text in (r'x={a=b}=c', r'x=\text{a=b}=c', r'x=[a=b]=c',
                     r'x=1=', r'=1=2', r'x<=1=2', r'x=1<=2', r'x=1={2'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name), count=2)
                atom['content'] = text
                # A nested full-size native relation is ambiguous; these
                # fixtures intentionally have three equals in the same box.
                if text in (r'x={a=b}=c',r'x=\text{a=b}=c',r'x=[a=b]=c'):
                    extra = Path(name)/'extra.pdf'
                    with pymupdf.open(path) as pdf:
                        pdf[0].insert_text((150,100),'=',fontsize=11);pdf.save(extra)
                    path = extra
                self.assertIsNone(native_math_rows(atom,text,path))

    def test_compiled_flattened_chain_retains_readable_alignment_and_anchor(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path, atom = self.source(root,count=2)
            path = root/'continuation.pdf'
            with pymupdf.open() as original:
                page = original.new_page(width=500,height=700)
                page.insert_text((80,100),'L',fontsize=11)
                for y in (100,125): page.insert_text((100,y),'= 1',fontsize=11)
                original.save(path)
            atom['content'] = r'L[\boldsymbol{\phi}]=-\sum_{i=1}^{I}\log\left[p_i\right]=-\sum_{i=1}^{I}\left(f_i-\log\left[\sum_{k=1}^{K}\exp[f_k]\right]\right),\tag{2.3}'
            atom['length'] = len(atom['content'])
            index = SourceIndex(dict(source_pdf=str(path),atoms=[atom],source_page_count=1))
            audit = write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Chain',author=''),load_config(),root/'latex',sample_mode=True)
            result = compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                equals = [(c['origin'],s['size']) for b in pdf[0].get_text('rawdict')['blocks']
                          for l in b.get('lines',[]) for s in l['spans'] for c in s['chars']
                          if c['c']=='=' and s['size']>9]
                self.assertEqual(len(equals),2)
                self.assertLess(abs(equals[0][0][0]-equals[1][0][0]),.2)
                self.assertGreater(equals[1][0][1]-equals[0][0][1],15)
                self.assertEqual(pdf[0].get_text().count('(2.3)'),1)
                self.assertIn('source-eq',pdf.resolve_names())

    def domain_source(self, root, defect=None):
        path = root/'domains.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=700)
            for i in range(3):
                page.insert_text((80, 100+i*25), f'{chr(120+i)} = {i+1}', fontsize=11)
                if i:
                    page.insert_text((240 if defect != 'left' else 40,
                                      100+i*25+(9 if defect == 'baseline' else 0)),
                        ('j' if defect == 'variable' else 'k')+' ∈ {1, 2}', fontsize=11,
                        fontname='domain', fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
            pdf.save(path)
        content = 'x=1\ny=2\nk \\in \\{1,2\\}\nz=3\nk \\in \\{1,2\\}\\tag{2}'
        atom = dict(id='eq',group='eq',page=0,kind='display_math',role='equation',
                    block_type='equation',extraction_method='native',bbox=[.05,.1,.9,.3],
                    content=content,length=len(content))
        return path, atom

    def test_domain_columns_require_matching_native_row_and_variable(self):
        for defect in (None, 'baseline', 'left', 'variable'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                path, atom = self.domain_source(Path(name), defect)
                before = deepcopy(atom)
                result = native_math_rows(atom, atom['content'], path)
                if defect:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result,
                        r'\begin{aligned}x&=1\\y&=2 &&k \in \{1,2\}\\z&=3 &&k \in \{1,2\}\end{aligned}\tag{2}')
                self.assertEqual(atom,before)

    def test_missing_duplicate_and_unsupported_domains_abstain(self):
        with tempfile.TemporaryDirectory() as name:
            path, atom = self.domain_source(Path(name))
            for content in ('x=1\ny=2\nz=3\nk \\in \\{1,2\\}',
                            'k \\in \\{1,2\\}\nx=1\ny=2\nz=3',
                            'x=1\nk \\in \\{1,2\\}\nk \\in \\{1,2\\}\ny=2\nz=3',
                            'x=1\ny=2\nk \\in \\{\\mathrm{words}\\}\nz=3'):
                atom['content'] = content
                self.assertIsNone(native_math_rows(atom, content, path))

    def test_compiled_domain_rows_keep_domains_beside_their_equations(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);path,atom=self.domain_source(root)
            index=SourceIndex(dict(source_pdf=str(path),atoms=[atom],source_page_count=1))
            write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                          [],[],dict(title='Domains',author=''),load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                page=pdf[0]
                members=page.search_for('∈')
                self.assertEqual(len(members),2)
                equals=page.search_for('=')
                self.assertEqual(len(equals),3)
                self.assertTrue(equals[0].y0 < equals[1].y0 < equals[2].y0)
                for domain,equation in zip(members,equals[1:]):
                    self.assertLess(abs(domain.y0-equation.y0),3)
                    self.assertGreater(domain.x0,equation.x1)
                self.assertEqual(page.get_text().count('(2)'),1)

    def test_explicit_tex_row_breaks_need_the_same_native_baseline_witness(self):
        for single_line in (False, True):
            with self.subTest(single_line=single_line), tempfile.TemporaryDirectory() as name:
                path, atom = self.source(Path(name), single_line=single_line)
                atom['content'] = r'x=1 \\ y=2 \\ z=3\tag{7.2}'
                rendered = native_math_rows(atom, atom['content'], path)
                if single_line:
                    self.assertIsNone(rendered)
                else:
                    self.assertEqual(rendered, r'\begin{aligned}x&=1 \\ y&=2 \\ z&=3\end{aligned}\tag{7.2}')

    def test_compiled_formula_has_separate_readable_rows_and_one_number(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path, atom = self.source(root)
            index = SourceIndex(dict(source_pdf=str(path), atoms=[atom], source_page_count=1))
            audit = write_project(index, dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [], [], dict(title='Equations',author=''), load_config(), root/'latex', sample_mode=True)
            result = compile_project(root/'latex', {t: executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'], result['log_tail'])
            self.assertEqual(result['warnings'], [])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                self.assertEqual(len(pdf), 1)
                p = pdf[0]
                # Math variables may use Unicode mathematical italic glyphs.
                bounds = [p.search_for(v)[0] for v in ('1', '2', '3')]
                self.assertTrue(bounds[0].y0 < bounds[1].y0 < bounds[2].y0)
                self.assertTrue(all(b.height >= 8 for b in bounds))
                self.assertEqual(p.get_text().count('(7.2)'), 1)
                self.assertIn('source-eq', pdf.resolve_names())
