"""Native evidence can expose plausible-looking invented formula terms."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from collections import Counter
import subprocess

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.config import executable
from book_pipeline.publishing.native_formula_review import (
    native_formula_issues, _letter_subscripts, _tex_letter_subscripts, _tex_greek_weight,
    _missing_greek_weight, _greek_weight_mismatches, _greek_glyph_evidence)


class NativeFormulaReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pdf = Path(self.temp.name)/'source.pdf'
        with pymupdf.open() as pdf:
            p = pdf.new_page(width=300, height=300)
            p.insert_text((40, 90), 'a = exp[kq] / sum exp[kq]')
            # This unrelated D cannot support a radical in the first formula.
            p.insert_text((40, 180), 'D = 4')
            pdf.save(self.pdf)

    def index(self, formula=r'\frac{kq}{\sqrt{D}}', **changes):
        atom = dict(id='a', group='g', page=0, kind='display_math', role='equation',
                    content=formula, length=len(formula), bbox=[.1,.2,.8,.35])
        atom.update(changes)
        return SourceIndex(dict(source_pdf=str(self.pdf), atoms=[atom]))

    def test_absent_radicand_reported_without_rewriting_source(self):
        index = self.index(); before = deepcopy(index.source)
        row, = native_formula_issues(index)
        self.assertEqual(row['missing_variables'], ['D'])
        self.assertEqual(row['atom'], 'a')
        self.assertIn('exp[kq]', row['observed_text'])
        self.assertEqual(index.source, before)

    def test_repeated_radicands_and_distinct_case_keep_one_candidate(self):
        row, = native_formula_issues(self.index(r'\sqrt{D}+\sqrt{D}+\sqrt{Q}+\sqrt{q}'))
        self.assertEqual(row['missing_variables'], ['D', 'Q'])

    def test_matching_variables_complex_roots_and_other_commands_abstain(self):
        for formula in [r'\sqrt{k}', r'\sqrt{q}', r'\sqrt{D_q}', r'\sqrt{\mathbf{D}}',
                        r'\sqrt[3]{D}', r'\sqrt{12}', r'\text{sqrt D}', r'\\sqrt{D}']:
            with self.subTest(formula=formula):
                self.assertEqual(native_formula_issues(self.index(formula)), [])
        self.assertEqual(native_formula_issues(self.index(bbox=[.1,.5,.8,.65])), [])

    def test_no_native_evidence_or_nonmath_content_cannot_supply_candidate(self):
        for change in [dict(kind='text'), dict(role='code'), dict(role='image_body'),
                       dict(role='footer'), dict(bbox=None), dict(bbox=[.8,.8,.9,.9])]:
            with self.subTest(change=change):
                self.assertEqual(native_formula_issues(self.index(**change)), [])
        index = self.index(); index.source['source_pdf'] = str(self.pdf.parent/'missing.pdf')
        self.assertEqual(native_formula_issues(index), [])

    def test_simple_tex_scripts_keep_styles_order_and_repeated_occurrences(self):
        self.assertEqual(_tex_letter_subscripts(
            r'\mathbf{H}_K+\mathbf{H}_{ K }+\boldsymbol{h}^{(n)}_K'),
            Counter({('H', 'K'): 2, ('h', 'K'): 1}))
        self.assertEqual(_tex_letter_subscripts(
            r'\omega_K+\operatorname{HK}+\text{H_K}+\tag{H_K}+H_{K-1}+H_1'), {})
        self.assertEqual(_tex_letter_subscripts(
            r'\partial\mathbf{f}_K\\\mathbf{h}_K=\mathbf{h}_K'),
            Counter({('f','K'):1,('h','K'):2}))

    def test_greek_weight_counts_nested_styles_and_excludes_literal_text(self):
        self.assertEqual(_tex_greek_weight(
            r'\boldsymbol{\beta+{\Omega}}+\beta+\mathbf{\Psi}+\mathbf{\beta}'
            r'+\text{\beta}+\operatorname{\Omega}+\tag{\Psi}'+'% \\beta\n'),
            (Counter({'β':3,'Ω':1,'Ψ':1}), Counter({'β':1,'Ω':1,'Ψ':1})))
        for formula in [r'\bm\beta',r'\symbf{\beta}',r'\boldsymbol{\beta',r'\beta}']:
            self.assertIsNone(_tex_greek_weight(formula))
        self.assertEqual(_tex_greek_weight(r'\boldsymbol{\mathrm{\Omega}+\mathbf{\beta}}'),
                         (Counter({'Ω':1,'β':1}), Counter({'Ω':1,'β':1})))
        self.assertIsNone(_tex_greek_weight(r'\pmb{\beta}'))

    def test_weight_candidate_needs_matching_count_known_font_and_complete_box(self):
        span=dict(font='ABCDEF+CMMIB10', chars=[dict(c='β',bbox=(40,80,47,90))])
        clip=pymupdf.Rect(30,70,60,100)
        row,=_missing_greek_weight(r'\beta', [span], clip)
        self.assertEqual(row,dict(symbol='β',native_count=1,tex_count=1,
                                  native_bold_count=1,tex_bold_count=0))
        for formula in [r'\boldsymbol{\beta}', r'\beta+\beta', r'\text{\beta}',r'\symbf{\beta}']:
            self.assertEqual(_missing_greek_weight(formula,[span],clip),[])
        self.assertEqual(_missing_greek_weight(r'\beta',[{**span,'font':'Times-Bold'}],clip),[])
        self.assertEqual(_missing_greek_weight(r'\beta',[span],pymupdf.Rect(42,70,60,100)),[])

    def test_native_bold_greek_formula_reports_review_candidate_without_mutation(self):
        tex=executable('xelatex')
        if not tex:self.skipTest('XeTeX unavailable')
        root=Path(self.temp.name)
        (root/'greek.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath,bm}
\begin{document}
\[\boldsymbol{\beta}_k+\boldsymbol{\Omega}_k+\beta_i\]
\end{document}''')
        subprocess.run([tex,'-interaction=batchmode','-halt-on-error','greek.tex'],
                       cwd=root,check=True,capture_output=True,timeout=90)
        index=self.index(r'\beta_k+\Omega_k+\beta_i',bbox=[.05,.05,.95,.95])
        index.source['source_pdf']=str(root/'greek.pdf');before=deepcopy(index.source)
        row,=native_formula_issues(index)
        self.assertEqual(row['reason'],'possible_missing_bold_greek_symbol')
        self.assertEqual({r['symbol'] for r in row['missing_bold_symbols']},{'β','Ω'})
        self.assertEqual([g['symbol'] for g in row['native_glyphs']], ['β','Ω','β'])
        self.assertEqual([g['font'] for g in row['native_glyphs']],
                         ['CMMIB10','CMBX10','CMMI10'])
        self.assertEqual(index.source,before)
        fixed=r'\boldsymbol{\beta}_k+\boldsymbol{\Omega}_k+\beta_i'
        edits=[dict(atom='a',start_offset=0,end_offset=len(index.atoms[0]['content']),replacement=fixed)]
        self.assertEqual(native_formula_issues(index,edits),[])
        # A blanket weight repair would corrupt the scalar beta_i even though
        # it also fixes the two originally bold parameters.
        overbold=r'\boldsymbol{\beta}_k+\boldsymbol{\Omega}_k+\boldsymbol{\beta}_i'
        edits[0]['replacement']=overbold
        row,=native_formula_issues(index,edits)
        self.assertEqual(row['reason'],'possible_excess_bold_greek_symbol')
        self.assertEqual(row['excess_bold_symbols'],[dict(symbol='β',
            native_count=2,tex_count=2,native_bold_count=1,tex_bold_count=2)])
        self.assertEqual([g['font'] for g in row['native_glyphs']],['CMMIB10','CMMI10'])
        self.assertEqual(index.source,before)
        index.atoms[0]['kind']='math'
        self.assertEqual(native_formula_issues(index),[])

    def test_unknown_glyph_inside_formula_prevents_partial_weight_evidence(self):
        clip=pymupdf.Rect(30,70,90,100)
        known=dict(font='CMMIB10',chars=[dict(c='β',bbox=(40,80,47,90))])
        unknown=dict(font='OtherMath',chars=[dict(c='β',bbox=(60,80,67,90))])
        self.assertEqual(_greek_weight_mismatches(r'\beta',[known,unknown],clip),[])
        unknown['chars'][0]['bbox']=(160,80,167,90)
        self.assertEqual(len(_missing_greek_weight(r'\beta',[known,unknown],clip)),1)

    def test_starred_operator_formula_reports_weight_from_actual_pdf(self):
        tex = executable('xelatex')
        if not tex:self.skipTest('XeTeX unavailable')
        root = Path(self.temp.name)
        (root/'operator.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
\[\operatorname*{Pr}(x|\boldsymbol{\phi})+\phi\]
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'operator.tex'],
                       cwd=root, check=True, capture_output=True, timeout=90)
        index = self.index(r'\operatorname*{Pr}(x|\phi)+\phi', bbox=[.05,.05,.95,.95])
        index.source['source_pdf'] = str(root/'operator.pdf')
        before = deepcopy(index.source)
        row, = native_formula_issues(index)
        self.assertEqual(row['reason'], 'possible_missing_bold_greek_symbol')
        self.assertEqual(row['missing_bold_symbols'], [dict(symbol='ϕ',
            native_count=2, tex_count=2, native_bold_count=1, tex_bold_count=0)])
        self.assertEqual(index.source, before)
        index.atoms[0]['content'] = r'\operatorname*{Pr}(x|\boldsymbol{\phi})+\phi'
        self.assertEqual(native_formula_issues(index), [])
        index.atoms[0]['content'] = r'\operatorname*{Pr}(x|\boldsymbol{\phi})+\boldsymbol{\phi}'
        row, = native_formula_issues(index)
        self.assertEqual(row['reason'], 'possible_excess_bold_greek_symbol')

    def test_weight_evidence_keeps_mixed_occurrences_and_excludes_other_regions(self):
        spans=[dict(font=font,chars=[dict(c=char,bbox=box)])
               for char,font,box in [
                   ('Σ','CMBX10',(10,20,20,30)),
                   ('Σ','CMR10',(30,40,40,50)),
                   ('Σ','CMBX10',(50,20,60,30)),
                   ('Ω','CMR7',(70,20,78,28)),
                   ('Σ','CMMIB10',(120,20,130,30)),
                   ('β','CMMIB10',(80,20,90,30))]]
        before=deepcopy(spans)
        rows=_greek_glyph_evidence(spans,pymupdf.Rect(0,0,100,100),{'Σ','Ω'})
        self.assertEqual([(r['symbol'],r['font']) for r in rows],
                         [('Σ','CMBX10'),('Σ','CMR10'),('Σ','CMBX10'),('Ω','CMR7')])
        self.assertEqual(rows[1]['bbox'],[30,40,40,50])
        rows[1]['bbox'][0]=999
        self.assertEqual(spans,before)

    def test_micro_sign_evidence_preserves_raw_encoding_and_complete_box_guard(self):
        spans=[dict(font='CMMIB10',chars=[dict(c='µ',bbox=(10,20,20,30))]),
               dict(font='CMMI10',chars=[dict(c='μ',bbox=(30,20,40,30))])]
        clip=pymupdf.Rect(0,0,50,50)
        row,=_missing_greek_weight(r'\mu+\mu',spans,clip)
        self.assertEqual(row['symbol'],'μ')
        self.assertEqual(row['native_bold_count'],1)
        evidence=_greek_glyph_evidence(spans,clip,{'μ'})
        self.assertEqual([v['symbol'] for v in evidence],['μ','μ'])
        self.assertEqual([v['native_symbol'] for v in evidence],['µ','μ'])
        self.assertEqual(_missing_greek_weight(r'\mu+\mu',spans,
            pymupdf.Rect(0,0,25,50)),[])

    def test_native_letter_subscript_requires_font_baseline_and_gap(self):
        a = dict(text=' H', font='CMBX10', size=10, color=0,
                 origin=(40,90), bbox=(40,82,48,92))
        b = dict(text='K', font='CMMI7', size=7, color=0,
                 origin=(48,92), bbox=(48,86,53,94))
        self.assertEqual(list(_letter_subscripts([a,b])), [('H','K')])
        for patch in [dict(size=9), dict(origin=(48,90)), dict(origin=(48,86)),
                      dict(bbox=(60,86,65,94)), dict(color=1), dict(text='K1'),
                      dict(font='Times-Italic')]:
            self.assertEqual(list(_letter_subscripts([a,{**b,**patch}])), [])
        self.assertEqual(list(_letter_subscripts([{**a,'font':'Times-Bold'},b])), [])
        more=dict(text='+1',font='CMR7',size=7,color=0,
                  origin=(53,92),bbox=(53,86,60,94))
        self.assertEqual(list(_letter_subscripts([a,b,more])), [])

    def test_actual_native_formula_exposes_detached_script_without_rewriting(self):
        tex=executable('xelatex')
        kpsewhich=Path(tex).with_name('kpsewhich') if tex else None
        if not kpsewhich or not kpsewhich.is_file(): self.skipTest('TeX font lookup unavailable')
        fonts = {name:subprocess.check_output([str(kpsewhich), name+'.pfb'],text=True).strip()
                 for name in ['cmbx10','cmmi7']}
        if not all(fonts.values()): self.skipTest('Computer Modern fonts unavailable')
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=300,height=300)
            page.insert_font(fontname='Base',fontfile=fonts['cmbx10'])
            page.insert_font(fontname='Script',fontfile=fonts['cmmi7'])
            # Two H_K terms, a full-size K and an unrelated out-of-box term.
            for x,y in [(40,90),(90,90),(40,180)]:
                page.insert_text((x,y),'H',fontname='Base',fontsize=10)
                page.insert_text((x+9,y+1.5),'K',fontname='Script',fontsize=7)
            page.insert_text((140,90),'K',fontname='Base',fontsize=10)
            pdf.save(self.pdf)
        index=self.index(r'\mathbf{H}\mathbf{K}+\mathbf{H}_K+K')
        before=deepcopy(index.source)
        row,=native_formula_issues(index)
        self.assertEqual(row['reason'],'possible_missing_letter_subscript')
        self.assertEqual(row['missing_subscripts'],[
            dict(base='H',subscript='K',native_count=2,tex_count=1)])
        self.assertEqual(index.source,before)
        fixed=r'\mathbf{H}_K+\mathbf{H}_{K}+K'
        edits=[dict(atom='a',start_offset=0,end_offset=len(index.atoms[0]['content']),replacement=fixed)]
        row,=native_formula_issues(index,edits)
        self.assertEqual(row['reason'],'possible_latin_math_style_mismatch')
        self.assertEqual(row['style_mismatches'][0]['symbol'],'K')
        # Script recovery does not validate the unrelated full-size K's font.
        fixed=r'\mathbf{H}_K+\mathbf{H}_{K}+\mathbf{K}'
        edits[0]['replacement']=fixed
        self.assertEqual(native_formula_issues(index,edits),[])
        self.assertEqual(native_formula_issues(self.index(fixed)),[])
        self.assertEqual(native_formula_issues(self.index(bbox=[.7,.7,.9,.9])),[])
        # Inline math often shares a paragraph-wide box with other formulas.
        self.assertEqual(native_formula_issues(self.index('H',kind='math')),[])
        self.assertEqual(native_formula_issues(self.index(r'H_{K-1}')),[])


if __name__ == '__main__':
    unittest.main()
