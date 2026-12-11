"""Native delimiter encodings must not masquerade as mathematical subscripts."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_formula_review import native_formula_issues


class DelimiterEncodingScriptTests(unittest.TestCase):
    def test_real_pdf_closers_report_only_unobserved_display_scripts(self):
        tex = executable('xelatex')
        if not tex:
            self.skipTest('XeTeX unavailable')
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
\[\begin{aligned}y&=\mathrm{g}\Big[h,\phi\Big]\\
z&=\mathrm{g}\Big[x,\phi\Big]\end{aligned}\]
\newpage
\[\mathrm{g}\Big[h,\phi\Big]_i\]
\end{document}''')
            subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                           cwd=root, check=True, capture_output=True, timeout=90)
            # Old Type1 PDFs can omit the Unicode map: CMEX code 0x69 then
            # extracts as i although the printed glyph remains a bracket.
            with pymupdf.open(root/'source.pdf') as pdf:
                for font in pdf[0].get_fonts():
                    if 'CMEX10' in font[3]:
                        pdf.xref_set_key(font[0], 'ToUnicode', 'null')
                pdf.save(root/'legacy.pdf')
            def index(formula, page=0, kind='display_math', bbox=None, pdf='legacy.pdf'):
                return SourceIndex(dict(source_pdf=str(root/pdf), atoms=[dict(
                    id='a', group='g', page=page, kind=kind, role='equation',
                    content=formula, length=len(formula), bbox=bbox or [.05,.05,.95,.95])]))
            formula = (r'\begin{aligned}y&=\mathrm{g}\Big[h,\phi\Big]_{i}\\'
                       r'z&=\mathrm{g}\Big[x,\phi\Big]_i\end{aligned}')
            source = index(formula); before = deepcopy(source.source)
            rows = [r for r in native_formula_issues(source)
                    if r['reason'] == 'possible_delimiter_encoding_as_letter_subscript']
            row, = rows
            self.assertEqual((row['tex_count'], row['native_letter_count'],
                              row['encoded_closer_count']), (2,0,2))
            self.assertNotIn('replacement', row)
            self.assertEqual(source.source, before)
            for candidate in [index(formula.replace('_{i}', '').replace('_i', '')),
                              index(formula, kind='math'),
                              index(formula, pdf='source.pdf'),
                              index(formula+'+i'),
                              index(r'\mathrm{g}\Big[h,\phi\Big]_i', page=1),
                              index(formula, bbox=[.8,.8,.95,.95])]:
                self.assertFalse(any(r['reason'] == row['reason']
                                     for r in native_formula_issues(candidate)))


if __name__ == '__main__':
    unittest.main()
