"""Deterministic rendering, original-number anchors and exact source accounting."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import unicodedata

from book_pipeline.config import ROOT, digest, save
from book_pipeline.structure.semantics import HEADINGS, LABELS
from book_pipeline.structure.numbered import CAPTION_ROLES
from book_pipeline.ingestion.source import corrected_content
from book_pipeline.ingestion.math_syntax import math_compatibility, formula_tags, compatible_equation_tag
from book_pipeline.structure.paragraphs import supported_joins
from book_pipeline.structure.heading_layout import HeadingLayout
from book_pipeline.publishing.colors import COLOR_KINDS, color_definitions, selected_color, validate_colors
from book_pipeline.publishing.figure_recovery import recover_fragmented_figures
from book_pipeline.publishing.image_rows import recover_horizontal_images
from book_pipeline.publishing.typography import validate_typography, subheading_size, trim_title_punctuation

ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def font_group(font, value):
    """Keep a trailing source comment from consuming the closing TeX brace."""
    last_line = re.sub(r'\\.', '', value.rsplit('\n', 1)[-1])
    return '{' + font + ' ' + value + ('\n' if '%' in last_line else '') + '}'


GREEK_MATH = {'α':r'\alpha','β':r'\beta','γ':r'\gamma','δ':r'\delta',
              'ε':r'\varepsilon','ζ':r'\zeta','η':r'\eta','θ':r'\theta',
              'ι':r'\iota','κ':r'\kappa','λ':r'\lambda','μ':r'\mu',
              'ν':r'\nu','ξ':r'\xi','π':r'\pi','ρ':r'\rho',
              'σ':r'\sigma','τ':r'\tau','υ':r'\upsilon','φ':r'\varphi',
              'χ':r'\chi','ψ':r'\psi','ω':r'\omega','Γ':r'\Gamma',
              'Δ':r'\Delta','Θ':r'\Theta','Λ':r'\Lambda','Ξ':r'\Xi',
              'Π':r'\Pi','Σ':r'\Sigma','Υ':r'\Upsilon','Φ':r'\Phi',
              'Ψ':r'\Psi','Ω':r'\Omega','∂':r'\partial','∇':r'\nabla',
              'Α':'A','Β':'B','Ε':'E','Ζ':'Z','Η':'H','Ι':'I','Κ':'K',
              'Μ':'M','Ν':'N','Ο':'O','Ρ':'P','Τ':'T','Χ':'X','ο':'o',
              'ς':r'\varsigma','ϵ':r'\epsilon','ϑ':r'\vartheta',
              'ϰ':r'\varkappa','ϕ':r'\phi','ϱ':r'\varrho','ϖ':r'\varpi',
              'ϴ':r'\Theta','ı':r'\imath','ȷ':r'\jmath'}


def latin_quote_context(text):
    """Require Latin prose without CJK before changing ambiguous quote widths."""
    return bool(re.search(r'[A-Za-z]', text) and not re.search(
        r'[\u2e80-\u9fff\uf900-\ufaff\U00020000-\U0003134f]', text))


def literal_text(text, latin_quotes=None):
    # PDF extraction may detach the combining negation slash from its equals.
    text = re.sub('\u0338'+r'\s*=', '≠', text)
    if latin_quotes is None:
        latin_quotes = latin_quote_context(text)
    result = []
    for n, char in enumerate(text):
        # A word-internal apostrophe is unambiguous even in Chinese prose.
        apostrophe = (char == '’' and 0 < n < len(text)-1
                      and text[n-1].isascii() and text[n-1].isalpha()
                      and text[n+1].isascii() and text[n+1].isalpha())
        if char in '‘’“”' and (latin_quotes or apostrophe):
            result.append(r'\BookLatinQuote{' + char + '}')
        elif ord(char) >= 32 or char == '\n':
            result.append(unicode_symbol(char) or ESCAPES.get(char, char))
    return ''.join(result)


URL_TEXT = re.compile(r"(?:https?://|www\.)[^\s<>(){}，。；：、]+")


def escape(text, latin_quotes=None):
    # URLs remain literal source text, with invisible break opportunities so a
    # bibliography address cannot extend beyond the physical page.
    if latin_quotes is None:
        latin_quotes = latin_quote_context(text)
    chunks, cursor = [], 0
    for match in URL_TEXT.finditer(text):
        chunks.append(literal_text(text[cursor:match.start()], latin_quotes))
        chunks.append(r"\allowbreak{}".join(literal_text(c, latin_quotes) for c in match[0]))
        cursor = match.end()
    chunks.append(literal_text(text[cursor:], latin_quotes))
    return "".join(chunks)


def unicode_symbol(char, math=False):
    if char == '✗':
        return r'\text{\ding{55}}' if math else r'\ding{55}'
    # Circled footnote markers occur inside superscripts as well as ordinary text.
    # NewTX's OT1 math text font cannot represent these Unicode characters.
    if math and char in GREEK_MATH:
        return GREEK_MATH[char]
    code = ord(char)
    if 0x1D400 <= code <= 0x1D7FF:
        # OCR sometimes leaves mathematical alphanumerics in prose. Text
        # fonts do not contain them; retain the variable and its math style.
        name = unicodedata.name(char, '')
        base = unicodedata.normalize('NFKC', char)
        base = GREEK_MATH.get(base, base)
        if base != char:
            command = ('mathbb' if 'DOUBLE-STRUCK' in name else 'mathfrak' if 'FRAKTUR' in name
                       else 'mathcal' if 'SCRIPT' in name else 'mathtt' if 'MONOSPACE' in name
                       else 'mathsf' if 'SANS-SERIF' in name else None)
            if command:base = '\\'+command+'{'+base+'}'
            if 'BOLD' in name:base = r'\boldsymbol{'+base+'}'
            return base if math else r'\ensuremath{'+base+'}'
    symbols={'∈':r'\in','∉':r'\notin','≠':r'\neq','ℝ':r'\mathbb{R}',
             '♡':r'\heartsuit','♢':r'\diamondsuit','♣':r'\clubsuit','♠':r'\spadesuit',
             '⋯':r'\cdots','✓':r'\checkmark','∑':r'\sum','∏':r'\prod','∫':r'\int',
             '√':r'\surd','±':r'\pm','×':r'\times','÷':r'\div','≤':r'\leq',
             '≥':r'\geq','≈':r'\approx','→':r'\to','←':r'\leftarrow','↔':r'\leftrightarrow',
             '∀':r'\forall','∃':r'\exists','∅':r'\varnothing','⊂':r'\subset',
             '∪':r'\cup','∩':r'\cap',
             '⊆':r'\subseteq','⊥':r'\perp','⊤':r'\top','∥':r'\parallel',
             '∧':r'\land','∨':r'\lor','¬':r'\neg','∞':r'\infty',
             '⇒':r'\Rightarrow','⇐':r'\Leftarrow','⇔':r'\Leftrightarrow','∼':r'\sim',
             '∴':r'\therefore','∵':r'\because'}
    if char in symbols:
        return symbols[char] if math else r'\ensuremath{'+symbols[char]+'}'
    if char in '◀▶':
        symbol = r'\blacktriangleleft' if char == '◀' else r'\blacktriangleright'
        return symbol if math else r'\ensuremath{' + symbol + '}'
    if char in '₀₁₂₃₄₅₆₇₈₉':
        subscript='_{'+str('₀₁₂₃₄₅₆₇₈₉'.index(char))+'}'
        return subscript if math else r'\ensuremath{{}'+subscript+'}'
    cjk_math = math and (0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF
                        or 0xFF01 <= code <= 0xFF60 or 0x20000 <= code <= 0x3134F)
    if (0x2460 <= code <= 0x24FF or 0x400 <= code <= 0x52F or 0x2160 <= code <= 0x2188
            or char in "∞☉↗↘∼≡′—" or cjk_math):
        glyph = r'{\BookUnicodeFont\char"' + f"{ord(char):X}" + "}"
        return r"\mbox{" + glyph + "}" if math else glyph
    return None


def math_tex(text):
    # TeX from OCR is mathematical input, never executable document instructions.
    forbidden = r"\\(?:input|include|write\d*|openout|openin|read|catcode|usepackage|documentclass|def|edef|gdef|xdef|newcommand|renewcommand|csname|endcsname|special|directlua|pdfobj|immediate|loop|repeat)\b"
    if re.search(forbidden, text):
        raise ValueError("Unsafe command in source formula")
    for env in re.findall(r"\\(?:begin|end)\{([^}]+)\}", text):
        if env not in ("aligned", "alignedat", "array", "cases", "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix", "gathered", "split"):
            raise ValueError("Unsupported formula environment: " + env)
    text,_=math_compatibility(text)
    chunks = []
    for n,char in enumerate(text):
        replacement = unicode_symbol(char, math=True)
        if (replacement and re.search(r'\\[A-Za-z]+$',replacement)
                and n+1 < len(text) and text[n+1].isascii() and text[n+1].isalpha()):
            replacement += ' '  # End the control word before the next variable.
        chunks.append(replacement or char)
    return ''.join(chunks)


def mixed_title(text):
    # Model title fields may copy explicit TeX math delimiters from the source.
    parts = re.split(r"(\$[^$]*\$)", text)
    return "".join("$" + math_tex(p[1:-1]) + "$" if p.startswith("$") and p.endswith("$") else escape(p) for p in parts)


def bookmark_title(index,lo,hi):
    """Plain Unicode fallback for PDF strings; printed headings keep native math."""
    symbols={'cdots':'⋯','ldots':'…','dots':'…','in':'∈','infty':'∞','times':'×','to':'→',
             'alpha':'α','beta':'β','gamma':'γ','delta':'δ','epsilon':'ε','lambda':'λ',
             'pi':'π','sigma':'σ','omega':'ω','mathbb':'','mathrm':'','text':'','operatorname':'',
             'left':'','right':'','quad':' ','qquad':' '}
    values=[]
    for atom,a,z in index.fragments(lo,hi):
        text=atom['content'][a:z]
        if atom['kind']=='math':
            text=re.sub(r'\\([A-Za-z]+)',lambda m:symbols.get(m[1],m[1]),text)
            text=re.sub(r'\\[!,;: ]',' ',text).replace('{','').replace('}','')
        values.append(text)
    text=re.sub(r'\s+',' ',''.join(values)).strip()
    return ''.join(ESCAPES.get(c,c) for c in text)


def reference_number_mismatch(reference, targets):
    labels = {"式": "equation", "公式": "equation", "算法": "algorithm", "例": "example", "例题": "example",
              "定理": "theorem", "引理": "lemma", "推论": "corollary", "定义": "definition", "图": "figure", "表": "table", "习题": "exercise"}
    match = re.fullmatch(r"(式|公式|算法|例题|例|定理|引理|推论|定义|图|表|习题)\s*[(（]?\s*([A-Z0-9]+(?:[.．]\d+)+)\s*[)）]?", reference["text"])
    target = targets.get(reference["target"])
    return bool(match and target and (target["kind"] != labels[match[1]] or
                target["number"].replace("．", ".") != match[2].replace("．", ".")))


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell, self.in_cell, self.in_math = [], None, "", False, False
        self.spans, self.row_spans = [], None
        self.styles = []
        self.complex = False
        self.row_colors = []
        self.row_headers = []
        self.row_color, self.row_header = None, False
        self.cell_breaks = False

    def handle_starttag(self, tag, attrs):
        if tag not in ("table", "tbody", "thead", "tr", "td", "th", "eq", "br", "i", "b", "sup", "sub"):
            self.complex = True
        if tag in ('i', 'b', 'sup', 'sub'):
            if not self.in_cell or self.in_math or attrs:
                self.complex = True
            if tag in ('sup', 'sub') and any(t in ('sup', 'sub') for t in self.styles):
                self.complex = True
            self.styles.append(tag)
            self.cell += {'i': r'{\itshape ', 'b': r'{\bfseries ',
                          'sup': r'\textsuperscript{', 'sub': r'\textsubscript{'}[tag]
        if tag == "tr":
            self.row = []
            self.row_spans = []
            colors = [v for k,v in attrs if k == 'bgcolor']
            color = colors[0] if colors else None
            if colors and (len(colors) != 1 or not isinstance(color,str) or not re.fullmatch(r'#[0-9A-Fa-f]{6}',color)):
                self.complex = True
            self.row_color = color[1:].upper() if color and re.fullmatch(r'#[0-9A-Fa-f]{6}',color) else None
            self.row_header = False
        if tag in ("td", "th"):
            if tag == 'th':
                self.row_header = True
            if any(k == 'rowspan' and v != '1' for k,v in attrs):
                self.complex = True
            span = next((v for k,v in attrs if k == 'colspan'), '1')
            if not isinstance(span,str) or not re.fullmatch(r'[1-9]|10',span):
                self.complex = True
                span = '1'
            if self.row_spans is not None:
                self.row_spans.append(int(span))
            self.in_cell, self.cell = True, ""
        if tag == "eq":
            if not self.in_cell or self.in_math or any(t in ('sup', 'sub') for t in self.styles):
                self.complex = True
            self.in_math = True
            self.cell += "$"
        if tag == "br":
            if not self.in_cell or self.in_math or any(t in ('sup', 'sub') for t in self.styles):
                self.complex = True
            self.cell_breaks = True
            self.cell += r'\newline '

    def handle_endtag(self, tag):
        if tag in ('i', 'b', 'sup', 'sub'):
            if not self.styles or self.styles.pop() != tag:
                self.complex = True
            self.cell += '}'
        if tag == "eq":
            if not self.in_math:
                self.complex = True
            self.in_math = False
            self.cell += "$"
        if tag in ("td", "th"):
            if self.styles or self.in_math:
                self.complex = True
            if self.row is None:
                self.complex = True
            else:
                self.row.append(self.cell)
            self.in_cell = False
        if tag == "tr":
            if self.row:
                self.rows.append(self.row)
                self.spans.append(self.row_spans)
                self.row_colors.append(self.row_color)
                self.row_headers.append(self.row_header)
            self.row = None

    def handle_data(self, data):
        if self.in_cell:
            self.cell += math_tex(data) if self.in_math else escape(data)


def table_columns(parser):
    """Only a full-width first heading may span an otherwise regular grid."""
    if parser.complex or parser.styles or parser.in_math or parser.in_cell or parser.row is not None or not parser.rows:
        return None
    columns = max(len(r) for r in parser.rows)
    if not 1 <= columns <= 10:
        return None
    for n,(row,spans) in enumerate(zip(parser.rows,parser.spans)):
        if n == 0 and len(row) == 1 and spans == [columns]:
            continue
        if len(row) != columns or spans != [1]*columns:
            return None
    return columns


def table_content(parser, rows=None):
    rows = parser.rows if rows is None else rows
    columns = table_columns(parser)
    result = []
    for n,row in enumerate(rows):
        cells = [cell.replace(',', r',\allowbreak{}') for cell in row]
        color = parser.row_colors[n]
        if color:
            result.append(r'\rowcolor[HTML]{'+color+'}')
        if n == 0 and columns > 1 and parser.spans[n] == [columns]:
            result.append('\\multicolumn{'+str(columns)+'}{c}{'+cells[0]+r'} \\'+'\n'+r'\midrule')
        else:
            result.append(' & '.join(cells)+r' \\')
            if n == 0 and len(rows)>1 and parser.row_headers[n]:
                result.append(r'\midrule')
    return '\n'.join(result)


def table_tex(html, in_box=False):
    parser = TableParser()
    parser.feed(html)
    rows = parser.rows
    columns = table_columns(parser)
    if columns is None:
        return None
    # Malformed OCR math in one cell must not abort the entire book. Preserve
    # the original table image via the existing complex-table fallback instead.
    for row in rows:
        for cell in row:
            depth, dollars, i = 0, 0, 0
            while i < len(cell):
                if cell[i] == '\\' and i+1 < len(cell) and cell[i+1] in '{}$\\':
                    i += 2
                    continue
                if cell[i] == '{': depth += 1
                if cell[i] == '}': depth -= 1
                if cell[i] == '$': dollars += 1
                if depth < 0: return None
                i += 1
            if depth or dollars % 2 or cell.count(r'\(') != cell.count(r'\)'):
                return None
    # Layer names such as Conv2.1,Conv2.2 must be able to wrap in a
    # longtable's fixed-width columns, without changing the visible text.
    content = table_content(parser)
    if parser.cell_breaks:
        column = r'>{\raggedright\arraybackslash}p{\dimexpr\linewidth/'+str(columns)+r'-2\tabcolsep\relax}'
        env = 'longtable' if len(rows)>12 and not in_box else 'tabular'
        return ('\n\\par\\begingroup\\small\\linespread{1.15}\\selectfont\n'
                '\\noindent\\begin{'+env+'}{'+column*columns+'}\n\\toprule\n'+content+
                '\n\\bottomrule\n\\end{'+env+'}\n\\par\\endgroup\n')
    if len(rows) > 12 and not in_box:
        column = "p{\\dimexpr\\linewidth/" + str(columns) + "-2\\tabcolsep\\relax}"
        # Narrow plain-text tables need natural columns: equal fixed columns
        # needlessly split short Chinese headers. Long/math cells keep wrapping.
        plain_rows = []
        for row in rows:
            plain = []
            for cell in row:
                previous = None
                while previous != cell:
                    previous = cell
                    cell = re.sub(r'\{\\(?:itshape|bfseries) ([^{}]*)\}', r'\1', cell)
                plain.append(cell)
            plain_rows.append(plain)
        widths=[max(sum(10.5 if ord(c)>127 else 5.3 for c in row[n]) for row in plain_rows if len(row)==columns) for n in range(columns)]
        short=all('\\' not in cell and '$' not in cell for row in plain_rows for cell in row) and sum(widths)+12*columns<375
        specification='c'*columns if short else column*columns
        return "\n{\\setlength{\\LTleft}{\\fill}\\setlength{\\LTright}{\\fill}\n\\begin{longtable}{" + specification + "}\n\\toprule\n" + content + "\n\\bottomrule\n\\end{longtable}}\n"
    if len(rows) > 12:
        return None
    return "\n\\par\\addvspace{6pt}\\noindent\\makebox[\\linewidth][c]{%\n\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}{" + "c" * columns + "}\n\\toprule\n" + content + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}}\\par\\addvspace{6pt}\n"


def footnote_marker_span(content, start, end):
    """Include an OCR marker's superscript wrappers without touching its base."""
    while True:
        prefix = re.search(r'(?:\^|\\(?:text|mbox|mathrm|textsuperscript))\s*\{\s*$', content[:start])
        suffix = re.match(r'\s*\}', content[end:])
        if prefix and suffix:
            start, end = prefix.start(), end + suffix.end()
        else:
            prefix = re.search(r'\^\s*$', content[:start])
            if prefix:
                start = prefix.start()
            return start, end


class Renderer:
    def __init__(self, index, decisions, registry, references, directory, config=None, heading_layout=None):
        from book_pipeline.ingestion.panels import panel_environments, panel_end_marks
        panels, panel_evidence = panel_environments(index, registry)
        from book_pipeline.publishing.side_notes import side_note_rows
        changed = {c['atom'] for c in decisions['corrections']} | {r['atom'] for r in references}
        self.side_note_rows = side_note_rows(index, panels, registry,
            [*decisions['exclusions'], *decisions.get('page_footnotes', []),
             *(dict(lo=n['reference']['edited_lo'], hi=n['reference']['edited_hi'])
               for n in decisions.get('page_footnotes', []) if n.get('reference'))], changed)
        self.panel_end_marks = panel_end_marks(index, panels, changed)
        from book_pipeline.publishing.native_decorations import native_decorations
        self.terminal_marks, self.source_rules = native_decorations(index, changed)
        from book_pipeline.publishing.raster_decorations import raster_decorations
        raster_panels, raster_rows, raster_rules, raster_evidence = raster_decorations(
            index, registry, [*decisions['exclusions'], *decisions.get('page_footnotes', [])], changed)
        panels.extend(raster_panels)
        self.side_note_rows.extend(raster_rows)
        self.source_rules.update(raster_rules)
        from book_pipeline.publishing.raster_marks import raster_marks
        self.raster_marks, self.raster_labels, _ = raster_marks(
            index, panels, directory,
            [*registry, *decisions['exclusions'], *decisions.get('page_footnotes', [])], changed)
        from book_pipeline.publishing.native_ocr_marks import native_ocr_marks
        self.native_ocr_punctuation, fallback_marks, fallback_evidence = native_ocr_marks(
            index, directory, [*decisions['exclusions'], *decisions.get('page_footnotes', [])],
            changed | set(decisions.get('formula_repairs', {})),
            {**{a:r['latex'] for a,r in decisions.get('native_math_styles', {}).items()},
             **{a:r['text'] for a,r in decisions.get('native_math_text', {}).items()}})
        self.raster_marks.update(fallback_marks)
        from book_pipeline.publishing.raster_inline_ink import raster_inline_ink
        self.raster_inline_ink = raster_inline_ink(index, directory,
            [*decisions['exclusions'], *decisions.get('page_footnotes', [])], changed)
        from book_pipeline.publishing.raster_reference_ink import raster_reference_ink
        for atom, runs in raster_reference_ink(index, directory,
                [*decisions['exclusions'], *decisions.get('page_footnotes', [])], changed).items():
            self.raster_inline_ink.setdefault(atom, []).extend(runs)
            self.raster_inline_ink[atom].sort(key=lambda r: r['start'])
        from book_pipeline.publishing.native_code import recover_native_code
        self.native_code,self.native_code_rows=recover_native_code(index,directory,changed)
        # A paired code/caption row owns its panel inside the main column.
        # Keeping the old outer wrapper would also put the caption in the box.
        panels=[p for p in panels if not any(r['code_range']==[p['lo'],p['hi']]
                                             for r in self.native_code_rows)]
        registry = [*registry, *panels]
        self.index, self.decisions, self.registry = index, decisions, registry
        # A quote-only fragment beside math or a link inherits its source
        # paragraph's script, rather than guessing from the fragment alone.
        self.latin_quote_groups = {group for group, positions in index.groups.items()
                                   if latin_quote_context(''.join(index.atoms[n]['content']
                                       for n in positions if index.atoms[n]['kind'] == 'text'))}
        self.directory = Path(directory)
        self.config = config or {}
        self.typography = validate_typography(self.config.get('typography'))
        self.heading_layout = HeadingLayout([o for o in registry if o['kind'] in HEADINGS], heading_layout)
        self.refs = defaultdict(list)
        self.corrections = defaultdict(list)
        self.issues = []
        self.tex_compatibility=[]
        self.formula_repairs = decisions.get('formula_repairs', {})
        self.table_repairs = decisions.get('table_repairs', {})
        self.source_order_layout=[*panel_evidence, *raster_evidence, *self.side_note_rows]
        self.source_order_layout.extend(fallback_evidence)
        self.source_order_layout.extend(dict(method=l['method'],atom=a,lines=l['lines'],
            page=l['page'],bbox=l['bbox']) for a,l in self.native_code.items())
        self.list_prefixes = {}
        self.source_list_styles = None
        self.crop_prompt_images = set()
        joins, rejected = supported_joins(index, decisions)
        self.issues.extend(rejected)
        self.join_pairs = {(j["left"], j["right"]) for j in joins}
        self.join_left = {left for left, _ in self.join_pairs}
        self.join_right = {right for _, right in self.join_pairs}
        for c in decisions["corrections"]:
            self.corrections[c["atom"]].append(c)
        targets = {o["anchor"]: o for o in registry}
        for r in references:
            if reference_number_mismatch(r, targets):
                self.issues.append({"reason": "explicit_reference_number_mismatch; retained original text without link", "reference": r})
            elif any(r["start_offset"] < c["end_offset"] and r["end_offset"] > c["start_offset"] for c in self.corrections[r["atom"]]):
                self.issues.append({"reason": "reference_overlaps_ocr_correction", "reference": r})
            else:
                self.refs[r["atom"]].append(r)
        self.assets, self.ledger, self.link_targets, self.anchors = {}, [], [], []
        from book_pipeline.ingestion.source import source_hyperlinks
        from book_pipeline.publishing.external_links import external_url
        self.external_links = {a: url for a, raw in source_hyperlinks(index).items()
                               if (url := external_url(raw)) is not None}
        self.rendered_external_links = []
        from book_pipeline.publishing.image_search import ImageSearch
        self.image_search = ImageSearch(index, self.directory)
        self.source_anchors = {}
        edited_atoms = {atom for atom, rows in self.corrections.items() if rows} | {atom for atom, rows in self.refs.items() if rows}
        from book_pipeline.publishing.native_examples import native_examples
        self.example_ink, self.example_labels = native_examples(index, registry, decisions['exclusions'],
            edited_atoms, pages=decisions.get('reviewed_ink_pages', []))
        self.source_order_layout.extend(dict(run, atom=atom) for atom,runs in self.example_ink.items() for run in runs)
        self.recovered_figures = recover_fragmented_figures(index, registry, self.directory, edited_atoms)
        from book_pipeline.publishing.figure_recovery import recover_native_vector_labels
        self.recovered_figures.update(recover_native_vector_labels(index,self.directory,edited_atoms,
            reviewed_pages=decisions.get('reviewed_vector_label_pages', [])))
        from book_pipeline.publishing.image_labels import reviewed_image_label_assets
        self.recovered_figures.update(reviewed_image_label_assets(index, self.directory,
            self.config, registry, decisions['exclusions'],
            edited_atoms | set(self.recovered_figures)))
        self.image_rows = recover_horizontal_images(index, registry, self.directory, edited_atoms,
            image_boxes={a: r['bbox'] for a, r in self.recovered_figures.items()},
            reviewed_pages=decisions.get('reviewed_figure_order_pages', []), exclusions=decisions['exclusions'])
        self.image_row_members = {member for row in self.image_rows.values() for member in row['members']}
        self.image_row_groups = {group for row in self.image_rows.values() for group in row['groups']}
        self.image_row_targets = {target for row in self.image_rows.values() for target in row['targets']}
        for atom, row in self.image_rows.items():
            self.source_order_layout.append({'atom': atom, 'method': 'horizontal_source_image_row', **row})
        self.figure_labels = {label for figure in self.recovered_figures.values() for label in figure['labels']}
        for atom, figure in self.recovered_figures.items():
            self.source_order_layout.append({'atom': atom, 'method': 'fragmented_diagram_preserved_from_source_page', **figure})
        self.bold_spans=[index.span(s) for s in decisions.get('bold_spans',[])]
        from book_pipeline.structure.run_in_titles import mixed_run_in_title_spans
        mixed_titles = mixed_run_in_title_spans(index, [*registry, *decisions['exclusions']],
            {c['atom'] for c in decisions['corrections']},
            reviewed_prose_pages=decisions.get('reviewed_prose_prefix_pages', []))
        self.bold_spans.extend((r['lo'],r['mid']) for r in mixed_titles)
        self.source_order_layout.extend(mixed_titles)
        from book_pipeline.structure.run_in_titles import numbered_prose_label_spans
        prose_labels = numbered_prose_label_spans(index, decisions.get('reviewed_numbered_label_pages', []),
            [*registry, *decisions['exclusions']], {c['atom'] for c in decisions['corrections']})
        self.bold_spans.extend((r['lo'],r['mid']) for r in prose_labels)
        self.source_order_layout.extend(prose_labels)
        self.numbered_label_stars = {r['raised_text_star']['atom']:r['raised_text_star']
                                    for r in [*mixed_titles,*prose_labels] if r.get('raised_text_star')}
        self.numbered_math_stars = {r['raised_math_star'] for r in [*mixed_titles,*prose_labels]
                                   if r.get('raised_math_star')}
        self.source_styles = decisions.get('source_styles', {})
        self.toc_position = min((e["lo"] for e in decisions["exclusions"] if "original_toc" in e.get("reasons", [e["reason"]])), default=None)
        self.page_footnotes = decisions.get('page_footnotes', [])
        self.rendered_footnotes = []
        self.footnote_bodies = {}
        self.footnote_markers = defaultdict(list)
        for note in self.page_footnotes:
            if note['status'] != 'matched':
                continue
            reference = note['reference']
            self.add_footnote_marker(reference['edited_lo'], reference['edited_hi'], note, True)
            self.add_footnote_marker(note['marker_lo'], note['marker_hi'], note, False)
        from book_pipeline.publishing.margin_assets import margin_assets
        self.margin_assets = margin_assets(index, registry,
            [*decisions['exclusions'], *self.side_note_rows], edited_atoms)
        self.margin_references = {r['reference']:r for r in self.margin_assets}
        self.margin_targets = {t for r in self.margin_assets for t in r['targets']}
        self.source_order_layout.extend(self.margin_assets)

    def margin_asset_tex(self, row):
        label = self.index.atoms[self.index.ids[row['label']]]
        image = self.index.atoms[self.index.ids[row['image']]]
        title = self.source_marker(label) + self.text_fragment(label, 0, label['length'])
        marks = ''.join(self.anchor(t) for t in row['targets']) + self.source_marker(image)
        return ('\\BookMarginAsset{' + title + '}{' + marks
                + '\\includegraphics[width=\\linewidth]{' + self.asset(image) + '}}')

    def add_footnote_marker(self, lo, hi, note, reference):
        if lo == hi and reference and note.get('reference',{}).get('reviewed_missing_callout'):
            address = self.index.address(lo,end=True)
            atom = self.index.atoms[self.index.ids[address['atom']]]
            offset = address['offset']
            if atom['kind'] != 'text' or not 0 < offset <= len(atom['content']):
                raise ValueError('Reviewed missing footnote must follow existing prose')
            if (any(c['start_offset'] < offset < c['end_offset'] for c in self.corrections[atom['id']])
                    or any(m['start'] <= offset <= m['end'] for m in self.footnote_markers[atom['id']])):
                raise ValueError('Reviewed missing footnote overlaps another edit or marker')
            self.footnote_markers[atom['id']].append(dict(start=offset,end=offset,
                tex='\\BookFootnoteReference{'+note['id']+'}'))
            self.anchors.append(note['reference_anchor'])
            note['insert_after'] = lo
            return
        parts = list(self.index.fragments(lo, hi))
        if len(parts) != 1 or parts[0][0]['kind'] not in {'text', 'math'}:
            raise ValueError('Footnote marker must occupy one text or inline math atom: ' + note['id'])
        atom, a, z = parts[0]
        a, z = footnote_marker_span(atom['content'], a, z)
        if any(a < c['end_offset'] and z > c['start_offset'] for c in self.corrections[atom['id']]):
            raise ValueError('Footnote marker overlaps an OCR correction: ' + note['id'])
        if any(a < m['end'] and z > m['start'] for m in self.footnote_markers[atom['id']]):
            raise ValueError('Overlapping matched footnote markers: ' + note['id'])
        command = 'BookFootnoteReference' if reference else 'BookFootnoteLabel'
        self.footnote_markers[atom['id']].append(dict(start=a, end=z, tex='\\' + command + '{' + note['id'] + '}'))
        if reference:
            self.anchors.append(note['reference_anchor'])
            if atom['kind'] == 'text':
                note['insert_after'] = self.index.prefix[self.index.ids[atom['id']]] + z

    def page_footnote_body(self, note):
        if note['id'] in self.footnote_bodies:
            return self.footnote_bodies[note['id']]
        chunks, previous = [], None
        for atom, a, z in self.index.fragments(note['lo'], note['hi']):
            if previous is not None and previous['group'] != atom['group']:
                chunks.append('\\par\n')
            chunks.append(self.fragment(atom, a, z, False))
            previous = atom
        body = ''.join(chunks)
        self.footnote_bodies[note['id']] = body
        return body

    def page_footnote_tex(self, note):
        """Pair page-local matched labels; retain unmatched text and native math."""
        body = self.page_footnote_body(note)
        self.anchors.append(note['anchor'])
        record = {k:note[k] for k in ('id','anchor','reference_anchor','status','page','reason')}
        record.update(original_marker=note['marker']['text'] if note['marker'] else None)
        if note['status'] == 'matched':
            record.update(numbering='rendered_page_from_one', marker_style=note['marker']['style'],
                          reference_order=note['reference']['edited_lo'])
        self.rendered_footnotes.append(record)
        return '\\BookPageFootnote{' + note['anchor'] + '}{' + body + '}\n'

    def asset(self, atom, row=None):
        source = Path(atom["asset"])
        searchable = self.image_search.row_asset(row) if row else self.image_search.asset(atom)
        for row in self.image_search.evidence:
            if row not in self.source_order_layout:
                self.source_order_layout.append(row)
        if searchable:
            relative = str(searchable.relative_to(self.directory))
            self.assets[str(source)] = relative
            return relative
        name = digest(source)[:20] + source.suffix.lower()
        (self.directory / "images").mkdir(exist_ok=True)
        destination = self.directory / "images" / name
        if not destination.exists():
            shutil.copy2(source, destination)
        self.assets[str(source)] = "images/" + name
        return "images/" + name

    def text_fragment(self, atom, lo, hi):
        text_escape = lambda text: self.source_text_escape(atom, text)
        changes = []
        internal_links = set()
        markers = self.footnote_markers[atom['id']]
        for marker in markers:
            start, end = marker['start'], marker['end']
            intersects = lo < start <= hi if start == end else start < hi and end > lo
            if intersects:
                if not lo <= start <= end <= hi:
                    raise ValueError('Rendering boundary splits a matched footnote marker: ' + atom['id'])
                changes.append((start, end, marker['tex']))
                internal_links.add((start, end))
        for c in self.corrections[atom["id"]]:
            if lo <= c["start_offset"] and c["end_offset"] <= hi:
                changes.append((c["start_offset"], c["end_offset"], text_escape(c["replacement"])))
        for r in self.refs[atom["id"]]:
            start, end = max(lo, r['start_offset']), min(hi, r['end_offset'])
            spans = [(start, end)] if start < end else []
            for marker in markers:
                spans = [(x, y) for a, z in spans for x, y in
                         ((a, min(z, marker['start'])), (max(a, marker['end']), z)) if x < y]
            for start, end in spans:
                text = r['text'] if (start,end)==(r['start_offset'],r['end_offset']) else atom['content'][start:end]
                body = (self.source_text_fragment(atom, start, end)
                        if self.source_styles.get(atom['id']) and text == atom['content'][start:end] else text_escape(text))
                changes.append((start, end, "\\BookLink{" + r["target"] + "}{" + body + "}"))
                self.link_targets.append(r["target"])
                internal_links.add((start, end))
        prefix = self.list_prefixes.get(atom['id'])
        star = self.numbered_label_stars.get(atom['id'])
        if (star and lo <= star['start'] < star['end'] <= hi
                and not any(a < star['end'] and star['start'] < z for a,z,_ in changes)):
            changes.append((star['start'],star['end'],r'\textsuperscript{\ensuremath{\ast}}'))
        if prefix and lo == 0 and prefix <= hi and not any(a < prefix and b > 0 for a,b,_ in changes):
            # The list environment displays this exact source label once in
            # its margin. Consume its original bytes without duplicating it.
            changes.append((0, prefix, ''))
        label = self.raster_labels.get(atom['id'])
        if (label and lo <= label['start'] < label['end'] <= hi
                and not any(a < label['end'] and label['start'] < z for a,z,_ in changes)):
            rgb = ','.join(f'{c:g}' for c in label['color'])
            changes.append((label['start'], label['end'], '{\\color[rgb]{'+rgb+'}'
                            + text_escape(atom['content'][label['start']:label['text_end']]) + '}'
                            + '\\hspace{'+f"{label['gap_after_bp']:g}"+'bp}'))
            if label not in self.source_order_layout:
                self.source_order_layout.append(label)
        mark = self.terminal_marks.get(atom['id'])
        if (mark and lo <= mark['start'] < mark['end'] <= hi
                and not any(a < mark['end'] and mark['start'] < z for a,z,_ in changes)):
            # Retain the original colored glyph, consuming only its preceding
            # whitespace. The proof symbol in an explanatory note is ordinary
            # prose because it lacks the source right-edge evidence.
            symbol_start = atom['content'].rfind(mark['symbol'], mark['start'], mark['end'])
            glyph = self.source_text_fragment(atom, symbol_start, symbol_start+1)
            changes.append((mark['start'],mark['end'],r'\BookTerminalMark{'+glyph+'}'))
            if mark not in self.source_order_layout:
                self.source_order_layout.append(mark)
        chunks, cursor = [], lo
        for run in self.example_labels.get(atom['id'], []):
            start, end = run['start'], run['end']
            if lo <= start < end <= hi and not any(a < end and start < z for a,z,_ in changes):
                changes.append((start, end, ('\n\\par\\noindent ' if start else '')
                    + r'\textbf{' + self.source_text_fragment(atom, start, end) + '}'))
                row = dict(run, atom=atom['id'])
                if row not in self.source_order_layout:
                    self.source_order_layout.append(row)
        for start, end, replacement in sorted(changes):
            chunks.append(self.external_fragment(atom, cursor, start,
                          self.source_text_fragment(atom, cursor, start)))
            chunks.append(replacement if (start, end) in internal_links
                          else self.external_fragment(atom, start, end, replacement))
            cursor = end
        chunks.append(self.external_fragment(atom, cursor, hi,
                      self.source_text_fragment(atom, cursor, hi)))
        return "".join(chunks)

    def external_fragment(self, atom, lo, hi, value):
        url = self.external_links.get(atom['id'])
        if not url or lo >= hi or not value:
            return value
        from book_pipeline.publishing.external_links import external_link_tex
        row = dict(atom=atom['id'], page=atom['page']+1, start=lo, end=hi, url=url)
        if row not in self.rendered_external_links:
            self.rendered_external_links.append(row)
        return external_link_tex(url, value)

    def source_text_fragment(self, atom, lo, hi):
        """Compose independently owned source styles with existing ink runs."""
        from book_pipeline.publishing.raster_styles import METHOD as STYLE_METHOD
        chunks, cursor = [], lo
        previous = 0
        for run in self.source_styles.get(atom['id'], []):
            start, end = run['start'], run['end']
            if (run.get('method') != STYLE_METHOD
                    or type(start) is not int or type(end) is not int
                    or not previous <= start < end <= len(atom['content'])
                    or atom['content'][start:end] != run.get('quote')
                    or type(run.get('italic')) is not bool or type(run.get('bold')) is not bool
                    or ('color' in run and (not isinstance(run['color'], str)
                        or not re.fullmatch(r'[0-9A-Fa-f]{6}', run['color'])
                        or not run.get('evidence')))
                    or not (run['italic'] or run['bold'] or run.get('cjk_family')=='calligraphic'
                            or run.get('color') and run.get('evidence'))
                    or run.get('cjk_family') not in {None, 'sans', 'calligraphic'}
                    or (run.get('cjk_family') and (run['italic']
                        or (run['cjk_family']=='sans' and not run['bold'])
                        or not re.fullmatch(r'[\u3400-\u9fff]+', run['quote'])))):
                raise ValueError('Invalid source text style range: ' + atom['id'])
            previous = end
            a, z = max(lo, start), min(hi, end)
            if a >= z: continue
            chunks.append(self.source_ink_fragment(atom, cursor, a))
            switches = (r'\itshape' if run['italic'] else '') + (r'\bfseries' if run['bold'] else '')
            if run.get('cjk_family') == 'sans':
                switches = r'\heiti'
            elif run.get('cjk_family') == 'calligraphic':
                switches = r'\BookSourceKaiFont' + (r'\bfseries' if run['bold'] else '')
            if run.get('color'):
                switches += r'\color[HTML]{'+run['color']+'}'
            # An overlay split can start with a source space. Terminate the
            # font control word explicitly so TeX cannot eat that word boundary.
            terminator = '{}' if atom['content'][a:a+1].isspace() else ' '
            chunks.append('{'+switches+terminator+self.source_ink_fragment(atom, a, z)+'}')
            row = dict(**run, atom=atom['id'], page=atom['page']+1, bbox=atom.get('bbox'))
            if row not in self.source_order_layout: self.source_order_layout.append(row)
            cursor = z
        chunks.append(self.source_ink_fragment(atom, cursor, hi))
        return ''.join(chunks)

    def source_text_escape(self, atom, text):
        escape_text = lambda value: escape(value, atom['group'] in self.latin_quote_groups)
        if atom['role'] in CAPTION_ROLES:
            from book_pipeline.publishing.caption_layout import caption_panel_range_tex
            return caption_panel_range_tex(text, escape_text)
        return escape_text(text)

    def source_ink_fragment(self, atom, lo, hi):
        """Apply observed ink, preserving text and source offsets."""
        text_escape = lambda text: self.source_text_escape(atom, text)
        chunks, cursor = [], lo
        from book_pipeline.publishing.native_examples import INK_METHOD
        for run in [*(atom.get('source_text_runs') or self.example_ink.get(atom['id'], [])), *self.raster_inline_ink.get(atom['id'], [])]:
            a, z = max(lo, run['start']), min(hi, run['end'])
            if a >= z: continue
            rgb = run['color']
            if (run.get('method') not in {'native_span_ink_v1', 'neighbor_verified_raster_square_ink_v1',
                                       'exact_cpu_scan_note_reference_ink_v1', INK_METHOD}
                    or not 0 <= run['start'] < run['end'] <= len(atom['content'])
                    or a < cursor or len(rgb) != 3 or not all(isinstance(c,(int,float)) and 0 <= c <= 1 for c in rgb)):
                raise ValueError('Invalid source text ink range: ' + atom['id'])
            if run.get('method') in {'neighbor_verified_raster_square_ink_v1', 'exact_cpu_scan_note_reference_ink_v1'} and run not in self.source_order_layout:
                self.source_order_layout.append(run)
            chunks.append(text_escape(atom['content'][cursor:a]))
            if run.get('method') in {'neighbor_verified_raster_square_ink_v1', 'exact_cpu_scan_note_reference_ink_v1'}:
                # XeTeX's color driver uses these balanced specials. Avoid a
                # TeX group around the existing square: grouping changes the
                # following Latin space factor and can move the rest of a line.
                chunks.append(r'\special{color push rgb ' + ' '.join(f'{c:g}' for c in rgb) + '}'
                              + text_escape(atom['content'][a:z]) + r'\special{color pop}')
                cursor = z
                continue
            text = atom['content'][a:z]
            leading = text[:len(text)-len(text.lstrip())]
            trailing = text[len(text.rstrip()):] if text.strip() else ''
            # xcolor deliberately ignores spaces after its command. Source
            # word boundaries must live outside the color group, including
            # a leading space owned by a colored reference such as " 6".
            chunks.append(text_escape(leading))
            chunks.append('{\\color[rgb]{' + ','.join(f'{c:g}' for c in rgb) + '}'
                          + text_escape(text.strip()) + '}')
            chunks.append(text_escape(trailing))
            gap = run.get('gap_after_em', 0)
            if gap and z == run['end']:
                if not isinstance(gap,(int,float)) or not .25 <= gap <= 2:
                    raise ValueError('Invalid source text gap: ' + atom['id'])
                chunks.append('\\hspace{' + f'{gap:g}' + 'em}')
            cursor = z
        chunks.append(text_escape(atom['content'][cursor:hi]))
        return ''.join(chunks)

    def bold_fragment(self, atom, lo, hi, in_box=False):
        """Retain proven bold spans when a layout captures ordinary prose.

        Captured side-note owners bypass the main flow's style boundaries. A
        prefix can also end inside one text atom, so split at source offsets
        rather than bolding the entire atom or its neighboring mathematics.
        """
        start = self.index.prefix[self.index.ids[atom['id']]]
        cuts = {lo, hi}
        for a, z in self.bold_spans:
            cuts.update(v-start for v in (a, z) if lo < v-start < hi)
        cuts = sorted(cuts)
        result = []
        for a, z in zip(cuts, cuts[1:]):
            value = self.fragment(atom, a, z, in_box)
            if any(x <= start+a and start+z <= y for x, y in self.bold_spans):
                value = font_group(r'\bfseries', value)
            result.append(value)
        return ''.join(result)

    def terminal_identifier_pair(self, atom):
        """Keep a terminal inline identifier beside its preceding CJK word.

        Long expressions retain their ordinary break opportunities. Source
        destinations and individual atom ownership remain outside any box.
        """
        n = self.index.ids[atom['id']] - (atom['kind'] == 'math')
        atoms = self.index.atoms
        if n < 0 or n+1 >= len(atoms):
            return False
        left, math = atoms[n:n+2]
        if (left['kind'] != 'text' or math['kind'] != 'math'
                or left['group'] != math['group'] or left.get('block_type') != 'text'
                or left.get('role') != 'text' or not re.search(r'[\u3400-\u9fff]\s*$',left['content'])
                or self.corrections[left['id']] or self.corrections[math['id']]):
            return False
        if not re.fullmatch(r'(?:\\(?:mathbf|boldsymbol|mathit|mathrm)\{[A-Za-z]\}|[A-Za-z])'
                            r'(?:[_^](?:\{[A-Za-z0-9]+\}|[A-Za-z0-9])){0,2}', math['content']):
            return False
        tail = n+2
        if tail < len(atoms) and atoms[tail]['group'] == math['group']:
            suffix = atoms[tail]
            if (suffix['kind'] != 'text' or self.corrections[suffix['id']]
                    or not re.fullmatch(r'\s*[。！？.!?，,；;：:）)】\]”’]*\s*',suffix['content'])):
                return False
            tail += 1
        return tail == len(atoms) or atoms[tail]['group'] != math['group']

    def opening_math_pair(self, atom):
        """An inline formula cannot strand preceding opening punctuation."""
        n = self.index.ids[atom['id']]
        if not n or atom['kind'] != 'math':
            return False
        left = self.index.atoms[n-1]
        roles = {'text', 'paragraph', 'image_caption', 'chart_caption',
                 'table_caption', 'aside_text', 'page_footnote'}
        if (left['kind'] != 'text' or left['group'] != atom['group']
                or left['page'] != atom['page'] or left['role'] != atom['role']
                or left['role'] not in roles):
            return False
        text = corrected_content(left, self.corrections[left['id']])
        return bool(text and text[-1] in '([（［【「『')

    def fragment(self, atom, lo, hi, in_box, display_row=False, *, image_row_caption=False):
        if atom['kind']=='image' and atom.get('recovery_issue')=='formula_source_crop_requires_transcription':
            # A destination before BookImage starts a separate empty paragraph
            # and can remain on the page preceding the actual image.
            marker=self.source_marker(atom, image_row_caption=image_row_caption)
            keep='\\nobreak' if atom['id'] in self.crop_prompt_images else ''
            return ('\n\\par'+keep+'\n\\BookFormulaImage['+f'{self.image_width(atom):.3f}'+
                    '\\linewidth]{'+self.asset(atom)+'}{'+marker+'}\n')
        # Keep a terminal CJK pair together, including after inline math where
        # xeCJK's look-ahead single-character check has no preceding CJK run.
        # Split source ranges rather than box the text: fonts, ink and link
        # destinations retain their original width and source ownership.
        boundary = hi - 1
        following = self.index.ids[atom['id']] + 1
        terminal = (following == len(self.index.atoms)
                    or self.index.atoms[following]['group'] != atom['group'])
        protected = (atom['kind'] == 'text' and atom.get('role') == 'text'
                     and atom.get('block_type') == 'text' and hi == atom['length']
                     and lo < boundary and terminal and atom['id'] not in self.join_left
                     and re.search(r'[\u3400-\u9fff]{2}$', atom['content'])
                     and not any(c['start_offset'] < boundary < c['end_offset']
                                 for c in self.corrections[atom['id']])
                     and not any(m['start'] < boundary < m['end']
                                 for m in self.footnote_markers[atom['id']])
                     and not (self.list_prefixes.get(atom['id'], 0) > boundary)
                     and not (self.raster_labels.get(atom['id'], {}).get('end', 0) > boundary))
        identifier_tail = (re.search(r'[\u3400-\u9fff]{1,3}\s*$',atom['content'])
                           if atom['kind'] == 'text' and hi == atom['length']
                           and self.terminal_identifier_pair(atom) else None)
        if identifier_tail and lo <= identifier_tail.start():
            # A single CJK glyph beside the identifier still makes an orphan
            # line. Keep a small prose tail with it, without boxing anchors,
            # changing source ownership or suppressing long-formula breaks.
            start = identifier_tail.start()
            end = len(atom['content'].rstrip())
            value = self.content_fragment(atom,lo,start,in_box,display_row=display_row, image_row_caption=image_row_caption)
            value += r'\nobreak{}'.join(self.content_fragment(atom,n,n+1,in_box,display_row=display_row, image_row_caption=image_row_caption)
                                        for n in range(start,end))
        elif protected:
            value = (self.content_fragment(atom, lo, boundary, in_box, display_row=display_row, image_row_caption=image_row_caption)
                     + r'\nobreak{}'
                     + self.content_fragment(atom, boundary, hi, in_box, display_row=display_row, image_row_caption=image_row_caption))
        else:
            value = self.content_fragment(atom, lo, hi, in_box, display_row=display_row, image_row_caption=image_row_caption)
        # Pagination whitespace must not accidentally leave a blank TeX line
        # inside a confirmed paragraph. Source text/coverage remain unchanged.
        if atom["id"] in self.join_left and hi == atom["length"]:
            value = value.rstrip()
        if atom["id"] in self.join_right and lo == 0:
            value = value.lstrip()
        if atom['kind'] == 'text' and hi == atom['length']:
            following = self.index.ids[atom['id']]+1
            if following < len(self.index.atoms):
                next_atom = self.index.atoms[following]
                display = next_atom['kind'] == 'display_math' or (
                    next_atom['kind'] == 'math' and bool(formula_tags(next_atom['content'])))
                if display and atom['group'] != next_atom['group']:
                    # The renderer supplies the display boundary. Retaining
                    # OCR line endings here creates a blank TeX paragraph and
                    # an extra line above the equation, including inside boxes.
                    value = value.rstrip()
        if atom['kind'] == 'text' and hi == atom['length'] and self.terminal_identifier_pair(atom):
            value = value.rstrip() + r'\nobreak{}'
        value = self.source_marker(atom, image_row_caption=image_row_caption) + value
        if lo == 0 and self.example_labels.get(atom['id']):
            value = '\n\\par\\noindent ' + value
        if atom['id'] in self.margin_references and hi == atom['length']:
            value += self.margin_asset_tex(self.margin_references[atom['id']])
        return value

    def source_marker(self, atom, *, image_row_caption=False):
        if atom['id'] in self.image_row_members and not image_row_caption:
            return ''  # All row destinations are emitted together inside the shared image.
        if atom['id'] in self.figure_labels:
            return ''  # These destinations are emitted inside the complete source figure.
        if atom["id"] not in self.source_anchors:
            name = "source-" + atom["id"]
            self.source_anchors[atom["id"]] = name
            # A vertical-mode destination can stay on the preceding page when
            # TeX moves the following paragraph. Attach prose destinations to
            # its first line; displays and image boxes own their own boundaries.
            prefix = "\\leavevmode" if atom['kind'] == 'text' else ""
            return prefix + "\\hypertarget{" + name + "}{}"
        return ""

    def heading_fragment(self, atom, lo, hi):
        value=self.content_fragment(atom,lo,hi,False)
        # Heading macro arguments cannot contain paragraph tokens. Collapse
        # source prose wraps only; inline math's TeX comment newlines must stay.
        return re.sub(r'[\r\n]+',' ',value) if atom['kind']=='text' else value

    def content_fragment(self, atom, lo, hi, in_box, display_row=False, *, image_row_caption=False):
        if atom['id'] in self.image_rows:
            row = self.image_rows[atom['id']]
            markers = ''
            for member in row.get('raster_members', row['members']):
                name = 'source-' + member
                self.source_anchors[member] = name
                markers += '\\hypertarget{' + name + '}{}'
            for target in row['targets']:
                markers += self.anchor(target)
            column = self.source_column_width(atom['page'])
            width = min(1., (row['bbox'][2]-row['bbox'][0]) / max(.25, column))
            carrier = {**atom, 'asset': row['asset']}
            if row.get('lateral_caption'):
                lateral = row['lateral_caption']
                parts = [(self.index.atoms[self.index.ids[v]], 0,
                          self.index.atoms[self.index.ids[v]]['length']) for v in lateral['members']]
                caption = self.caption_tex(parts, image_row_caption=True)
                picture = markers+'\\BookImage[1\\linewidth]{'+self.asset(carrier,row=row)+'}\n'
                return ('\n\\begin{BookSideBySide}{'+f"{lateral['widths'][0]:.5f}"+'}{'+
                    f"{lateral['widths'][1]:.5f}"+'}{'+('1' if lateral['image_left'] else '0')+'}\n'+
                    picture+'\n\\BookSideSwitch\n\\BookCaptionParagraph{'+caption+'}\n'
                    '\\end{BookSideBySide}\n')
            return '\n' + markers + '\\BookImage[' + f'{width:.3f}' + '\\linewidth]{' + self.asset(carrier,row=row) + '}\n'
        if atom['id'] in self.image_row_members and not image_row_caption:
            return ''
        if atom['id'] in self.figure_labels:
            return ''
        if atom["kind"] == "text":
            if atom['id'] in self.native_code:
                if lo!=0 or hi!=atom['length']:
                    raise ValueError('Native code requires complete source ownership')
                from book_pipeline.publishing.native_code import code_tex
                return code_tex(self.native_code[atom['id']])
            return self.text_fragment(atom, lo, hi)
        content = atom["content"]
        aligned = getattr(self, 'native_alignment_rows', {}).get(atom['id'])
        if aligned:
            tex = math_tex(aligned['body']) + compatible_equation_tag(aligned['tag'])
            return '\n% source-atom: ' + atom['id'] + '\n' + tex + '\n% end-source-atom: ' + atom['id'] + '\n'
        changes = [(c['start_offset'], c['end_offset'], c['replacement']) for c in self.corrections[atom['id']]]
        changes += [(m['start'], m['end'], r'\mbox{' + m['tex'] + '}') for m in self.footnote_markers[atom['id']]]
        for start, end, replacement in sorted(changes, reverse=True):
            content = content[:start] + replacement + content[end:]
        if atom['id'] in self.formula_repairs:
            replacement = self.formula_repairs[atom['id']]
            self.tex_compatibility.append(dict(atom=atom['id'], original=content, rendered=replacement,
                evidence=['formula image re-read after a compiler error; replacement passed XeLaTeX syntax validation']))
            content = replacement
        if atom['kind'] in {'math','display_math'}:
            from book_pipeline.publishing.native_math_rows import native_math_rows
            rows = native_math_rows(atom, content, self.index.source.get('source_pdf'))
            if rows:
                self.tex_compatibility.append(dict(atom=atom['id'], original=content, rendered=rows,
                    evidence=['native equals-sign baselines confirm source equation rows; aligned layout preserves every mathematical token and equation number']))
                content = rows
            from book_pipeline.publishing.native_math_rows import native_bottom_aligned_tag
            bottom = native_bottom_aligned_tag(atom, content, self.index.source.get('source_pdf'),
                reviewed=atom['id'] in self.decisions.get('reviewed_equation_tag_atoms', ()))
            compatible,evidence=math_compatibility(content)
            if evidence:
                self.tex_compatibility.append({'atom':atom['id'],'original':content,'rendered':compatible,'evidence':evidence})
            content=compatible
        numbered_inline = atom['kind']=='math' and bool(formula_tags(content))
        from book_pipeline.publishing.prose_math import prose_math_parts
        prose_inline=(atom['kind']=='math' and not numbered_inline
            and atom['id'] not in self.decisions.get('native_math_text',{})
            and atom['id'] not in self.decisions.get('native_math_styles',{})
            and prose_math_parts(content) is not None)
        if prose_inline:
            issue=dict(reason='long_prose_inside_inline_math_requires_source_review',atom=atom['id'])
            if issue not in self.issues:self.issues.append(issue)
        if numbered_inline:
            self.tex_compatibility.append(dict(atom=atom['id'],original=content,rendered=content,
                evidence=['numbered equation in an inline source node rendered in display math; original equation number retained']))
        if atom["kind"] == "math" and not numbered_inline and not prose_inline:
            if atom['id'] in self.numbered_math_stars:
                content = r'{}^{\ast}'
            literal = self.decisions.get('native_math_text', {}).get(atom['id'])
            if literal:
                return self.external_fragment(atom, lo, hi, escape(literal['text']))
            native = self.decisions.get('native_math_styles', {}).get(atom['id'])
            if native:
                content = native['latex']
            style = r'\displaystyle ' if atom['group'] in getattr(self,'fraction_prose_groups',()) else ''
            tex = style + math_tex(content)
            boundary = (r'\nobreak{}' if self.terminal_identifier_pair(atom)
                        or lo == 0 and self.opening_math_pair(atom) else r'\allowbreak{}')
            value = self.external_fragment(atom, lo, hi, "$\\BookInlineMathSetup{" + tex + "}" + tex + "$")
            return "% source-atom: " + atom["id"] + "\n" + boundary + value + "%\n% end-source-atom: " + atom["id"] + "\n"
        if atom["kind"] == "display_math" or numbered_inline or prose_inline:
            tex = math_tex(content)
            from book_pipeline.publishing.prose_math import prose_math_parts
            prose_parts = prose_math_parts(tex)
            tags = formula_tags(tex)
            image_reason = 'multiple equation tags' if len(tags) > 1 else None
            if len(re.findall(r'\\tag\*?\s*\{', tex)) != len(tags):
                image_reason = 'unbalanced equation tag delimiters'
            if image_reason:
                # OCR can mistake a left-hand item label for a second equation
                # number, or duplicate part of the right-hand number. Neither
                # label can safely be discarded without inspecting the source.
                if not atom.get('asset'):
                    import pymupdf
                    box = atom.get('bbox') or atom.get('block_bbox')
                    if (not isinstance(box,(list,tuple)) or len(box)!=4 or
                            not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1):
                        raise ValueError('Formula has ' + image_reason + ' but no source image: ' + atom['id'])
                    path = self.directory/'source_formula_images'/(atom['id']+'.png')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with pymupdf.open(self.index.source['source_pdf']) as source:
                        page = source[atom['page']]
                        clip = pymupdf.Rect(box[0]*page.rect.width,box[1]*page.rect.height,
                                            box[2]*page.rect.width,box[3]*page.rect.height)
                        page.get_pixmap(dpi=220,clip=clip,alpha=False).save(path)
                    atom = {**atom,'asset':str(path)}
                rendered = self.image_tex(atom)
                self.tex_compatibility.append({'atom': atom['id'], 'original': content, 'rendered': rendered,
                    'evidence': [image_reason + ' preserved using the original formula image; no label or mathematical content discarded']})
                return "\n% source-atom: " + atom['id'] + rendered + "% end-source-atom: " + atom['id'] + "\n"
            # Keep the original equation number outside the measured math
            # box. Only oversized expressions are reduced to fit the column.
            if len(tags) <= 1:
                tag = compatible_equation_tag(tags[0]['tex']) if tags else ""
                if tags and tag != tags[0]['tex']:
                    self.tex_compatibility.append(dict(atom=atom['id'], original=tags[0]['tex'], rendered=tag,
                        evidence=['mathematical equation number wrapped in ensuremath; original number preserved']))
                if tags:
                    tex = tex[:tags[0]['start']] + tex[tags[0]['end']:]
                if prose_parts:
                    tex = r'\BookProseMath{' + ''.join(
                        escape(value, latin_quotes=True) if kind == 'text'
                        else r'$\displaystyle ' + value + '$'
                        for kind, value in prose_parts) + '}'
                else:
                    from book_pipeline.publishing.derivation_style import display_derivation_arrays
                    styled, arrays = display_derivation_arrays(tex)
                    if arrays:
                        self.tex_compatibility.append(dict(atom=atom['id'], original=tex, rendered=styled,
                            evidence=['relation-led derivation rows retain display-sized fractions and operators; mathematical tokens and row breaks unchanged']))
                        tex = styled
                    # Horizontal cells are text minipages, outside amsmath's
                    # equation environment. A source-verified numeric label
                    # keeps its reserved width and right edge without \tag.
                    cell_number = (re.fullmatch(r'\\tag\{([0-9]+(?:\.[0-9]+)*)\}', tag)
                                   if display_row and tag and atom['id'] in
                                   getattr(self, 'horizontal_math_cell_ids', ()) else None)
                    if cell_number:
                        tag = r'\hfill\mbox{(' + cell_number[1] + ')}'
                    measured = "\\BookMath[" + ("48pt" if tag else "0pt") + "]{" + tex + "}"
                    if bottom and not display_row:
                        # Measure the alternate baseline, but retain the
                        # centered body box so adjacent prose does not reflow.
                        environment = bottom['environment']
                        lower = r'\BookMath[48pt]{' + tex.replace(
                            r'\begin{' + environment + '}',
                            r'\begin{' + environment + '}[b]', 1) + '}'
                        number = re.fullmatch(r'\\tag\{([0-9]+(?:\.[0-9]+)*)\}', tag)[1]
                        tag = r'\tag*{\BookFinalRowTag{' + measured + '}{' + lower + '}{' + number + '}}'
                        self.tex_compatibility.append(dict(atom=atom['id'], original=content,
                            rendered=measured+tag, evidence=[
                                'exact native numeric tag shares the final aligned relation baseline; centered body dimensions retained'],
                            native_relation_baselines=bottom['native_relation_baselines'],
                            native_tag_baseline=bottom['native_tag_baseline']))
                    tex = measured + tag
            if display_row:
                return "\n% source-atom: " + atom['id'] + "\n" + tex + "\n% end-source-atom: " + atom['id'] + "\n"
            return "\n% source-atom: " + atom["id"] + "\n\\begin{equation*}\n" + tex + "\n\\end{equation*}\n% end-source-atom: " + atom["id"] + "\n"
        if atom["kind"] == "image":
            return self.image_tex(atom)
        if atom["kind"] == "table":
            if atom['id'] in self.decisions.get('table_math', {}) or atom['id'] in self.decisions.get('table_styles', {}):
                from book_pipeline.publishing.reviewed_tables import annotate_table_math
                ranges = sorted([*self.decisions.get('table_math', {}).get(atom['id'], []),
                                 *self.decisions.get('table_styles', {}).get(atom['id'], [])], key=lambda r:r['start'])
                if any(a['end'] > b['start'] for a,b in zip(ranges, ranges[1:])):
                    raise ValueError('Reviewed table annotations overlap')
                content = annotate_table_math(content, ranges)
                for row in ranges:
                    evidence = dict(row, atom=atom['id'], page=atom['page']+1)
                    if evidence not in self.source_order_layout:
                        self.source_order_layout.append(evidence)
            if atom['id'] in self.table_repairs:
                from book_pipeline.publishing.table_repair import expand_template
                converted = expand_template(content, self.table_repairs[atom['id']], in_box)
                self.tex_compatibility.append(dict(atom=atom['id'], original=content, rendered=converted,
                    evidence=['table layout repaired after compiler feedback; every source cell preserved exactly']))
            else:
                converted = table_tex(content, in_box)
            if converted:
                return '\n% source-atom: '+atom['id']+'\n% source-table-in-box: '+str(int(in_box))+'\n'+converted+'\n% end-source-atom: '+atom['id']+'\n'
            if not atom.get("asset"):
                raise ValueError("Complex table has no source image: " + atom["id"])
            self.issues.append({"reason": "complex_table_preserved_as_image", "atom": atom["id"]})
            return self.image_tex(atom)
        raise ValueError("Unsupported atom kind: " + atom["kind"])

    def image_tex(self, atom):
        markers = ''
        if atom['id'] in self.recovered_figures:
            figure = self.recovered_figures[atom['id']]
            for label in figure['labels']:
                name = 'source-' + label
                self.source_anchors[label] = name
                markers += '\\hypertarget{' + name + '}{}'
            atom = {**atom, 'asset': figure['asset'], 'bbox': figure['bbox']}
        width=self.image_width(atom)
        return "\n" + markers + "\\BookImage[" + f"{width:.3f}" + "\\linewidth]{" + self.asset(atom) + "}\n"

    def image_width(self, atom):
        bbox = atom.get("bbox")
        column_width = self.source_column_width(atom['page'])
        return min(1., max(.15, (bbox[2]-bbox[0])/max(.25,column_width))) if bbox else 1.

    def source_column_width(self, page):
        # MinerU coordinates are normalized against the original page. Estimate
        # the original text column from body blocks, then retain image scale.
        body = [a["bbox"] for a in self.index.atoms if a["page"] == page
                and a["kind"] == "text" and a["block_type"] == "text" and a.get("bbox")
                and not a.get('formula_repair')]
        # Formula review regions may contain many prose leaves, all inheriting
        # the same full-page-width crop. That rectangle describes the review
        # window, rather than the printed text column. Require a matching
        # display region and independent body boxes before discarding it.
        regions = {tuple(a['bbox']) for a in self.index.atoms
                   if a['page'] == page and a['kind'] == 'display_math'
                   and a.get('bbox') and a['bbox'][0] == 0 and a['bbox'][2] == 1}
        measured = [b for b in body if tuple(b) not in regions]
        if len({tuple(b) for b in measured}) >= 2:
            body = measured
        return max((b[2] for b in body), default=.88) - min((b[0] for b in body), default=.12)

    def anchor(self, name):
        self.anchors.append(name)
        return "\\BookAnchor{" + name + "}"

    def object_title(self, item):
        end = self.index.position(item['body_start'])
        parts = list(self.index.fragments(item['lo'], end))
        if item['kind'] in COLOR_KINDS:
            # Trim raw text before escaping TeX. Math atoms, paired name marks
            # and source spans remain intact, including punctuation-only atoms.
            for n in range(len(parts) - 1, -1, -1):
                atom, lo, hi = parts[n]
                if atom['kind'] != 'text':
                    break
                text = trim_title_punctuation(atom['content'][lo:hi])
                parts[n] = atom, lo, lo + len(text)
                if text:
                    break
        return ''.join(self.fragment(atom, lo, hi, False) for atom, lo, hi in parts)

    def reviewed_figure_prose_order(self, lo, hi):
        """Prove a reviewed figure precedes separate source prose."""
        from book_pipeline.structure.headings import valid_box
        reviewed = set(self.decisions.get('reviewed_figure_order_pages', []))
        reviewed_cross_page = set(self.decisions.get('reviewed_cross_page_figure_order_pages', []))
        atoms = [a for a, _, _ in self.index.fragments(lo, hi)]
        if (not atoms or len({a['page'] for a in atoms}) != 1
                or atoms[0]['page']+1 not in reviewed
                or not any(a['kind'] == 'image' for a in atoms)
                or any(not valid_box(a.get('bbox')) or a.get('recovery_issue')
                       or a.get('source_panel') for a in atoms)):
            return ''
        stop = bisect_right(self.index.prefix, hi)-1
        if self.index.prefix[stop] != hi:
            return ''
        ignored = [*self.decisions['exclusions']]
        for row in self.source_order_layout:
            if row.get('method') in {'explicit_geometric_side_note', 'native_small_font_side_note'}:
                ignored.extend(dict(lo=a, hi=b) for a,b in row.get('note_ranges', []))
            if row.get('method') in {'native_sentence_across_pages', 'native_sentence_across_figures'}:
                ignored.append(dict(zip(('lo', 'hi'), row['moved_range'])))
        while stop < len(self.index.atoms) and any(
                r['lo'] <= self.index.prefix[stop] and self.index.prefix[stop+1] <= r['hi']
                for r in ignored):
            stop += 1
        if stop >= len(self.index.atoms):
            return ''
        first = self.index.atoms[stop]
        following = [self.index.atoms[n] for n in self.index.groups[first['group']]]
        if not valid_box(first.get('bbox')):
            return ''
        page = atoms[0]['page']
        same_page = (first['page'] == page
                     and 0 <= first['bbox'][1]-max(a['bbox'][3] for a in atoms) <= .15)
        # A full source figure can end a physical page. Drain its float before
        # the next page's prose, rather than waiting for a later heading and
        # stranding that prose on a nearly empty page during the float flush.
        next_page = (first['page'] == page+1
                     and first['page']+1 in reviewed
                     and {page+1, first['page']+1} <= reviewed_cross_page
                     and first['bbox'][1] <= .3
                     and first['bbox'][2]-first['bbox'][0] >= .3
                     and max(a['bbox'][3] for a in atoms) >= .6
                     and all(a['kind'] == 'image' or a['role'] in CAPTION_ROLES
                             for a in atoms)
                     and all(a.get('extraction_method') == 'native'
                             for a in following))
        if (not (same_page or next_page)
                or any(a['page'] != first['page'] or a['kind'] not in {'text', 'math'}
                       or a['role'] not in {'text', 'paragraph'} or a['block_type'] not in {'text', 'paragraph'}
                       or a.get('recovery_issue') or a.get('source_panel')
                       or self.corrections.get(a['id']) or self.refs.get(a['id']) for a in following)):
            return ''
        start = self.index.prefix[stop]
        end = self.index.prefix[max(self.index.groups[first['group']])+1]
        if any(r['lo'] < end and start < r['hi'] for r in [*self.registry, *self.decisions['exclusions']]):
            return ''
        return dict(method=('reviewed_source_figure_before_next_page_prose'
            if next_page else 'reviewed_source_figure_before_prose'),
            lo=lo, hi=hi, following=first['id'], page=first['page']+1,
            **({'source_pages': [page+1, first['page']+1]} if next_page else {}))

    def reviewed_figure_prose_barrier(self, lo, hi):
        """Keep a reviewed figure before the separate prose printed below it."""
        row = self.reviewed_figure_prose_order(lo, hi)
        if not row:
            return ''
        self.source_order_layout.append(row)
        return '\\FloatBarrier\n'

    def figure_display_barrier(self, lo, hi):
        """Keep a source-adjacent display behind its complete figure float."""
        stop = bisect_right(self.index.prefix, hi)-1
        # OCR may serialize the printed header/page number between a complete
        # figure caption and the display immediately below it. Only furniture
        # already excluded by source evidence is transparent to this boundary;
        # arbitrary excluded prose, notes and edited content remain barriers.
        display = stop
        furniture = []
        if 0 < stop < len(self.index.atoms) and self.index.prefix[stop] == hi:
            while display < len(self.index.atoms):
                atom = self.index.atoms[display]
                if (atom['kind'] != 'text' or atom['role'] not in {'header', 'footer', 'page_number'}
                        or atom['page'] != self.index.atoms[stop-1]['page']
                        or self.corrections.get(atom['id']) or self.refs.get(atom['id'])
                        or not any(r['lo'] <= self.index.prefix[display]
                                   and self.index.prefix[display+1] <= r['hi']
                                   for r in self.decisions['exclusions'])):
                    break
                furniture.append(atom['id'])
                display += 1
        if (furniture and display < len(self.index.atoms)
                and self.index.atoms[display]['kind'] == 'display_math'
                and self.index.atoms[display]['page'] == self.index.atoms[stop-1]['page']
                and not self.corrections.get(self.index.atoms[display]['id'])
                and not self.refs.get(self.index.atoms[display]['id'])
                and not self.index.atoms[display].get('recovery_issue')
                and not any(r['lo'] < self.index.prefix[display+1] and hi < r['hi']
                            for r in self.registry)):
            self.source_order_layout.append(dict(method='source_adjacent_figure_before_display',
                lo=lo, hi=hi, following=self.index.atoms[display]['id'],
                excluded_furniture=furniture))
            return '\\FloatBarrier\n'
        if (0 < stop < len(self.index.atoms) and self.index.prefix[stop] == hi
                and self.index.atoms[stop]['kind'] == 'display_math'
                and self.index.atoms[stop-1]['page'] == self.index.atoms[stop]['page']):
            self.source_order_layout.append(dict(method='source_adjacent_figure_before_display',
                lo=lo, hi=hi, following=self.index.atoms[stop]['id']))
            return '\\FloatBarrier\n'
        reviewed = self.reviewed_figure_prose_barrier(lo, hi)
        if reviewed:
            return reviewed
        # A figure-only source page can leave a second float queued while the
        # next page's formula introduction and display are already typeset.
        # Drain the figures before that unit, rather than inserting the last
        # figure between the display and its explanation. Skip only excluded
        # furniture and independently owned margin-note ranges.
        if not 0 < stop < len(self.index.atoms) or self.index.prefix[stop] != hi:
            return ''
        page = self.index.atoms[stop-1]['page']
        ignored = [*self.decisions['exclusions'],
                   *(dict(lo=x, hi=z) for r in self.source_order_layout
                     if r.get('method') in {'explicit_geometric_side_note', 'native_small_font_side_note'}
                     for x,z in r.get('note_ranges', []))]
        n = stop
        while n < len(self.index.atoms) and any(
                r['lo'] <= self.index.prefix[n] and self.index.prefix[n+1] <= r['hi']
                for r in ignored):
            n += 1
        if n >= len(self.index.atoms):
            return ''
        first = self.index.atoms[n]
        if first['page'] != page+1 or not first.get('bbox') or first['bbox'][1] > .3:
            return ''
        start, parts = n, []
        while n < len(self.index.atoms) and self.index.atoms[n]['group'] == first['group']:
            atom = self.index.atoms[n]
            if (atom['kind'] not in {'text', 'math'} or atom['role'] not in {'text', 'paragraph'}
                    or atom['block_type'] not in {'text', 'paragraph'} or atom['page'] != page+1
                    or atom.get('recovery_issue') or atom.get('source_panel')):
                return ''
            parts.append(atom['content'] if atom['kind'] == 'text' else '')
            n += 1
        end = self.index.prefix[n]
        intro_end = n
        # A separately owned marginal reference can be serialized between the
        # introduction and its display. Only proven note/furniture ranges may
        # be skipped; unknown text must still block the float barrier.
        while n < len(self.index.atoms) and any(
                r['lo'] <= self.index.prefix[n] and self.index.prefix[n+1] <= r['hi']
                for r in ignored):
            n += 1
        if (not ''.join(parts).rstrip().endswith((':', '：')) or n >= len(self.index.atoms)
                or self.index.atoms[n]['kind'] != 'display_math'
                or self.index.atoms[n]['page'] != page+1
                or any(r['lo'] < end and self.index.prefix[start] < r['hi']
                       for r in [*self.registry, *self.decisions['exclusions']])
                or any(self.corrections.get(a['id']) or self.refs.get(a['id'])
                       for a in [*self.index.atoms[start:intro_end], self.index.atoms[n]])):
            return ''
        self.source_order_layout.append(dict(method='source_figure_before_formula_introduction',
            lo=lo, hi=hi, introduction=first['id'], following=self.index.atoms[n]['id'],
            source_pages=[page+1, page+2]))
        return '\\FloatBarrier\n'

    def wrapped_figure_tex(self, row, heading=''):
        if row['method'] == 'native_table_with_following_caption':
            table = ''.join(self.fragment(a,l,h,False)
                            for a,l,h in self.index.fragments(*row['table_range']))
            caption = self.caption_tex(list(self.index.fragments(*row['caption_range'])))
            return ('\n\\par\\FloatBarrier\n\\noindent\\begin{minipage}{\\linewidth}\n'+
                    table+'\n\\par\\nobreak\\vskip4pt\n\\BookCaption{'+caption+
                    '}\n\\end{minipage}\\par\\addvspace{10pt}\n')
        if row['method']=='explicit_algorithm_source_lines':
            from book_pipeline.publishing.algorithm_lines import algorithm_heading_keep_lines
            fragments=list(self.index.fragments(row['lo'],row['hi']))
            protected=algorithm_heading_keep_lines([a for a,_,_ in fragments])
            parts=[];line_number=0

            def source_break(match):
                nonlocal line_number
                keep=line_number in protected
                line_number+=1
                return ('\n\\par'+('\\nobreak' if keep else '')+'\\noindent{}'+
                    ('\\hspace*{'+f'{len(match[1].expandtabs(4))*.45:g}'+'em}' if match[1] else ''))

            for atom,lo,hi in fragments:
                value=self.fragment(atom,lo,hi,True)
                if atom['kind']=='text':
                    # Inline math fragments own TeX comment newlines. Only
                    # source text newlines and indentation become code lines.
                    value=re.sub(r'\n([ \t]*)',source_break,value)
                parts.append(value)
            return ('\n\\begin{BookSourcePanel}[fontupper=\\small]{}{black}\n'
                    '\\raggedright\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{2pt}\\noindent\n'+
                    ''.join(parts)+'\n\\par\\end{BookSourcePanel}\n')
        if row['method']=='native_code_side_caption':
            atom=self.index.atoms[self.index.ids[row['code']]]
            layout=self.native_code[atom['id']]
            rgb=','.join(f'{c:g}' for c in layout['panel'].get('background_color',[.95,.95,.95]))
            panel=('\\definecolor{BookNativeCodeBack}{rgb}{'+rgb+'}\n'+
                '\\begin{BookSourcePanel}[colback=BookNativeCodeBack,boxrule=0pt]{}{black}\n'+
                self.source_marker(atom)+self.content_fragment(atom,0,atom['length'],True)+
                '\\end{BookSourcePanel}\n')
            caption=''.join(self.source_marker(a)+self.content_fragment(a,l,h,False)
                for a,l,h in self.index.fragments(*row['caption_range']))
            return ('\n\\begin{BookSideBySide}{'+f"{row['widths'][0]:.5f}"+'}{'+
                f"{row['widths'][1]:.5f}"+'}{1}\n'+panel+
                '\\BookSideSwitch\n\\footnotesize\\raggedright\\BookCaptionParagraph{'+caption+'}\n'+
                '\\end{BookSideBySide}\n')
        """Ship the source figure beside one rejoined, immutable paragraph."""
        if row['method']=='native_marginal_figure':
            paragraphs=[''.join(self.bold_fragment(a,l,h)
                for a,l,h in self.index.fragments(*bounds)) for bounds in row['main_ranges']]
            image=self.index.atoms[self.index.ids[row['image']]]
            if image['id'] in self.recovered_figures:
                image={**image,**self.recovered_figures[image['id']]}
            picture=''.join(self.anchor(t) for t in row['targets'])+self.source_marker(image)
            picture+='\\BookImage['+f"{row['image_width_fraction']:.5f}"+'\\linewidth]{'+self.asset(image)+'}\n'
            caption=self.caption_tex(list(self.index.fragments(*row['caption_range'])))
            return ('\n\\begingroup\\renewcommand{\\BookSideGap}{2pt}\n\\begin{BookSideBySide}{'+f"{row['widths'][0]:.5f}"+'}{'+
                f"{row['widths'][1]:.5f}"+'}{'+('1' if row['main_left'] else '0')+'}\n'+paragraphs[0]+
                '\n\\BookSideSwitch\n'+picture+'\\footnotesize\\BookCaptionParagraph{'+caption+'}\n'
                '\\end{BookSideBySide}\n\\endgroup\n'+'\n\\par\n'.join(paragraphs[1:])+'\n\\par\n')
        if row['method']=='native_ruled_table':
            caption=('\\BookCaption{'+self.caption_tex(list(self.index.fragments(*row['caption_range'])))+'}\n'
                     if row.get('caption_range') else '')
            rows=[]
            for cells in row['cells']:
                rows.append(' & '.join('\\leavevmode '+''.join(self.fragment(a,l,h,False)
                    for a,l,h in self.index.fragments(*cell)) for cell in cells)+r' \\')
            spacing=2*(len(row['cells'][0])-1)
            columns='@{}'+''.join(r'>{\raggedright\arraybackslash}p{'+f'{w:.5f}'+
                r'\dimexpr\linewidth-'+str(spacing)+r'\tabcolsep\relax}' for w in row['column_widths'])+'@{}'
            size=self.typography['body_size']*row.get('body_font_ratio',1)
            setup='\\linespread{1}\\fontsize{'+f'{size:g}'+'pt}{'+f'{size*1.35:g}'+r'pt}\selectfont\renewcommand{\arraystretch}{1.15}'+'\n'
            return ('\n\\par\\begin{samepage}\n'+setup+caption+
                r'\noindent\begin{tabular}{'+columns+'}\n\\toprule\n'+
                rows[0]+'\n\\midrule\n'+'\n'.join(rows[1:])+'\n\\bottomrule\n\\end{tabular}\n\\end{samepage}\n')
        if row['method'] in {'native_marginal_glossary','native_small_font_side_note','explicit_geometric_side_note'}:
            list_style = None
            if (not any(row.get(key) for key in ('table','prose_prefix_range'))
                    and (not row.get('prose_continuation_range')
                         or row.get('source_hanging_bullet'))):
                # A proved continuation still belongs to this complete
                # source list item. Wrap the combined paragraph so its
                # marker and hanging indent survive inside the note box.
                bounds = row.get('main_ranges', [row['main_range']])
                if len(bounds) == 1:
                    if self.source_list_styles is None:
                        from book_pipeline.publishing.list_layout import list_paragraphs
                        self.source_list_styles = list_paragraphs(self.index)
                    first, start, _ = next(self.index.fragments(*bounds[0]))
                    candidate = self.source_list_styles.get(first['group'])
                    if (candidate and not candidate['continuation'] and start == 0
                            and list(bounds[0]) == [candidate['lo'], candidate['hi']]):
                        prefix = re.match(r'^\s*'+re.escape(candidate['label'])+
                                          r'(?:\s+|(?=[\u3400-\u9fff]))', first['content'])
                        edits = [*self.refs[first['id']], *self.corrections[first['id']]]
                        if prefix and not any(e['start_offset'] < prefix.end() for e in edits):
                            self.list_prefixes[first['id']] = prefix.end()
                            list_style = candidate
            main=(self.wrapped_figure_tex(row['table']) if row.get('table') else
                  '\n'.join(''.join(self.bold_fragment(a,l,h)
                      for a,l,h in self.index.fragments(*bounds))
                      for bounds in row.get('main_ranges', [row['main_range']])))
            if row.get('prose_prefix_range'):
                prefix, previous_group = '', None
                for a,l,h in self.index.fragments(*row['prose_prefix_range']):
                    if prefix and a['group'] != previous_group and not prefix.endswith('\n'):
                        prefix += '\n'
                    prefix += self.bold_fragment(a,l,h)
                    previous_group = a['group']
                main = prefix + ('' if prefix.endswith('\n') else '\n') + main
            if row.get('prose_continuation_range'):
                main += ('' if main.endswith('\n') else '\n') + ''.join(self.bold_fragment(a,l,h)
                    for a,l,h in self.index.fragments(*row['prose_continuation_range']))
            if list_style:
                label_end = len(first['content'][:prefix.end()].rstrip())
                label = self.source_text_fragment(first, label_end-len(list_style['label']), label_end)
                main = ('\\BookListBegin{'+str(list_style['indent_em'])+'}{'+label+'}\n'
                        + main + '\\BookListEnd{}\n')
                self.source_order_layout.append(dict(method='source_list_inside_side_note',
                    group=first['group'], lo=list_style['lo'], hi=list_style['hi']))
            notes=[]
            for bounds,color in zip(row['note_ranges'],row['note_colors']):
                # Math fragments contain TeX comments and must retain their
                # newlines. Only source prose line endings are side-note breaks.
                pieces=[]
                previous_group=None
                for a,l,h in self.index.fragments(*bounds):
                    if previous_group is not None and a['group'] != previous_group:
                        pieces.append(r'\\ ')
                    pieces.append(re.sub(r'\n[ \t]*\n(?:[ \t]*\n)*',
                    lambda _: r'\par\smallskip\noindent ', self.caption_tex([(a,l,h)])).replace('\n',r'\\ ')
                    if a['kind']=='text' else self.fragment(a,l,h,False))
                    previous_group=a['group']
                text=''.join(pieces)
                if color is not None:
                    text='{\\color[rgb]{'+','.join(f'{c:g}' for c in color)+'}'+text+'}'
                notes.append(text)
            note_top=('\\vspace*{'+f"{row['note_top_fraction']:.5f}"+
                '\\dimexpr\\ht\\BookSideFirst+\\dp\\BookSideFirst\\relax}\n'
                if row.get('note_top_fraction') else '')
            compact=row['method']=='native_small_font_side_note'
            following=''
            if row.get('following_alignment'):
                alignment = row['following_alignment']
                cells=[]
                for a,l,h in self.index.fragments(*row['following_range']):
                    cell=alignment['alignment_rows'][a['id']]
                    cells.append(self.source_marker(a)+'\n% source-atom: '+a['id']+'\n'+
                        math_tex(cell['body'])+compatible_equation_tag(cell['tag'])+
                        '\n% end-source-atom: '+a['id']+'\n')
                following='\n\\begin{align*}\n'+'\\\\\n'.join(cells)+'\\end{align*}\n'
            elif row.get('following_range'):
                following=''.join(self.fragment(a,l,h,False)
                    for a,l,h in self.index.fragments(*row['following_range']))
            if following and row.get('display_reference_evidence'):
                # This extra reference sits beside the formula itself. Keep
                # that formula in the measured main column, so the complete
                # pair supplies its vertical offset and shared pagination.
                main += following
                following = ''
            if row.get('note_top_fractions'):
                note_body = '\\BookSideNoteUsed=0pt\n'+''.join(
                    '\\BookPositionedSideNote{'+f'{fraction:.5f}'+'}{'+note+'}\n'
                    for fraction,note in zip(row['note_top_fractions'],notes))
            else:
                note_body = note_top+'\\par\\smallskip\\noindent '.join(notes)
            return (('\n\\begingroup\\renewcommand{\\BookSideGap}{2pt}\n' if compact else '')+
                '\n\\begin{BookSideBySide}'+('[{'+heading+'}]' if heading else '')+'{'+f"{row['widths'][0]:.5f}"+'}{'+
                f"{row['widths'][1]:.5f}"+'}{'+('1' if row['main_left'] else '0')+'}'+
                ('[{'+following+'}]' if following else '')+'\n'+main+
                '\n\\BookSideSwitch\n\\scriptsize\\raggedright\\setlength{\\parindent}{0pt}\n'+
                note_body+'\n\\end{BookSideBySide}\n'+
                ('\\endgroup\n' if compact else ''))
        if row['method']=='native_lateral_caption':
            image=self.index.atoms[self.index.ids[row['image']]]
            if image['id'] in self.recovered_figures:
                image={**image,**self.recovered_figures[image['id']]}
            picture=''.join(self.anchor(t) for t in row['targets'])+self.source_marker(image)
            picture+='\\BookImage[1\\linewidth]{'+self.asset(image)+'}\n'
            if row.get('image_note_range'):
                note=self.caption_tex(list(self.index.fragments(*row['image_note_range'])))
                picture+='\\BookCaptionParagraph{'+note+'}\n'
            caption=self.caption_tex(list(self.index.fragments(*row['caption_range'])))
            before,after='',''
            if self.config.get('float_assets'):
                # This complete image/caption pair owns one float, just like
                # a vertically stacked source figure. A fixed minipage after
                # deferred floats otherwise reserves space before those floats
                # are scheduled and can intrude into the footer.
                before='\\begin{figure}[htp]\n\\centering\n'
                after='\\end{figure}\n'+self.figure_display_barrier(row['lo'],row['hi'])
                self.source_order_layout.append(dict(method='deferred_lateral_figure_float',
                    lo=row['lo'],hi=row['hi'],page=row['page']))
            return ('\n'+before+'\\begin{BookSideBySide}{'+f"{row['widths'][0]:.5f}"+'}{'+
                f"{row['widths'][1]:.5f}"+'}{'+('1' if row['image_left'] else '0')+'}\n'+
                picture+'\n\\BookSideSwitch\n\\BookCaptionParagraph{'+caption+'}\n'
                '\\end{BookSideBySide}\n'+after)
        main = []
        for lo, hi in row['main_ranges']:
            main.append(''.join(self.bold_fragment(a,l,h)
                                for a,l,h in self.index.fragments(lo,hi)).strip())
        if row.get('note_range'):
            rgb = ','.join(f'{c:g}' for c in row['color'])
            aside = ('\\definecolor{BookMixedNoteBack}{rgb}{'+rgb+'}\n'
                     '\\begin{BookSourcePanel}[unbreakable,colback=BookMixedNoteBack,'
                     'colframe=BookMixedNoteBack,boxrule=0pt,before skip=0pt,after skip=0pt,'
                     'left=6pt,right=6pt,top=6pt,bottom=6pt]{}{BookMixedNoteBack}\n')
            aside += ''.join(self.fragment(a,l,h,False) for a,l,h in self.index.fragments(*row['note_range']))
            aside += '\n\\end{BookSourcePanel}\n'
        else:
            image = self.index.atoms[self.index.ids[row['image']]]
            aside = ''.join(self.anchor(t) for t in row['targets']) + self.source_marker(image)
            aside += '\\BookImage[1\\linewidth]{' + self.asset(image) + '}\n'
            caption = ''.join(self.fragment(a,l,h,False)
                              for a,l,h in self.index.fragments(*row['image_range']) if a['id'] != image['id'])
            if caption.strip(): aside += '\\BookCaption{' + caption + '}\n'
        return ('\n\\begin{BookWrappedPair}{' + f"{row['note_width']:.5f}" + '}{' +
                f"{row['gutter']:.5f}" + '}{' + ('1' if row['note_left'] else '0') + '}{1}\n' +
                '\n'.join(main) + '\n\\BookWrapSwitch\n' + aside + '\n\\end{BookWrappedPair}\n')

    def caption_tex(self, parts, in_box=False, *, image_row_caption=False):
        from book_pipeline.publishing.caption_layout import caption_separator
        chunks = []
        for n, (atom, lo, hi) in enumerate(parts):
            separator = caption_separator(parts[n-1][0], atom) if n and lo == 0 else ''
            titles = [r['unbroken_title'] for r in self.decisions.get('reviewed_side_note_owners', [])
                      if r['note_group'] == atom['group'] and 'unbroken_title' in r]
            if titles:
                # This exact title is recorded in the source-bound ownership
                # review. Do not infer word boundaries from translated prose.
                if (len(titles) != 1 or not isinstance(titles[0], str)
                        or not re.fullmatch(r'[\u3400-\u9fff]{2,6}', titles[0])
                        or atom['kind'] != 'text' or atom['role'] != 'aside_text'
                        or not atom['content'].endswith(' '+titles[0])):
                    raise ValueError('Invalid reviewed marginal title: ' + atom['id'])
                cut = atom['length']-len(titles[0])
                if lo <= cut < hi and hi == atom['length']:
                    value = (self.fragment(atom, lo, cut, in_box, image_row_caption=image_row_caption) + r'\mbox{' +
                             self.fragment(atom, cut, hi, in_box, image_row_caption=image_row_caption) + '}')
                else:
                    value = self.fragment(atom, lo, hi, in_box, image_row_caption=image_row_caption)
            else:
                value = self.fragment(atom, lo, hi, in_box, image_row_caption=image_row_caption)
            chunks.append(separator + value)
        return ''.join(chunks)

    def observed_captions_tex(self, captions):
        # Each detected line remains a paragraph; source anchors and reviewed
        # typography still pass through the normal fragment renderer.
        return ''.join('\n\\BookCaption{' + self.fragment(a, 0, a['length'], False) + '}\n'
                       for a in captions)

    def render(self):
        from book_pipeline.publishing.text_corrections import function_prefix_layout_edits
        # Removing a reviewed duplicate letter changes neither native baselines
        # nor paragraph ownership. Preserve proven paragraph/note relationships;
        # ordinary edits still prevent geometric inference.
        prose_changed = ({c['atom'] for c in self.decisions['corrections']}
                         - function_prefix_layout_edits(self.index,self.decisions['corrections']))
        from book_pipeline.publishing.native_body_styles import native_minor_headings
        minor_headings=native_minor_headings(self.index,self.registry,
            {c['atom'] for c in self.decisions['corrections']})
        total = self.index.prefix[-1]
        index_atoms = [n for n,a in enumerate(self.index.atoms) if a.get('source_index')]
        index_start = self.index.prefix[index_atoms[0]] if index_atoms else None
        index_end = self.index.prefix[index_atoms[-1]+1] if index_atoms else None
        index_keep = {self.index.atoms[a]['id'] for a,b in zip(index_atoms,index_atoms[1:])
                      if self.index.atoms[b]['source_index']['depth'] > self.index.atoms[a]['source_index']['depth']}
        positions = {0, total, *self.index.prefix}
        questions, answers = [], []
        for item in self.registry:
            if item['kind'] != 'example':
                continue
            for field, spans in (('question_ranges', questions), ('answer_ranges', answers)):
                for r in item.get(field, []):
                    a, z = max(item['lo'], r['lo']), min(item['hi'], r['hi'])
                    if a < z:
                        spans.append((a, z)); positions.update((a, z))
        for lo,hi in self.bold_spans:positions.update((lo,hi))
        starts, ends, anchored, skipped = defaultdict(list), defaultdict(list), defaultdict(list), []
        note_insertions = defaultdict(list)
        from book_pipeline.publishing.native_tables import native_ruled_tables, native_table_captions
        from book_pipeline.publishing.native_lateral import native_side_notes
        native_tables=native_ruled_tables(self.index,self.registry,self.decisions['exclusions'])
        native_tables.extend(native_table_captions(self.index,self.registry,
            [*self.decisions['exclusions'],*native_tables],
            {c['atom'] for c in self.decisions['corrections']}))
        from book_pipeline.publishing.side_notes import explicit_side_note_rows
        # Reserve proven complete paragraphs before the older adjacent-note
        # path can claim just their first fragment. Ordinary notes retain the
        # established native/table handling below.
        explicit_candidates=explicit_side_note_rows(self.index,self.registry,
            [*self.decisions['exclusions'],*native_tables,*self.page_footnotes],
            prose_changed,
            reviewed_prose_pages=self.decisions.get('reviewed_prose_pages', []),
            reviewed_owners=self.decisions.get('reviewed_side_note_owners', []))
        # Captured run-in labels leave the ordinary flow before its title
        # styling pass. Preserve their independently proved prefix emphasis.
        self.bold_spans.extend((label['lo'],label['mid']) for row in explicit_candidates
                               for label in row.get('run_in_labels', []))
        fragmented_notes=[r for r in explicit_candidates if r.get('prose_joins')]
        reserved_notes=[dict(lo=lo,hi=hi) for r in fragmented_notes
                        for lo,hi in r['note_ranges']]
        native_notes,relocated_notes=native_side_notes(self.index,native_tables,self.registry,
            [*self.decisions['exclusions'],*fragmented_notes,*reserved_notes],self.page_footnotes,
            {c['atom'] for c in self.decisions['corrections']})
        self.page_footnotes=[n for n in self.page_footnotes if n['id'] not in relocated_notes]
        native_tables=[r for r in native_tables if not any(n.get('table') is r for n in native_notes)]
        explicit_notes=[r for r in explicit_candidates
            if not any(a < other['hi'] and other['lo'] < z
                       for a,z in [r['main_range'],*r['note_ranges']]
                       for other in native_notes)]
        for row in explicit_notes:
            skipped.extend((lo,hi,'explicit_aside_rendered_beside_owner') for lo,hi in row['note_ranges'])
            for lo,hi in row['note_ranges']:
                positions.update((lo,hi))
        from book_pipeline.publishing.native_lateral import marginal_figures
        native_figures=marginal_figures(self.index,self.registry,
            [*self.decisions['exclusions'],*native_tables,*native_notes,*explicit_notes,*self.page_footnotes],
            {c['atom'] for c in self.decisions['corrections']},
            image_boxes={a:r['bbox'] for a,r in self.recovered_figures.items()})
        skipped.extend((r['lo'],r['hi'],'native_table_or_note_unit')
                       for r in [*native_tables,*native_notes,*explicit_notes,*native_figures])
        for note in self.page_footnotes:
            positions.update((note['lo'], note['hi'], note['insert_after']))
            skipped.append((note['lo'], note['hi'], 'page_footnote_rendered_separately'))
            note_insertions[note['insert_after']].append(note)
        associated_captions={}
        caption_rows=[]
        relocated_labels=defaultdict(list)
        for row in self.margin_assets:
            for member in ('label','image'):
                n = self.index.ids[row[member]]
                skipped.append((*self.index.prefix[n:n+2], 'margin_asset_moved_to_reference'))
        if self.config.get('float_assets'):
            from book_pipeline.publishing.figure_captions import (split_caption_rows,
                preceding_native_caption_rows, following_native_caption_rows)
            caption_rows = split_caption_rows(self.index, self.registry, self.decisions['exclusions'],
                {a for a in self.corrections if self.corrections[a]} | {a for a in self.refs if self.refs[a]})
            caption_rows.extend(preceding_native_caption_rows(self.index, self.registry,
                self.decisions['exclusions'],
                {a for a in self.corrections if self.corrections[a]} | {a for a in self.refs if self.refs[a]},
                pages=self.decisions.get('reviewed_figure_order_pages', [])))
            caption_rows.extend(following_native_caption_rows(self.index, self.registry,
                self.decisions['exclusions'],
                {a for a in self.corrections if self.corrections[a]} | {a for a in self.refs if self.refs[a]},
                pages=self.decisions.get('reviewed_figure_order_pages', [])))
            for row in caption_rows:
                if any(r['lo']<=row['lo'] and row['hi']<=r['hi'] for r in native_figures):continue
                skipped.append((row['lo'],row['hi'],'caption_moved_with_asset'))
                associated_captions[self.index.prefix[self.index.ids[row['image']]]] = (row['lo'],row['hi'],'figure')
            self.source_order_layout.extend(caption_rows)
        for o in self.registry:
            anchored[o["lo"]].append(o)
            positions.add(o["lo"])
            if (self.config.get('float_assets') and o.get('caption_span') and o['kind'] in {'figure','table'}
                    and not any(r['lo']<=o['lo']<o['hi']<=r['hi'] for r in native_figures)):
                a,b=o['caption_span'];positions.update((a,b))
                skipped.append((a,b,'caption_moved_with_asset'))
                associated_captions[o['lo']]=(a,b,o['kind'])
            if o.get('associated_math') and o.get('anchor_only'):
                atom=self.index.atoms[self.index.ids[o['associated_math']]]
                target=self.index.prefix[self.index.ids[atom['id']]]
                if atom['kind']!='display_math' or target>=o['lo']:
                    raise ValueError('Reordered label must follow its associated source formula')
                relocated_labels[target].append(o)
                skipped.append((o['lo'],o['hi'],'numbered_label_moved_before_formula'))
                positions.add(o['hi'])
                self.source_order_layout.append({'label_start':o['start'],'formula':atom['id'],
                                                 'method':'same_line_numbered_label_before_formula',
                                                 'evidence':o['boundary_evidence']})
            if o["kind"] in ("equation", "formula", "figure", "table") or o.get("anchor_only"):
                continue
            positions.add(o["hi"])
            starts[o["lo"]].append(o)
            ends[o["hi"]].append(o)
            if o["kind"] in HEADINGS:
                skipped.append((o["lo"], o["hi"], "heading_transformed"))
            elif o.get("body_start"):
                body = self.index.position(o["body_start"])
                if body > o["lo"]:
                    positions.add(body)
                    skipped.append((o["lo"], body, "object_title_transformed"))
        for e in self.decisions["exclusions"]:
            positions.update((e["lo"], e["hi"]))
            skipped.append((e["lo"], e["hi"], "excluded_" + e["reason"]))
        from book_pipeline.publishing.mixed_notes import mixed_note_rows
        from book_pipeline.publishing.native_lateral import marginal_references,side_caption_rows,marginal_glossaries
        glossaries=marginal_glossaries(self.index,self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped],{c['atom'] for c in self.decisions['corrections']})
        marginal_rows=marginal_references(self.index,self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped]+glossaries,{c['atom'] for c in self.decisions['corrections']})
        marginal_ends=defaultdict(list)
        for row in marginal_rows:
            marginal_ends[row['attach_after']].append(row)
            skipped.append((row['lo'],row['hi'],'native_marginal_reference'))
        self.source_order_layout.extend(marginal_rows)
        mixed_notes = mixed_note_rows(self.index, self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped] + self.side_note_rows,
            {c['atom'] for c in self.decisions['corrections']} | set(self.refs), self.directory)
        from book_pipeline.publishing.wrapped_prose import wrapped_prose
        wrap_joins, wrap_figures = wrapped_prose(self.index, self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped] + self.page_footnotes + mixed_notes,
            {c['atom'] for c in self.decisions['corrections']}, self.side_note_rows)
        wrap_figures.extend(mixed_notes)
        wrap_figures.extend(glossaries)
        wrap_figures.extend(native_tables)
        wrap_figures.extend(native_notes)
        wrap_figures.extend(explicit_notes)
        wrap_figures.extend(native_figures)
        wrap_figures.extend(self.native_code_rows)
        from book_pipeline.publishing.algorithm_lines import algorithm_line_rows
        wrap_figures.extend(algorithm_line_rows(self.index,self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped]+wrap_figures,
            {c['atom'] for c in self.decisions['corrections']},self.native_code))
        wrap_figures.extend(side_caption_rows(self.index,self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped]+wrap_figures+
            [dict(lo=min(self.index.prefix[self.index.ids[v]] for v in r['members']),
                  hi=max(self.index.prefix[self.index.ids[v]+1] for v in r['members']))
             for r in self.image_rows.values() if r.get('lateral_caption')],
            {c['atom'] for c in self.decisions['corrections']},
            image_boxes={a:r['bbox'] for a,r in self.recovered_figures.items()},
            pages=self.decisions.get('reviewed_figure_order_pages', [])))
        from book_pipeline.publishing.side_notes import include_following_display
        from book_pipeline.publishing.native_margin_notes import observed_note_colors
        wrap_figures = observed_note_colors(self.index, wrap_figures)
        wrap_figures = include_following_display(self.index, wrap_figures,
            [*self.registry, *[dict(lo=a,hi=b) for a,b,_ in skipped]],
            {c['atom'] for c in self.decisions['corrections']} | set(self.formula_repairs))
        wrap_joins.extend(j for row in explicit_notes for j in row.get('prose_joins', []))
        from book_pipeline.publishing.native_prose import fragmented_native_prose
        wrap_joins.extend(fragmented_native_prose(self.index, self.registry,
            [dict(lo=a, hi=b) for a,b,_ in skipped] + wrap_figures + self.side_note_rows,
            prose_changed,
            reviewed_pages=self.decisions.get('reviewed_prose_pages', [])))
        from book_pipeline.structure.run_in_titles import run_in_title_rows
        run_in_titles = run_in_title_rows(self.index,
            [*self.registry, *[dict(lo=a,hi=b) for a,b,_ in skipped], *wrap_figures, *self.side_note_rows],
            {c['atom'] for c in self.decisions['corrections']},
            reviewed_prose_pages=self.decisions.get('reviewed_prose_prefix_pages', []))
        # A reviewed split prefix can retain an ordinary text role. Its live
        # bold glyphs justify only the label interval, independently of the
        # title-role fallback used by older source blocks.
        self.bold_spans.extend((r['lo'],r['mid']) for r in run_in_titles)
        for row in run_in_titles:
            positions.update((row['lo'],row['mid']))
        run_in_groups = {r['group'] for r in run_in_titles}
        mixed_run_in_groups = {r['group'] for r in self.source_order_layout
                               if r.get('method')=='native_mixed_run_in_label'}
        run_in_groups.update(mixed_run_in_groups)
        wrap_joins.extend(run_in_titles)
        wrap_joins.extend(dict(r,method='native_mixed_run_in_continuation') for r in self.source_order_layout
                          if r.get('method')=='native_mixed_run_in_label' and r.get('left') and r.get('right'))
        for row in wrap_joins:
            self.join_pairs.add((row['left'],row['right']))
            self.join_left.add(row['left']); self.join_right.add(row['right'])
        wrapped_starts = {row['lo']:row for row in wrap_figures}
        for row in wrap_figures:
            skipped.append((row['lo'],row['hi'],'source_wrap_rendered_as_unit'))
        self.source_order_layout.extend([*wrap_joins,*wrap_figures])
        from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
        cross_figure_rows = cross_figure_prose(self.index, self.registry,
            self.decisions['exclusions'],
            [dict(lo=a, hi=b) for a,b,_ in skipped] + wrap_figures + self.side_note_rows,
            self.page_footnotes, prose_changed,
            pages=self.decisions.get('reviewed_cross_figure_pages', []),
            ocr_pages=self.decisions.get('reviewed_cross_figure_ocr_pages', []),
            prose_joins=wrap_joins,
            owned_notes=wrap_figures, image_rows=[*self.image_rows.values(),
                *(dict(members=[r['image'], *r['caption_atoms']]) for r in wrap_figures
                  if r.get('caption_recovery') == 'reviewed_live_bold_lateral_label'),
                *(dict(members=[a, *f['labels']]) for a,f in self.recovered_figures.items()
                  if f.get('method') == 'reviewed_embedded_image_label_translations_v1'),
                *(dict(members=[a['id'] for a,_,_ in self.index.fragments(r['lo'],r['hi'])])
                  for r in caption_rows if r.get('method') == 'reviewed_native_caption_after_image')])
        from book_pipeline.publishing.formula_flow import continued_formula_flow_rows, captured_continued_formula_rows
        captured_flows = captured_continued_formula_rows(self.index, cross_figure_rows, wrap_figures,
            self.registry, self.decisions['exclusions'],
            [dict(lo=a,hi=b) for a,b,_ in skipped]+wrap_figures+self.side_note_rows+
            [dict(lo=n['reference']['lo'],hi=n['reference']['hi']) for n in self.page_footnotes if n.get('reference')],
            prose_changed | set(self.refs), pages=self.decisions.get('reviewed_captured_continuation_display_pages', []))
        captured_joins = {tuple(r['continuation_join']) for r in captured_flows}
        cross_figure_rows = [r for r in cross_figure_rows if (r['left'],r['right']) not in captured_joins]
        for row in captured_flows:
            owner = next(r for r in wrap_figures if r.get('main_range') == row['owner_range'])
            wrapped_starts.pop(owner['lo'])
            wrapped_starts[row['render_at']] = owner
            owner['render_at'] = row['render_at']
            owner['render_after_figures'] = True
            owner['prose_continuation_range'] = row['moved_range']
            owner['following_range'] = row['following_range']
            a,b = row['source_boxes']
            if owner.get('note_top_fractions'):
                ratio = (a[3]-a[1])/(a[3]-a[1]+b[3]-b[1])
                owner['note_top_fractions'] = [f*ratio for f in owner['note_top_fractions']]
            skipped.append((row['moved_range'][0],row['following_range'][1],
                            'native_continuation_and_display_rendered_with_margin_owner'))
            self.join_pairs.add(tuple(row['continuation_join']))
            self.join_left.add(row['continuation_join'][0]);self.join_right.add(row['continuation_join'][1])
        self.source_order_layout.extend(captured_flows)
        continued_flows = continued_formula_flow_rows(self.index, cross_figure_rows,
            self.registry, self.decisions['exclusions'],
            [dict(lo=a, hi=b) for a,b,_ in skipped] + wrap_figures + self.side_note_rows +
            [dict(lo=n['reference']['lo'],hi=n['reference']['hi']) for n in self.page_footnotes if n.get('reference')],
            {c['atom'] for c in self.decisions['corrections']} | set(self.refs),
            pages=self.decisions.get('reviewed_formula_flow_pages', []))
        flow_joins = {tuple(r['continuation_join']) for r in continued_flows}
        cross_figure_rows = [r for r in cross_figure_rows
                            if (r['left'], r['right']) not in flow_joins]
        for row in cross_figure_rows:
            # The callout will be emitted in moved prose. Remove its ordinary
            # source-position insertion and emit the complete note at that
            # same inline position during continuation rendering below.
            carried = set(row.get('moved_footnote_ids', []))
            if carried:
                row['moved_footnote_insertions'] = []
                for position, notes in list(note_insertions.items()):
                    moving = [n for n in notes if n['id'] in carried]
                    row['moved_footnote_insertions'].extend(
                        dict(position=position, note_id=n['id']) for n in moving)
                    note_insertions[position] = [n for n in notes if n['id'] not in carried]
                if {n['note_id'] for n in row['moved_footnote_insertions']} != carried:
                    raise ValueError('A moved callout has no complete page-note insertion')
            if row.get('side_note_owner_range'):
                owner = next(r for r in wrap_figures if r.get('main_range') == row['side_note_owner_range'])
                owner['prose_continuation_range'] = row['moved_range']
                if row.get('source_hanging_bullet'):
                    owner['source_hanging_bullet'] = row['source_hanging_bullet']
            if row.get('continuation_note_owner_range'):
                owner = next(r for r in wrap_figures if r.get('main_range') == row['continuation_note_owner_range'])
                lo,hi = row['prefix_range']
                # Include already-proven, adjacent fragments of the same
                # paragraph, so the new note box cannot introduce a fresh
                # break halfway through its prefix.
                while True:
                    first = self.index.atoms[self.index.ids[self.index.address(lo)['atom']]]
                    joins = [j for j in wrap_joins if j['right'] == first['id']
                             and j.get('method') == 'native_fragmented_prose_continuation']
                    if len(joins) != 1: break
                    prior = self.index.atoms[self.index.ids[joins[0]['left']]]
                    bounds = [self.index.prefix[n] for n in self.index.groups[prior['group']]]
                    start = min(bounds)
                    end = self.index.prefix[max(self.index.groups[prior['group']])+1]
                    if (end != lo or any(r['lo'] < hi and start < r['hi'] for r in wrap_figures)):
                        break
                    lo = start
                owner['prose_prefix_range'] = [lo,hi]
                owner['render_at'] = lo
                wrapped_starts.pop(owner['lo'])
                wrapped_starts[lo] = owner
                skipped.append((lo,hi,'native_prefix_rendered_with_continuation_note'))
                a,b = row['source_boxes']
                before = a[3]-a[1]
                source_height = before+b[3]-b[1]
                if owner.get('note_top_fractions'):
                    owner['note_top_fractions'] = [(before+f*(b[3]-b[1]))/source_height
                                                   for f in owner['note_top_fractions']]
        prose_insertions = {r['insert_after']: r for r in cross_figure_rows
                            if not r.get('side_note_owner_range') and not r.get('continuation_note_owner_range')}
        prose_barriers = {r['moved_range'][1] for r in cross_figure_rows if r['figures']}
        for row in cross_figure_rows:
            skipped.append((*row['moved_range'], 'native_continuation_rendered_before_figures'
                            if row['figures'] else 'native_page_continuation_rendered_with_owner'))
            self.join_pairs.add((row['left'], row['right']))
            self.join_left.add(row['left']); self.join_right.add(row['right'])
        self.source_order_layout.extend(cross_figure_rows)
        from book_pipeline.publishing.formula_flow import formula_flow_rows
        formula_flows=formula_flow_rows(self.index,self.registry,self.decisions['exclusions'],
            [dict(lo=a,hi=b) for a,b,_ in skipped]+wrap_figures+self.side_note_rows+
            [dict(lo=n['reference']['lo'],hi=n['reference']['hi']) for n in self.page_footnotes if n.get('reference')],
            {c['atom'] for c in self.decisions['corrections']} | set(self.refs),
            pages=self.decisions.get('reviewed_formula_flow_pages', []), owned_notes=wrap_figures,
            page_notes=self.page_footnotes, image_rows=self.image_rows.values())
        formula_flows.extend(continued_flows)
        for row in formula_flows:
            skipped.append((row['lo'],row['hi'],'formula_prefix_rendered_after_figure'))
            if row.get('carried_margin_owner'):
                owner = next(o for o in wrap_figures if o.get('main_range') == row['carried_margin_owner'])
                wrapped_starts.pop(owner['lo'])
                wrapped_starts[row['insert_before']] = owner
                owner['render_at'] = row['insert_before']
                owner['render_after_figures'] = True
                owner['following_range'] = [row['insert_before'],row['keep_end']]
                skipped.append((row['insert_before'],row['keep_end'],'display_rendered_with_moved_margin_owner'))
            if row.get('continuation_join'):
                left,right=row['continuation_join']
                self.join_pairs.add((left,right))
                self.join_left.add(left);self.join_right.add(right)
        formula_flow_insertions={r['insert_before']:r for r in formula_flows}
        formula_flow_ends={r['keep_end'] for r in formula_flows if not r.get('carried_margin_owner')}
        formula_flow_prefixes={r['lo']:r for r in formula_flows}
        formula_flow_headings={}
        lateral_formula_captures={}
        self.source_order_layout.extend(formula_flows)
        ordered = sorted(positions)
        side_starts = {row['lo']: row for row in self.side_note_rows}
        side_switches = {row['mid']: row for row in self.side_note_rows}
        side_ends = {row['hi']: row for row in self.side_note_rows}
        stack, chunks, chapters, current = [], [], [], []
        last_atom = None
        caption_open = None
        footnote_previous = {}
        pending_notes = []
        headings = sorted((o for o in self.registry if o["kind"] in HEADINGS), key=lambda o: o["lo"])
        self.body_excerpt = (self.config.get('publication_scope') == 'excerpt'
            and (not headings or headings[0].get('toc_category') == 'body'
                 or ('toc_category' not in headings[0] and bool(headings[0].get('number')))))
        from book_pipeline.structure.pagination import HeadingPagination
        pagination = HeadingPagination(headings, layout=self.heading_layout)
        heading_space = {}
        for i, first in enumerate(headings):
            previous, count = first, 1
            for following in headings[i + 1:]:
                gap = self.index.text(previous["hi"], following["lo"]).strip()
                if gap:
                    break
                count += 1
                previous = following
            if count > 1:
                heading_space[first["lo"]] = 5 * count + 3
        environments = {"definition": "BookDefinition", "notation": "BookDefinition", "theorem": "BookTheorem", "lemma": "BookTheorem", "corollary": "BookTheorem", "proposition": "BookTheorem", "algorithm": "BookAlgorithm", "example": "BookExample", "remark": "BookRemark", "numbered": "BookRemark", "proof": "BookProof", "solution": "BookSolution", "exercise": "BookExercise", "footnote": "BookFootnote", "bibliography_entry": "BookBibliography", "subheading": "BookSubheading", "body": "BookBodySample"}
        colors = validate_colors(self.config.get('block_colors', {}))
        boxed_notes = defaultdict(list)
        for note in self.page_footnotes:
            if note['status'] != 'matched':continue
            parents = [o for o in self.registry if o['kind'] in COLOR_KINDS and
                       o['lo'] <= note['reference']['edited_lo'] < o['hi']]
            if parents:
                boxed_notes[min(parents, key=lambda o:o['lo'])['anchor']].append(note)
        page_breaks = set(self.config.get('page_break_before_anchors', []))
        def environment(item):
            if item['kind'] == 'source_panel':
                return 'BookSourcePanel'
            return 'BookColoredBlock' if item['kind'] != 'example' and selected_color(colors, item) else environments[item['kind']]
        def opening(item, title):
            if item['kind'] == 'source_panel':
                rgb = ','.join(f'{max(0,min(1,c)):g}' for c in item['panel_color'])
                options = []
                definitions = '\\definecolor{BookSourcePanelInk}{rgb}{'+rgb+'}\n'
                if item.get('panel_background'):
                    rgb = ','.join(f'{max(0,min(1,c)):g}' for c in item['panel_background'])
                    definitions += '\\definecolor{BookSourcePanelBack}{rgb}{'+rgb+'}\n'
                    frame_rgb = ','.join(f'{max(0,min(1,c)):g}' for c in item['panel_frame'])
                    definitions += '\\definecolor{BookSourcePanelFrame}{rgb}{'+frame_rgb+'}\n'
                    options += ['colback=BookSourcePanelBack', 'colframe=BookSourcePanelFrame']
                    if not title and not item.get('panel_frame_visible'):
                        options += ['colframe=BookSourcePanelBack', 'boxrule=0pt']
                if item.get('panel_title_color'):
                    rgb = ','.join(f'{max(0,min(1,c)):g}' for c in item['panel_title_color'])
                    definitions += '\\definecolor{BookSourcePanelTitle}{rgb}{'+rgb+'}\n'
                    ink_rgb = ','.join(f'{max(0,min(1,c)):g}' for c in item['panel_title_ink'])
                    definitions += '\\definecolor{BookSourcePanelTitleInk}{rgb}{'+ink_rgb+'}\n'
                    options += ['colbacktitle=BookSourcePanelTitle', 'coltitle=BookSourcePanelTitleInk']
                if item.get('lateral_note'):
                    options += ['unbreakable', 'before skip=0pt', 'after skip=0pt', 'left=6pt', 'right=6pt', 'top=6pt', 'bottom=6pt']
                tail = next((m for m in self.raster_marks.values() if m['panel'] == item['anchor']),None)
                if tail:
                    glyph = '\\includegraphics[height='+f"{tail['height_pt']:g}"+'bp]{'+tail['image']+'}'
                    options += ['overlay unbroken and last={\\node[anchor=south east,inner sep=0pt] at '
                                '([xshift=-'+f"{tail['right_bp']:g}"+'bp,yshift='+f"{tail['bottom_bp']:g}"+
                                'bp]frame.south east){'+glyph+'};}']
                    if tail not in self.source_order_layout:self.source_order_layout.append(tail)
                optional = '['+','.join(options)+']' if options else ''
                return '\n'+definitions+'\\begin{BookSourcePanel}'+optional+'{'+title+'}{BookSourcePanelInk}\n'
            if item['kind'] == 'subheading':
                return '\n\\begin{BookSubheading}{' + f"{subheading_size(self.typography, item):g}" + '}\n'
            color = selected_color(colors, item)
            extra = '{BookColor' + color[1:] + '}' if color and item['kind'] != 'example' else ''
            notes = boxed_notes.get(item['anchor'], [])
            reserve = '\n\\BookFootnoteBoxReserve{' + '\\par\n'.join(self.page_footnote_body(n) for n in notes) + '}\n' if notes else ''
            # The default after-skip permits TeX to ship the box's page before
            # insert_notes emits its page footnotes. Keep that gap unbreakable;
            # the reserved height can then move the box and notes together.
            options = (r'[lines before break=100,shrink break goal=\BookFootnoteReserve,'
                       r'after={\par\nobreak\vskip9pt\nobreak}]') if notes else ''
            return reserve + '\n\\begin{' + environment(item) + '}' + options + '{' + title + '}' + extra + '\n'
        join_pairs = self.join_pairs
        group_limits = {}
        group_atoms = defaultdict(list)
        for i, atom in enumerate(self.index.atoms):
            limits = group_limits.setdefault(atom["group"], [self.index.prefix[i], self.index.prefix[i + 1]])
            limits[1] = self.index.prefix[i + 1]
            group_atoms[atom["group"]].append(i)
        table_captions, moved_anchors, image_groups, table_before_groups = {}, {
            t for row in wrap_figures for t in row['targets']}, {}, {}
        floating_groups={};floating_open=None;pending_reopen=False
        caption_limits = {}
        caption_join_groups = {}
        geometric_captions = {}
        for group, indices in group_atoms.items():
            printable_captions = [i for i in indices if self.index.atoms[i]['role'] in CAPTION_ROLES
                                  and self.index.atoms[i]['id'] not in self.image_row_members]
            if printable_captions:
                caption_limits[group] = (self.index.prefix[min(printable_captions)],
                                         self.index.prefix[max(printable_captions)+1])
            if group in self.image_row_groups:
                continue
            image_bodies = [i for i in indices if self.index.atoms[i]["kind"] == "image"]
            image_captions = [i for i in indices if self.index.atoms[i]["role"] in ("image_caption", "chart_caption", "image_footnote", "chart_footnote")]
            group_lo, group_hi = group_limits[group]
            all_captions = [i for i in indices if self.index.atoms[i]["role"] in CAPTION_ROLES]
            if all_captions:
                caption_limits[group] = (self.index.prefix[min(all_captions)], self.index.prefix[max(all_captions) + 1])
            safe_group = not any(group_lo < p < group_hi for p in (*starts, *ends)) and not any(
                a < group_hi and b > group_lo for a, b, _ in skipped)
            from book_pipeline.publishing.caption_layout import caption_sides, METHOD as CAPTION_GEOMETRY
            geometry = caption_sides([self.index.atoms[i] for i in indices],
                                     self.decisions.get('caption_boxes', {})) if safe_group else None
            formula_crop = any(self.index.atoms[i].get('recovery_issue') == 'formula_source_crop_requires_transcription' for i in indices)
            if (self.config.get('float_assets') and safe_group and not formula_crop
                    and not any(a < group_hi and group_lo < z and reason == 'margin_asset_moved_to_reference'
                                for a,z,reason in skipped)):
                assets=[i for i in indices if self.index.atoms[i]['kind'] in {'image','table'}]
                only_assets_and_captions=all(self.index.atoms[i]['kind'] in {'image','table'} or
                                            self.index.atoms[i]['role'] in CAPTION_ROLES for i in indices)
                long_table=any(self.index.atoms[i]['kind']=='table' and
                               '\\begin{longtable}' in (table_tex(self.index.atoms[i]['content'],False) or '') for i in assets)
                # Searchable tables participate in the prose's argument. Keep
                # their source position instead of letting later text overtake
                # them at a page boundary. The existing unbreakable table body
                # can still move intact to the next page.
                if assets and only_assets_and_captions and not long_table and not any(
                        self.index.atoms[i]['kind']=='table' for i in assets):
                    float_hi = group_hi
                    attached = associated_captions.get(group_lo)
                    if attached and attached[0] == group_hi and attached[2] == 'figure':
                        float_hi = attached[1]
                    # Native extraction gives the figure and its caption
                    # separate source groups. A float must carry an adjacent,
                    # geometrically corroborated caption with it.
                    stop = max(indices) + 1
                    if len(assets) == 1 and self.index.atoms[assets[0]]['kind'] == 'image' and not all_captions and stop < len(self.index.atoms):
                        image = self.index.atoms[assets[0]]
                        following = self.index.atoms[stop]
                        caption_indices = group_atoms[following['group']]
                        caption_atoms = [self.index.atoms[i] for i in caption_indices]
                        a, b = image.get('bbox'), following.get('block_bbox') or following.get('bbox')
                        caption_only = all(atom['role'] in {'image_caption','chart_caption','image_footnote','chart_footnote'}
                                           and atom['page'] == image['page'] for atom in caption_atoms)
                        below = (a and b and -.01 <= b[1]-a[3] <= .08 and min(a[2], b[2]) > max(a[0], b[0]))
                        proposed_hi = self.index.prefix[max(caption_indices) + 1]
                        safe_caption = (not any(group_lo < p < proposed_hi for p in (*starts, *ends))
                                        and not any(x < proposed_hi and z > group_lo for x,z,_ in skipped))
                        if caption_only and below and safe_caption:
                            float_hi = proposed_hi
                            self.source_order_layout.append(dict(method='adjacent_source_caption_kept_with_figure',
                                group=group, caption_group=following['group'], lo=group_lo, hi=float_hi))
                    floating_groups[group]=(group_lo,float_hi,'table' if all(self.index.atoms[i]['kind']=='table' for i in assets) else 'figure')
            if geometry:
                continuation = self.decisions.get('caption_continuations', {}).get(geometry['asset'])
                if continuation:
                    skipped.append((continuation['lo'],continuation['hi'],'reviewed_caption_continuation'))
                    geometry['continuation'] = continuation['atoms']
                    if group in floating_groups:
                        a,_,kind = floating_groups[group]
                        floating_groups[group] = (a,continuation['hi'],kind)
                    self.source_order_layout.append(dict(method='reviewed_caption_continuation_v1',
                        asset=geometry['asset'], lo=continuation['lo'], hi=continuation['hi'],
                        evidence=continuation['evidence']))
                geometric_captions[geometry['asset']] = geometry
                for side in ('before', 'after'):
                    for caption in geometry[side]:
                        n = self.index.ids[caption['id']]
                        skipped.append((*self.index.prefix[n:n+2], 'caption_moved_to_observed_side'))
                        self.source_order_layout.append(dict(method=CAPTION_GEOMETRY, atom=caption['id'],
                            asset=geometry['asset'], side=side, bbox=self.decisions['caption_boxes'][caption['id']]))
                continue
            if len(image_bodies) == 1 and image_captions and min(image_captions) > image_bodies[0] and len(image_bodies) + len(image_captions) == len(indices) and safe_group:
                image_groups[group] = (group_lo, group_hi)
            elif safe_group and group not in floating_groups:
                from book_pipeline.publishing.figure_captions import reviewed_mixed_figure_prefix
                prefix = reviewed_mixed_figure_prefix(self.index,
                    [self.index.atoms[i] for i in indices],
                    pages=self.decisions.get('reviewed_figure_order_pages', []),
                    changed={c['atom'] for c in self.decisions['corrections']})
                if prefix:
                    image_groups[group] = (prefix['lo'], prefix['hi'])
                    self.source_order_layout.append(prefix)
            bodies = [i for i in indices if self.index.atoms[i]["kind"] == "table"]
            captions = [i for i in indices if self.index.atoms[i]["role"] == "table_caption"]
            if len(bodies) == 1 and captions and max(captions) < bodies[0] and len(bodies) + len(captions) == len(indices) and safe_group:
                body_atom = self.index.atoms[bodies[0]]
                table = table_tex(corrected_content(body_atom, self.corrections[body_atom["id"]]), False)
                if table is None or "\\begin{longtable}" not in table:
                    table_before_groups[group] = (group_lo, group_hi)
            if len(bodies) != 1 or not captions or min(captions) < bodies[0]:
                continue
            # Move only the caption of a self-contained table group; never move
            # narrative or content through a semantic boundary or an exclusion.
            if len(bodies) + len(captions) != len(indices) or not safe_group:
                continue
            caption_lo, caption_hi = self.index.prefix[min(captions)], self.index.prefix[max(captions) + 1]
            table_captions[self.index.atoms[bodies[0]]["id"]] = (caption_lo, caption_hi)
            skipped.append((caption_lo, caption_hi, "caption_moved_above_table"))
        # A complete image row is one indivisible asset. Move it outside a
        # breakable example/theorem box just like an ordinary figure, so a tall
        # pair of images cannot extend past the bottom of the physical page.
        for carrier, row in self.image_rows.items():
            start = self.index.ids[carrier]
            stop = max(self.index.ids[member] for member in row['members']) + 1
            a, b = self.index.prefix[start], self.index.prefix[stop]
            members = set(row['members'])
            safe = (all(atom['id'] in members for atom in self.index.atoms[start:stop])
                    and not any(a < p < b for p in (*starts, *ends))
                    and not any(x < b and z > a for x, z, _ in skipped))
            if self.config.get('float_assets') and safe:
                # A native multi-image row has the same caption ownership as
                # a single image. Carry a separate, corroborated caption whole.
                if stop < len(self.index.atoms):
                    following=self.index.atoms[stop]
                    caption_indices=group_atoms[following['group']]
                    if row.get('native_caption_members'):
                        caption_indices=[i for i in caption_indices
                                         if self.index.atoms[i]['id'] in row['native_caption_members']]
                    captions=[self.index.atoms[i] for i in caption_indices]
                    if row.get('native_caption_members'):
                        boxes=[c['bbox'] for c in captions]
                        box=[min(c[0] for c in boxes),min(c[1] for c in boxes),
                             max(c[2] for c in boxes),max(c[3] for c in boxes)]
                    else:
                        box=following.get('block_bbox') or following.get('bbox')
                    proposed_hi=self.index.prefix[max(caption_indices)+1]
                    region=row['bbox']
                    if (box and all(c['role'] in {'image_caption','chart_caption','image_footnote','chart_footnote'}
                                    and c['page']==self.index.atoms[start]['page'] for c in captions)
                            and -.01<=box[1]-region[3]<=.08
                            and min(box[2],region[2])>max(box[0],region[0])
                            and not any(a<p<proposed_hi for p in (*starts,*ends))
                            and not any(x<proposed_hi and z>a for x,z,_ in skipped)):
                        b=proposed_hi
                        self.source_order_layout.append(dict(method='adjacent_source_caption_kept_with_image_row',
                            group=self.index.atoms[start]['group'],caption_group=following['group'],lo=a,hi=b))
                floating_groups[self.index.atoms[start]['group']] = (a, b, 'figure')
        from book_pipeline.publishing.stacked_figures import preceding_row_captions, stacked_figure_floats
        floating_groups, preceding_captions = preceding_row_captions(self.index, floating_groups,
            self.image_rows, {*starts, *ends}, skipped)
        self.source_order_layout.extend(preceding_captions)
        from book_pipeline.publishing.caption_chains import continued_figure_captions
        floating_groups, caption_chains = continued_figure_captions(self.index, floating_groups,
            {*starts, *ends}, skipped, {c['atom'] for c in self.decisions['corrections']},
            pages=self.decisions.get('reviewed_figure_order_pages', []))
        for row in caption_chains:
            first = row['caption_groups'][0]
            limits = (caption_limits[first][0], row['hi'])
            for group in row['caption_groups']:
                caption_join_groups[group] = first
                caption_limits[group] = limits
            for left, right in row['joins']:
                self.join_pairs.add((left, right))
                self.join_left.add(left); self.join_right.add(right)
        self.source_order_layout.extend(caption_chains)
        for row in stacked_figure_floats(self.index, floating_groups, {*starts, *ends}, skipped,
                                        image_rows=self.image_rows):
            for group in row['groups']:
                floating_groups.pop(group)
            floating_groups[row['groups'][0]] = (row['lo'], row['hi'], 'figure')
            self.source_order_layout.append(row)
        from book_pipeline.publishing.figure_queue import captured_formula_figure_breaks, prose_figure_breaks
        figure_queue_breaks = captured_formula_figure_breaks(self.index, floating_groups,
            wrap_figures, self.decisions['exclusions'], cross_figure_rows, {*starts, *ends},
            {c['atom'] for c in self.decisions['corrections']},
            pages=self.decisions.get('reviewed_figure_order_pages', []))
        figure_queue_breaks += prose_figure_breaks(self.index, floating_groups,
            [row for a,b,kind in floating_groups.values() if kind=='figure'
             if (row := self.reviewed_figure_prose_order(a,b))],
            self.decisions['exclusions'], {*starts,*ends},
            {c['atom'] for c in self.decisions['corrections']},
            pages=self.decisions.get('reviewed_prose_figure_queue_pages', []))
        figure_queue_starts = {r['lo'] for r in figure_queue_breaks}
        self.source_order_layout.extend(figure_queue_breaks)
        # MinerU occasionally treats an exercise/question preceding a table as
        # its caption. A confirmed semantic object owns that paragraph's style.
        semantic_caption_groups = {
            group for group, (a, b) in caption_limits.items()
            if any(o["kind"] not in ("equation", "figure", "table") and a <= o["lo"] < b
                   for o in self.registry)}
        from book_pipeline.publishing.list_layout import list_paragraphs, multiline_list_rows, compact_numbered_lists
        rule_region_changed = {c['atom'] for c in self.decisions['corrections']} | set(self.refs)
        multiline_rows = multiline_list_rows(self.index, {*starts, *ends}, skipped,
            corrections=self.decisions['corrections'])
        multiline_groups = {row['group'] for row in multiline_rows}
        list_styles = {group: style for group, style in list_paragraphs(self.index, cross_figure_rows).items()
                       if group not in multiline_groups
                       and style['item_group'] not in multiline_groups
                       and not any(style['lo'] < p < style['hi'] for p in (*starts, *ends))
                       and not any(a < style['hi'] and b > style['lo'] for a,b,_ in skipped)}
        for group, style in list(list_styles.items()):
            if not style['continuation']:
                first = self.index.atoms[self.index.groups[style['group']][0]]
                prefix = re.match(r'^\s*'+re.escape(style['label'])+
                                  r'(?:\s+|(?=[\u3400-\u9fff]))', first['content'])
                edits = [*self.refs[first['id']], *self.corrections[first['id']]]
                if not prefix or any(e['start_offset'] < prefix.end() for e in edits):
                    del list_styles[group]
                else:
                    self.list_prefixes[first['id']] = prefix.end()
        list_styles = {group: style for group,style in list_styles.items() if style['item_group'] in list_styles}
        multiline_rows = [row for row in multiline_rows if row['group'] not in list_styles
            and not any(self.index.prefix[self.index.ids[a]]+ref['start_offset'] < p <
                        self.index.prefix[self.index.ids[a]]+ref['end_offset']
                        for a in self.refs for ref in self.refs[a] for p in (row['lo'],row['hi']))]
        multiline_starts = {row['lo']:row for row in multiline_rows}
        multiline_ends = {row['hi'] for row in multiline_rows}
        multiline_keep = {row['keep_lo']:row for row in multiline_rows if row['keep_lo'] is not None}
        compact_lists = compact_numbered_lists(self.index, list_styles, {*starts,*ends}, skipped,
            {c['atom'] for c in self.decisions['corrections']} | {a for a,r in self.refs.items() if r})
        multiline_keep.update({row['keep_lo']:row for row in compact_lists})
        self.source_order_layout.extend(compact_lists)
        multiline_keep_ends = {row['list_hi'] for row in multiline_keep.values()}
        ordered = sorted(set(ordered) | set(multiline_starts) | multiline_ends | set(multiline_keep))
        self.source_order_layout.extend(multiline_rows)
        for style in list_styles.values():
            # Dense inline mathematics can leave little stretchable prose on
            # a wrapped item line. Keep natural word and CJK spacing rather
            # than stretching that text to justify around intact formulas.
            if any(self.index.atoms[p]['kind']=='math' for p in self.index.groups[style['group']]):
                style['alignment'] = 'ragged_right'
            self.source_order_layout.append(dict(method='source_list_hanging_indent', **style))
        from book_pipeline.publishing.display_layout import display_runs, prompt_space, list_display_scope, formula_image_prompts, bounded_display_units, colon_introductions, fraction_prose_rows, fraction_prose_units
        from book_pipeline.publishing.math_rows import horizontal_math_rows
        layout_barriers = {*starts, *ends, *(positions-set(self.index.prefix))}
        intro_spaces = {p['lo']:p for p in colon_introductions(self.index,
            layout_barriers | set(note_insertions), skipped)
            if not any(c['atom'] in {a['id'] for a,_,_ in self.index.fragments(p['lo'],p['hi'])}
                       for c in self.decisions['corrections'])}
        # A source-proven inline label belongs to its formula introduction.
        # Starting a paragraph at the body would strand the label on its own
        # line even though the source and join decision prove one baseline.
        for row in run_in_titles:
            if row['mid'] in intro_spaces:
                intro = intro_spaces.pop(row['mid'])
                intro_spaces[row['lo']] = dict(intro, lo=row['lo'],
                    introduction_lo=row['mid'], label_group=row['group'],
                    method='run_in_with_formula_introduction')
        self.source_order_layout.extend(intro_spaces.values())
        # A second Needspace at a formula introduction can override the title's
        # no-break penalty and leave that title on the preceding page. Reserve
        # both portions before printing either, for directly adjacent spans.
        for heading in headings:
            if heading['hi'] in intro_spaces and not self.heading_layout.standalone(heading):
                level = self.heading_layout.level(heading)
                reserve = (7 if level < 3 else 5 if level < 5 else 3) + 4
                heading_space[heading['lo']] = max(heading_space.get(heading['lo'], 0), reserve)
                self.source_order_layout.append(dict(method='heading_with_formula_introduction',
                    heading=heading['anchor'], lo=heading['lo'], introduction_lo=heading['hi'],
                    keep_baselines=reserve))
        flow_layout_skipped=[*skipped,*((r['insert_before'],r['keep_end'],'formula_flow_unit') for r in formula_flows)]
        math_rows = horizontal_math_rows(self.index, self.decisions, layout_barriers | set(note_insertions), flow_layout_skipped)
        math_row_starts = {r['lo']:r for r in math_rows}
        math_row_members = {c['atom']:(r,c) for r in math_rows for c in r['cells']}
        self.horizontal_math_cell_ids = set(math_row_members)
        math_skipped = [*flow_layout_skipped, *((r['lo'],r['hi'],'horizontal_math_row') for r in math_rows)]
        self.source_order_layout.extend(math_rows)
        fraction_rows = fraction_prose_rows(self.index, layout_barriers | set(note_insertions), math_skipped)
        fraction_starts = {r['lo'] for r in fraction_rows}
        fraction_ends = {r['hi'] for r in fraction_rows}
        self.fraction_prose_groups = {r['group'] for r in fraction_rows}
        self.source_order_layout.extend(fraction_rows)
        units = bounded_display_units(self.index, layout_barriers | set(note_insertions), math_skipped)
        units=[u for u in units if not any(r['insert_before']<u['hi'] and u['lo']<r['keep_end'] for r in formula_flows)]
        units += fraction_prose_units(self.index, fraction_rows,
            layout_barriers | set(note_insertions),
            [*math_skipped,*((u['lo'],u['hi'],'existing_display_unit') for u in units)])
        unit_starts = {u['lo'] for u in units}
        unit_ends = {u['hi'] for u in units}
        self.source_order_layout.extend(units)
        from book_pipeline.publishing.native_math_rows import native_aligned_display_runs
        aligned_runs = native_aligned_display_runs(self.index, self.decisions,
            barriers=layout_barriers, skipped=math_skipped)
        self.native_alignment_rows = {a:r for run in aligned_runs for a,r in run['alignment_rows'].items()}
        runs = display_runs(self.index, self.decisions, barriers=layout_barriers,
            skipped=[*math_skipped,*((r['lo'],r['hi'],'native_alignment') for r in aligned_runs)]) + aligned_runs
        run_starts = {r['lo']: r for r in runs}
        run_members = {atom: r for r in runs for atom in r['atoms']}
        self.source_order_layout.extend(runs)
        from book_pipeline.publishing.native_examples import literal_example_pairs, literal_pair_attributions
        literal_pairs = literal_example_pairs(self.index, self.example_labels,
            [*self.registry, *[dict(lo=a,hi=b) for a,b,_ in skipped], *self.side_note_rows])
        literal_attributions = literal_pair_attributions(self.index, literal_pairs,
            [*self.registry, *[dict(lo=a,hi=b) for a,b,_ in skipped], *self.side_note_rows,
             *[dict(lo=self.index.prefix[self.index.ids[a]], hi=self.index.prefix[self.index.ids[a]+1])
               for a in ({a for a, rows in self.corrections.items() if rows}
                         | {a for a, rows in self.refs.items() if rows})]])
        for row in literal_attributions:
            next(p for p in literal_pairs if p['hi'] == row['lo'])['hi'] = row['hi']
        attribution_starts = {r['lo']:r for r in literal_attributions}
        attribution_ends = {r['hi'] for r in literal_attributions}
        self.source_order_layout.extend(literal_attributions)
        literal_pair_starts = {r['lo'] for r in literal_pairs}
        literal_pair_ends = {r['hi'] for r in literal_pairs}
        self.source_order_layout.extend(literal_pairs)
        prompt_spaces = {}
        crop_prompts=formula_image_prompts(self.index,{*starts,*ends,*note_insertions},skipped)
        crop_prompt_starts={p['lo'] for p in crop_prompts}
        crop_prompt_ends={p['hi'] for p in crop_prompts}
        self.crop_prompt_images={p['image'] for p in crop_prompts}
        self.source_order_layout.extend(crop_prompts)
        list_ends = set()
        for style in list_styles.values():
            scope = list_display_scope(self.index, style, runs, {*starts, *ends}, self.decisions, math_skipped)
            list_ends.add(scope['hi'] if scope else style['hi'])
            if scope:
                self.source_order_layout.append(dict(method='source_list_includes_derivation',
                    group=style['group'], lo=style['lo'], prompt_hi=style['hi'], hi=scope['hi']))
            space = prompt_space(self.index, style, runs)
            if (space and not any(style['lo'] < b <= style['hi'] for b in (*starts, *ends))
                    and not any(u['lo'] <= style['lo'] < u['hi'] for u in units)):
                # A nested Needspace can force a break inside the enclosing
                # complete unit, leaving its numbered introduction behind.
                prompt_spaces[style['lo']] = space
                self.source_order_layout.append(dict(method='source_prompt_kept_with_display',
                    group=style['group'], lo=style['lo'], hi=style['hi'], baselines=space))
        body_started = self.body_excerpt
        from book_pipeline.publishing.native_rule_regions import native_rule_regions
        rule_regions = native_rule_regions(self.index,self.registry,
            [dict(lo=a,hi=b) for a,b,_ in skipped],
            rule_region_changed)
        rule_region_starts = {r['lo']:r for r in rule_regions}
        rule_region_ends = {r['hi'] for r in rule_regions}
        self.source_order_layout.extend(rule_regions)
        def close_float():
            nonlocal caption_open,floating_open,pending_reopen,last_atom
            if caption_open is not None:current.append('\\par\\endgroup\n');caption_open=None
            current.append('\n\\end{'+floating_open[2]+'}\n')
            # A source-adjacent display must not overtake its preceding figure
            # and leave that figure interrupting the following prose instead.
            if floating_open[2] == 'figure':
                current.append(self.figure_display_barrier(floating_open[0],floating_open[1]))
            floating_open=None;pending_reopen=bool(stack);last_atom=None
        def insert_notes(position):
            for note in note_insertions.pop(position, []):
                pending_notes.append(note)
            # tcolorbox uses minipage footnotes. Emit the page insertion outside
            # captured boxes so it cannot be swallowed or rendered inside them.
            if not stack and floating_open is None:
                for note in pending_notes:
                    current.append(self.page_footnote_tex(note))
                pending_notes.clear()
        for lo, hi in zip(ordered, ordered[1:]):
            if floating_open and lo==floating_open[1]:close_float()
            if lo in formula_flow_prefixes and current:
                # A moved introduction must carry its immediately preceding
                # minor heading; otherwise it leaves an orphan heading before
                # the intervening figure. Reuse the original heading markup
                # and source anchors, just as captured margin prose does.
                row=formula_flow_prefixes[lo]
                heading=next((h for h in headings if h['hi']==lo),None)
                leading_section = (heading and self.heading_layout.level(heading)==2
                    and row.get('continuation_prose_groups') and len(row['figures'])==1
                    and not row.get('carried_margin_owner')
                    and not any(r.get('lateral_caption') and set(r['images'])==set(row['figures'])
                                for r in self.image_rows.values()))
                if leading_section:
                    picture=self.index.atoms[self.index.ids[row['figures'][0]]]
                    box=picture.get('bbox')
                    leading_section=bool(box and box[3]-box[1]<=.25)
                if (heading and (self.heading_layout.level(heading)>=3 or leading_section)
                        and not self.heading_layout.standalone(heading)
                        and self.heading_layout.level(heading) not in self.config.get('start_page_levels',[])
                        and current[-1].startswith(('\n\\BookHeading{','\n\\BookMinorHeading{'))):
                    formula_flow_headings[row['insert_before']]=current.pop()
                    row['preceding_heading']=heading['anchor']
                    if leading_section:
                        row['complete_leading_figure_unit']=True
            if lo in formula_flow_insertions:
                row=formula_flow_insertions[lo]
                if caption_open is not None:current.append('\\par\\endgroup\n');caption_open=None
                # A proved lateral pair and its moved introduction must be
                # measured together. Otherwise a full-book page can fit the
                # figure alone and push the title/definition to the next page.
                lateral=next((r for r in self.image_rows.values()
                    if r.get('lateral_caption') and set(r['images'])==set(row['figures'])),None)
                printed=next((n for n in range(len(current)-1,-1,-1)
                    if lateral and '\\begin{BookSideBySide}' in current[n]
                    and 'source-'+lateral['raster_members'][0]+'}' in current[n]),None)
                if printed is not None and not row.get('carried_margin_owner'):
                    lateral_formula_captures[row['keep_end']]=(len(current),printed,
                        formula_flow_headings.pop(lo,''),row)
                else:
                    leading = row.get('complete_leading_figure_unit')
                    if leading:
                        # The section title must still precede its diagram.
                        # Its complete, already rendered float/caption is the
                        # only intervening object. Capture it without floating
                        # and measure title, figure, paragraph and display once.
                        printed=next((n for n in range(len(current)-1,-1,-1)
                                      if '\\begin{figure}[htp]' in current[n]),None)
                        figure=''.join(current[printed:]) if printed is not None else ''
                        marker='source-'+row['figures'][0]+'}'
                        if (figure.count('\\begin{figure}[htp]')!=1
                                or figure.count('\\end{figure}')!=1
                                or figure.count(marker)!=1):
                            raise ValueError('Missing complete leading formula figure')
                        del current[printed:]
                        figure=figure.replace('\\begin{figure}[htp]',
                            '\\begingroup\\normalfont\\def\\baselinestretch{1}\\normalsize\\centering',1).replace('\\end{figure}',
                            '\\par\\endgroup',1)
                    current.append('\n\\par\\FloatBarrier\n')
                    if leading:
                        current.append('\\begin{BookHeadingFigureUnit}\n')
                    if lo in formula_flow_headings:
                        current.append(formula_flow_headings.pop(lo))
                        current.append('\\nopagebreak[4]\n')
                    if leading:
                        current.append(figure)
                if not row.get('carried_margin_owner') and not row.get('complete_leading_figure_unit'):
                    current.append('\\begin{BookDisplayUnit}\n')
                previous=None
                for moved,start,end in ([] if row.get('carried_margin_owner') else
                                        self.index.fragments(row['lo'],row['hi'])):
                    if previous and previous['group']!=moved['group']:current.append('\n\\par\n')
                    base=self.index.prefix[self.index.ids[moved['id']]]
                    cuts=sorted({start,end,*[p-base for a,b in self.bold_spans for p in (a,b) if base+start<p<base+end]})
                    for left,right in zip(cuts,cuts[1:]):
                        value=self.fragment(moved,left,right,False)
                        if any(a<=base+left and base+right<=b for a,b in self.bold_spans):value=font_group(r'\bfseries',value)
                        current.append(value)
                    previous=moved
                last_atom=previous
            if lo in prose_barriers:
                # The continuation already precedes these figures. Drain them
                # at its old position before the next source paragraph starts.
                current.append('\n\\par\\FloatBarrier\n')
                last_atom = None
            if caption_open is not None and (starts[lo] or ends[lo] or lo == self.toc_position):
                current.append("\\par\\endgroup\n"); caption_open = None
            if lo == self.toc_position:
                current.append("\n\\clearpage\\tableofcontents\\clearpage\n")
                last_atom = None
            for o in sorted(ends[lo], key=lambda o: -o["lo"]):
                if o["kind"] in HEADINGS:
                    continue
                if not stack or stack[-1]["anchor"] != o["anchor"]:
                    raise ValueError("Unbalanced semantic environments")
                stack.pop()
                if not pending_reopen:current.append("\n\\end{" + environment(o) + "}\n")
                if o["kind"] == "footnote":
                    last_atom = footnote_previous.pop(o["anchor"], None)
            if lo in side_ends:
                current.append('\n\\end{' + ('BookWrappedPair' if side_ends[lo].get('note_width') else 'BookSideBySide') + '}\n')
                last_atom = None
            if lo in side_switches:
                current.append('\n\\BookWrapSwitch\n' if side_switches[lo].get('note_width') else '\n\\BookSideSwitch\n')
                last_atom = None
            if lo in side_starts:
                row = side_starts[lo]
                if row.get('note_width'):
                    current.append('\n\\begin{BookWrappedPair}{' + f"{row['note_width']:.5f}" + '}{' +
                                   f"{row['gutter']:.5f}" + '}{' + ('1' if row['note_left'] else '0') +
                                   '}{' + ('1' if row['main_first'] else '0') + '}\n')
                else:
                    current.append('\n\\begin{BookSideBySide}{'+f"{row['widths'][0]:.5f}"+'}{'+
                                   f"{row['widths'][1]:.5f}"+'}{'+('1' if row['first_left'] else '0')+'}\n')
                last_atom = None
            insert_notes(lo)
            if pending_reopen:
                for parent in stack:
                    continuation='（例题续）' if parent['kind']=='example' else '（续）'
                    current.append(opening(parent, continuation))
                pending_reopen=False
            for o in sorted(starts[lo], key=lambda o: -o["hi"]):
                if o['anchor'] in page_breaks:
                    current.append('\n\\par\\clearpage\n')
                    last_atom = None
                if o["kind"] in HEADINGS:
                    if self.config.get('float_assets') and self.heading_layout.level(o) <= 3:
                        # Drain the preceding section's figures before its next
                        # heading, including figures too tall for the text page.
                        current.append('\n\\FloatBarrier\n')
                    force_start=self.heading_layout.level(o) in self.config.get('start_page_levels',[])
                    current.append('\n\\par\\clearpage\n' if force_start else pagination.before(o))
                    if o["kind"] == "chapter":
                        if current:
                            chapters.append("".join(current)); current = []
                    # An unnumbered preface can legitimately be a part/chapter.
                    # Keep front matter Roman until a numbered body heading, or
                    # an unnumbered body heading after the original contents.
                    begins_body = o.get('toc_category')=='body' if 'toc_category' in o else bool(o.get("number")) or (
                        self.toc_position is not None and lo > self.toc_position)
                    if o["kind"] in ("part", "chapter") and begins_body and not body_started:
                        current.append("\\mainmatter\n"); body_started = True
                    # Render the actual heading atoms, including native inline math.
                    # Rule/review titles never replace the actual source text.
                    if any(a["kind"] not in ("text", "math") for a, _, _ in self.index.fragments(o["lo"], o["hi"])):
                        raise ValueError("Heading contains a display formula/image/table")
                    shown = "".join(self.heading_fragment(a, l, h) for a, l, h in self.index.fragments(o["lo"], o["hi"]))
                    label = self.heading_layout.label_span(self.index.text(o['lo'], o['hi']))
                    if label:
                        prefix_end, body_start = (o['lo'] + offset for offset in label)
                        # A typography gap must never cut an atomic inline formula.
                        try:
                            self.index.position(self.index.address(prefix_end))
                            self.index.position(self.index.address(body_start))
                        except ValueError:
                            pass
                        else:
                            prefix = ''.join(self.heading_fragment(a,l,h) for a,l,h in self.index.fragments(o['lo'],prefix_end))
                            body = ''.join(self.heading_fragment(a,l,h) for a,l,h in self.index.fragments(body_start,o['hi']))
                            shown = prefix + r'\BookHeadingGap{}' + body
                    # Claim the anchor here; heading macro inserts it at the correct location.
                    self.anchors.append(o["anchor"])
                    level = self.heading_layout.level(o)
                    markers = "".join(self.source_marker(a) for a, _, _ in self.index.fragments(o["lo"], o["hi"]))
                    if lo in heading_space and not self.heading_layout.standalone(o):
                        current.append("\n\\Needspace{" + str(heading_space[lo]) + "\\baselineskip}\n")
                    toc_title = re.sub(r'\{\\BookUnicodeFont\\char"24(?:6[0-9A-F]|7[0-3])\}', "", shown)
                    toc_title = re.sub(r'\\BookFootnoteReference\{([^{}]+)\}',
                                       lambda m: r'\textsuperscript{\BookFootnoteLabel{' + m[1] + '}}', toc_title)
                    toc_title = r'\texorpdfstring{'+toc_title+'}{'+bookmark_title(self.index,o['lo'],o['hi'])+'}'
                    if o['anchor'] in minor_headings:
                        current.append('\n\\BookMinorHeading{'+str(level)+'}{'+shown+'}{'+o['anchor']+'}{'+markers+'}{'+toc_title+'}\n')
                        self.source_order_layout.append(minor_headings[o['anchor']])
                    else:
                        current.append("\n\\BookHeading{" + str(level) + "}{" + shown + "}{" + o["anchor"] + "}[" + markers + "][{" + toc_title + "}]\n")
                else:
                    if o["kind"] == "footnote":
                        footnote_previous[o["anchor"]] = last_atom
                        last_atom = None
                    if o.get("body_start") and self.index.position(o["body_start"]) > o["lo"]:
                        title = self.object_title(o)
                    else:
                        # Without a separately confirmed title span the original
                        # label remains in the body. Adding a generated label
                        # would repeat "例2.1", "解", or "证明" in the PDF.
                        title = ""
                    current.append("\n" + self.anchor(o["anchor"]) + opening(o, title))
                    stack.append(o)
            for o in relocated_labels[lo]:
                shown=''.join(self.source_marker(a)+self.content_fragment(a,l,h,False)
                              for a,l,h in self.index.fragments(o['lo'],o['hi']))
                current.append('\n'+self.anchor(o['anchor'])+shown+'\n')
                moved_anchors.add(o['anchor']);last_atom=None
            if lo in wrapped_starts:
                row = wrapped_starts[lo]
                if row.get('render_after_figures'):
                    current.append('\n\\par\\FloatBarrier\n')
                heading = ''
                if (row['method'] in {'explicit_geometric_side_note', 'native_small_font_side_note',
                                      'native_marginal_glossary'} and current
                        and current[-1].startswith(('\n\\BookHeading{', '\n\\BookMinorHeading{'))):
                    preceding = next((h for h in reversed(headings) if h['hi'] <= lo), None)
                    if (preceding and self.heading_layout.level(preceding) >= 3
                            and not self.heading_layout.standalone(preceding)
                            and self.index.atoms[self.index.ids[self.index.address(preceding['lo'])['atom']]]['page']
                                == self.index.atoms[self.index.ids[self.index.address(lo)['atom']]]['page']
                            and not self.index.text(preceding['hi'], lo).strip()):
                        heading = current.pop()
                current.append(self.wrapped_figure_tex(row, heading))
                last_atom = None
            if lo == index_start:
                current.append('\n\\begin{BookIndex}\n')
            group=self.index.atoms[self.index.ids[self.index.address(lo)['atom']]]['group']
            if group in floating_groups and lo==floating_groups[group][0]:
                if caption_open is not None:current.append('\\par\\endgroup\n');caption_open=None
                for parent in reversed(stack):current.append('\n\\end{'+environment(parent)+'}\n')
                floating_open=floating_groups[group]
                if lo in figure_queue_starts:
                    # FloatBarrier alone may still leave the last figure on a
                    # float-only page, or schedule it above an already deep
                    # captured box. Ship older floats, then place this bounded
                    # complete figure in the ordinary flow before its unit.
                    current.append('\n\\par\\clearpage\n')
                placement = 'H' if lo in figure_queue_starts else 'htp'
                current.append('\n\\par\\begin{'+floating_open[2]+'}['+placement+']\n\\centering\n')
                self.source_order_layout.append({'group':group,'method':'deferred_asset_float','placement':placement,
                                                'lo':lo,'hi':floating_open[1],'surrounding_modules':[p['anchor'] for p in stack]})
                last_atom=None
            if lo in run_starts:
                current.append('\n\\begin{' + run_starts[lo].get('environment','gather*') + '}\n')
            elif self.index.atoms[self.index.ids[self.index.address(lo)['atom']]]['id'] in run_members:
                current.append('\\\\\n')
            math_cell = math_row_members.get(self.index.address(lo)['atom'])
            if lo in unit_starts:
                current.append('\n\\begin{BookDisplayUnit}\n')
            if lo in fraction_starts:
                current.append('\n\\par\\addvspace{6pt}\\noindent\\begin{minipage}{\\linewidth}\\centering\n')
            if lo in math_row_starts:
                current.append('\n\\par\\addvspace{6pt}\\noindent'
                               '\\begin{minipage}{\\linewidth}\\noindent%\n')
            if math_cell:
                row, cell = math_cell
                alignment = row.get('vertical_alignment', 't')
                current.append('\\hspace*{' + f"{cell['gap']:.6f}" + '\\linewidth}'
                               '\\begin{minipage}[' + alignment + ']{' + f"{cell['width']:.6f}" + '\\linewidth}'
                               + ('\\vspace{0pt}' if alignment == 't' else '')
                               + '\\BookMathCellSetup\\noindent%\n')
            for o in anchored[lo]:
                if o['anchor'] in self.image_row_targets or o['anchor'] in self.margin_targets:
                    continue
                if (o["kind"] in ("equation", "formula", "figure", "table") or o.get("anchor_only")) and o["anchor"] not in moved_anchors:
                    current.append(self.anchor(o["anchor"]))
            actions = [action for a, b, action in skipped if a <= lo and hi <= b]
            action = actions[0] if actions else "rendered"
            self.ledger.append({"start": lo, "end": hi, "action": action})
            if actions:
                if caption_open is not None:
                    current.append("\\par\\endgroup\n"); caption_open = None
                if action in ("heading_transformed", "object_title_transformed"):
                    last_atom = None
                continue
            for atom, start, end in self.index.fragments(lo, hi):
                if lo in rule_region_starts and start == 0:
                    region = rule_region_starts[lo]
                    rgb = ','.join(f'{c:g}' for c in region['color'])
                    current.append('\n\\begin{BookSourceInset}{'+f"{region['left_fraction']:.5f}"+
                        '}{'+f"{region['right_fraction']:.5f}"+'}{'+
                        f"{region['thickness_pt']:g}"+'}{'+rgb+'}\n')
                    last_atom = None
                # Even a fully deleted text atom owns a source anchor and may
                # close a list or another layout environment. Its empty text
                # replacement must pass through the same boundary handling.
                rule = self.source_rules.get((atom['id'], 'before'))
                if rule and start == 0:
                    rgb = ','.join(f'{c:g}' for c in rule['color'])
                    current.append('\n\\BookSourceRuleBefore{' + f"{rule['thickness_pt']:g}" + '}{' + rgb + '}\n')
                    self.source_order_layout.append(rule)
                display_run = run_members.get(atom['id'])
                if display_run or math_cell:
                    pass  # gather rows already have explicit, non-paragraph separators.
                elif last_atom is not None and last_atom["group"] != atom["group"] and (last_atom["id"], atom["id"]) not in join_pairs:
                    # A display ends the preceding paragraph itself. A blank
                    # paragraph before its source anchor inserts an empty line
                    # and lets a proof introduction separate from its formula.
                    display = atom['kind'] == 'display_math' or (atom['kind']=='math' and formula_tags(atom['content']))
                    current.append("\n" if display else "\n\n")
                elif last_atom is not None and (last_atom["id"], atom["id"]) in join_pairs:
                    current.append("\n")
                elif (last_atom is not None and last_atom['group']==atom['group']
                        and last_atom['page']!=atom['page']
                        and last_atom['kind']==atom['kind']=='text'
                        and re.search(r'[A-Za-z0-9]$',last_atom['content'])
                        and re.match(r'[A-Za-z0-9]',atom['content'])):
                    # Saved cross-page units keep their original text atoms.
                    # A page boundary between Latin words still needs a space.
                    current.append('\n')
                if (atom.get('block_type') == 'paragraph_title' and atom['group'] not in run_in_groups and start == 0
                        and lo == group_limits[atom['group']][0]):
                    # A recognized object title can remain ordinary source
                    # content after structural classification. It still needs
                    # body lines below it, even without a semantic box.
                    current.append('\n\\par\\Needspace{4\\baselineskip}\n')
                list_style = list_styles.get(atom['group'])
                if lo in intro_spaces:
                    if last_atom is not None and (last_atom['id'], atom['id']) in join_pairs:
                        # This source box is the tail of an already proven
                        # paragraph, possibly moved across a page boundary.
                        # Needspace starts a paragraph itself: adding it here
                        # would undo the join and indent the middle of a
                        # sentence. Keep the existing display adjacency.
                        self.source_order_layout.append(dict(
                            method='joined_formula_introduction_without_paragraph_break',
                            left=last_atom['id'], right=atom['id'], lo=lo))
                    else:
                        current.append('\n\\par\\Needspace{4\\baselineskip}\n')
                boundary=self.decisions.get('native_paragraph_starts',{}).get(atom['id'])
                if boundary and start==0:
                    current.append('\n\n')
                    self.source_order_layout.append(dict(atom=atom['id'],**boundary))
                if lo in multiline_keep:
                    current.append('\n\\par\\Needspace{'+str(multiline_keep[lo]['keep_baselines'])+
                                   '\\baselineskip}\\begin{samepage}\n')
                if lo in literal_pair_starts:
                    current.append('\n\\begin{BookLiteralPair}\n')
                if lo in attribution_starts:
                    current.append('\n\\par\\begingroup\\raggedleft'
                                   + ('\\small' if attribution_starts[lo]['small'] else '')+'\\noindent ')
                if lo in crop_prompt_starts and start==0:
                    current.append('\n\\par\\begingroup\\interlinepenalty=10000\n')
                if list_style and lo == list_style['lo']:
                    if lo in prompt_spaces:
                        current.append('\n\\par\\Needspace{'+str(prompt_spaces[lo])+'\\baselineskip}\n')
                    macro = 'BookListContinuationBegin' if list_style['continuation'] else 'BookListBegin'
                    label = escape(list_style['label'])
                    if not list_style['continuation'] and atom['kind'] == 'text':
                        match = re.match(r'\s*'+re.escape(list_style['label']), atom['content'])
                        if match:
                            label = self.source_text_fragment(atom, match.end()-len(list_style['label']), match.end())
                    current.append('\n\\'+macro+'{'+str(list_style['indent_em'])+'}{'+label+'}\n')
                    if list_style.get('alignment')=='ragged_right':
                        current.append('\\rightskip=0pt plus 1fil\\relax\n')
                if lo in multiline_starts:
                    current.append('\n\\par\\begingroup\\leftskip=1em\\hangindent=1.4em'
                                   '\\hangafter=1\\noindent\n')
                if atom["group"] in image_groups and atom['group'] not in floating_groups and lo == image_groups[atom["group"]][0]:
                    current.append("\n\\par\\noindent\\begin{minipage}{\\linewidth}\n")
                if atom["group"] in table_before_groups and atom['group'] not in floating_groups and lo == table_before_groups[atom["group"]][0]:
                    current.append("\n\\par\\noindent\\begin{minipage}{\\linewidth}\n")
                if atom["id"] in table_captions:
                    table = table_tex(corrected_content(atom, self.corrections[atom["id"]]), bool(stack))
                    keep_table = table is None or "\\begin{longtable}" not in table
                    current.append("\n\\par\\noindent\\begin{minipage}{\\linewidth}\n" if keep_table else "\n\\Needspace{6\\baselineskip}\n")
                    caption_lo, caption_hi = table_captions[atom["id"]]
                    for position, objects in anchored.items():
                        if caption_lo <= position < caption_hi:
                            for o in objects:
                                current.append(self.anchor(o["anchor"]))
                                moved_anchors.add(o["anchor"])
                    caption = self.caption_tex(list(self.index.fragments(caption_lo, caption_hi)), bool(stack))
                    current.append("\n\\BookCaption{" + caption + "}\n")
                cap=associated_captions.get(lo)
                if cap and cap[2]=='table':
                    caption=self.caption_tex(list(self.index.fragments(cap[0],cap[1])))
                    current.append('\n\\BookCaption{'+caption+'}\n')
                value = self.fragment(atom, start, end, bool(stack), display_row=bool(display_run or math_cell))
                if end == atom['length'] and atom['id'] in self.native_ocr_punctuation:
                    value += self.native_ocr_punctuation[atom['id']]['text']
                if end==atom['length']:
                    for note in marginal_ends.get(atom['id'],[]):
                        value+='\\BookMarginText{'+self.caption_tex(list(
                            self.index.fragments(note['lo'],note['hi'])))+'}'
                geometry = geometric_captions.get(atom['id'])
                if geometry:
                    value = (self.observed_captions_tex(geometry['before']) + value
                             + ('\n\\nopagebreak\n' if geometry['after'] else '')
                             + self.observed_captions_tex(geometry['after']))
                    if geometry.get('continuation'):
                        parts = [(a,0,a['length']) for a in geometry['continuation']]
                        value += '\n\\BookCaptionParagraph{'+self.caption_tex(parts)+'}\n'
                    if atom['kind'] == 'table':
                        parser = TableParser()
                        parser.feed(atom['content'])
                        # Bounded tables should not strand a few rows at the
                        # page foot. Longer grids retain longtable pagination.
                        reserve = len(parser.rows) + 2 + 2*len(geometry['before']+geometry['after'])
                        if table_columns(parser) and reserve <= 24:
                            value = '\n\\par\\Needspace{'+str(reserve)+'\\baselineskip}\n'+value
                if math_cell:
                    value = (('$\\displaystyle\n' + value + '$') if atom['kind'] == 'display_math'
                             else value) + '\\par\\end{minipage}%\n'
                mark = self.panel_end_marks.get(atom['id'])
                if (mark and lo == mark['lo'] and hi == mark['hi']
                        and any(o['anchor'] == 'source-' + mark['panel'] for o in stack)):
                    rgb = ','.join(f'{max(0,min(1,c)):g}' for c in mark['color'])
                    value = '\\BookPanelEndMark{' + rgb + '}{' + value + '}\n'
                    self.source_order_layout.append(mark)
                if any(a <= lo and hi <= z for a, z in answers):
                    value = font_group(r'\BookExampleAnswerFont', value)
                elif any(a <= lo and hi <= z for a, z in questions):
                    value = font_group(r'\BookExampleQuestionFont', value)
                if cap and cap[2]=='figure':
                    caption=self.caption_tex(list(self.index.fragments(cap[0],cap[1])))
                    value+='\n\\BookCaption{'+caption+'}\n'
                if any(a<=lo and hi<=b for a,b in self.bold_spans):
                    value=font_group(r'\bfseries', value)
                elif atom.get('block_type') == 'paragraph_title' and atom['group'] not in mixed_run_in_groups:
                    value=font_group(r'\bfseries', value)
                is_caption = (atom["role"] in CAPTION_ROLES and atom["group"] not in semantic_caption_groups
                              and atom['id'] not in self.image_row_members)
                caption_key = caption_join_groups.get(atom['group'], atom['group'])
                if caption_open is not None and (not is_caption or caption_open != caption_key):
                    current.append("\\par\\endgroup\n"); caption_open = None
                if is_caption:
                    # A caption can alternate between text and inline formulas.
                    # Set its font per fragment, but break paragraphs only once.
                    group_lo, group_hi = caption_limits[atom["group"]]
                    value = font_group(r'\BookCaptionFont', value)
                    if caption_open is not None and last_atom is not None and start == 0:
                        from book_pipeline.publishing.caption_layout import caption_separator
                        value = caption_separator(last_atom, atom) + value
                    if caption_open is None:
                        value = "\n\\par\\begingroup\\centering\\noindent " + value
                        caption_open = caption_key
                    elif start == 0 and atom["kind"] == "text" and ((atom["role"].endswith("_footnote") and (last_atom is None or last_atom["role"] != atom["role"])) or re.match(r"\s*(?:[图表]\s*\d|\([a-z]\))", atom["content"])):
                        value = "\\par\\noindent " + value
                    if hi == group_hi:
                        value += "\\par\\endgroup\n"
                        caption_open = None
                if atom.get('source_index'):
                    meta = atom['source_index']
                    if start != 0 or end != atom['length']:
                        raise ValueError('Index entry cannot be split by editorial spans')
                    native = meta.get('leading_math')
                    if native:
                        if not atom['content'].startswith(native['text']) or escape(native['text']) not in value:
                            raise ValueError('Native index math prefix differs from translation')
                        value = value.replace(escape(native['text']),r'\ensuremath{'+math_tex(native['tex'])+'}',1)
                    keep = meta['parent_without_locator'] or atom['id'] in index_keep
                    value = '\\BookIndexEntry{' + str(meta['depth']) + '}{' + value + '}{' + str(int(keep)) + '}\n'
                    self.source_order_layout.append(dict(meta,method='native_index_entry_columns',atom=atom['id'],keep_with_next=keep))
                current.append(value)
                if hi in fraction_ends:
                    current.append('\\par\\end{minipage}\\par\\addvspace{6pt}\n')
                if math_cell and hi == math_cell[0]['hi']:
                    current.append('\\end{minipage}\\par\\addvspace{6pt}\n')
                if hi in crop_prompt_ends:
                    current.append('\n\\par\\endgroup\n')
                if display_run and hi == display_run['hi']:
                    current.append('\\end{' + display_run.get('environment','gather*') + '}\n')
                scan_mark = self.raster_marks.get(atom['id'])
                if scan_mark and not scan_mark['panel'] and end == atom['length']:
                    glyph = '\\includegraphics[height='+f"{scan_mark['height_pt']:g}"+'bp]{'+scan_mark['image']+'}'
                    if scan_mark.get('inline'):
                        current.append('\\unskip\\nobreak\\hspace{'+f"{scan_mark['gap_bp']:g}"+
                            'bp}\\raisebox{'+f"{-scan_mark['depth_bp']:g}"+'bp}{'+glyph+'}\n')
                    else:
                        current.append('\\BookTerminalMark{'+glyph+'}\n')
                    if scan_mark not in self.source_order_layout:
                        self.source_order_layout.append(scan_mark)
                if hi in list_ends and hi not in prose_insertions:
                    current.append('\\BookListEnd{}\n')
                if hi in multiline_ends:
                    current.append('\n\\par\\endgroup\n')
                if hi in multiline_keep_ends:
                    current.append('\n\\end{samepage}\n')
                if hi in literal_pair_ends:
                    if hi in attribution_ends:
                        current.append('\n\\par\\endgroup\n')
                    current.append('\n\\end{BookLiteralPair}\n')
                if hi in unit_ends:
                    current.append('\\end{BookDisplayUnit}\n')
                if atom["id"] in table_captions and keep_table:
                    current.append("\n\\end{minipage}\\par\n")
                if atom["group"] in image_groups and atom['group'] not in floating_groups and hi == image_groups[atom["group"]][1]:
                    current.append("\n\\end{minipage}\\par\n")
                if atom["group"] in table_before_groups and atom['group'] not in floating_groups and hi == table_before_groups[atom["group"]][1]:
                    current.append("\n\\end{minipage}\\par\n")
                rule = self.source_rules.get((atom['id'], 'after'))
                if rule and end == atom['length']:
                    rgb = ','.join(f'{c:g}' for c in rule['color'])
                    current.append('\n\\BookSourceRule{' + f"{rule['thickness_pt']:g}" + '}{' + rgb + '}\n')
                    self.source_order_layout.append(rule)
                last_atom = atom
            if hi == index_end:
                current.append('\n\\end{BookIndex}\n')
            if hi in prose_insertions:
                row = prose_insertions[hi]
                # Inline math already ends with a newline after its source
                # comment. Adding another before every fragment creates an
                # empty TeX line, hence a false paragraph after each formula.
                # Separate the continuation once and retain its internal flow.
                if current and not current[-1].endswith('\n'):
                    current.append('\n')
                for moved, start, end in self.index.fragments(*row['moved_range']):
                    base = self.index.prefix[self.index.ids[moved['id']]]
                    cursor = start
                    for insertion in sorted(row.get('moved_footnote_insertions', []),
                                            key=lambda r:r['position']):
                        offset = insertion['position']-base
                        if not start < offset <= end:
                            continue
                        current.append(self.fragment(moved, cursor, offset, bool(stack)))
                        note = next(n for n in self.page_footnotes if n['id'] == insertion['note_id'])
                        current.append(self.page_footnote_tex(note))
                        cursor = offset
                    if cursor < end:
                        current.append(self.fragment(moved, cursor, end, bool(stack)))
                    last_atom = moved
                if hi in list_ends:
                    # The moved tail belongs inside its source list item.
                    # Closing the hanging paragraph before this insertion
                    # creates a new, unindented paragraph in mid-item.
                    current.append('\\BookListEnd{}\n')
            if hi in rule_region_ends:
                current.append('\n\\end{BookSourceInset}\n')
                last_atom = None
            if hi in formula_flow_ends:
                leading=next((r for r in formula_flows if r['keep_end']==hi
                              and r.get('complete_leading_figure_unit')),None)
                current.append('\n\\end{' + ('BookHeadingFigureUnit' if leading else 'BookDisplayUnit') + '}\n')
                if hi in lateral_formula_captures:
                    start,printed,heading,row=lateral_formula_captures.pop(hi)
                    following=''.join(current[start:]);del current[start:]
                    # The environment captures each part once, including its
                    # source destinations, and reserves their combined height.
                    combined,count=re.subn(
                        r'(\\begin\{BookSideBySide\})((?:\{[^{}]*\}){3})',
                        lambda m:m[1]+('[{'+heading+'}]' if heading else '')+m[2]+
                            '[{'+following+'}]',current[printed],count=1)
                    if count!=1:
                        raise ValueError('Missing measured lateral formula container')
                    current[printed]=combined
                    row['complete_lateral_formula_group']=True
                last_atom=None
        if floating_open:close_float()
        if caption_open is not None:
            current.append("\\par\\endgroup\n")
        for o in sorted(ends[total], key=lambda o: -o["lo"]):
            if o["kind"] not in HEADINGS:
                if not stack or stack[-1]["anchor"] != o["anchor"]:
                    raise ValueError("Unbalanced final environments")
                stack.pop()
                if not pending_reopen:current.append("\n\\end{" + environment(o) + "}\n")
        if total in side_ends:
            current.append('\n\\end{' + ('BookWrappedPair' if side_ends[total].get('note_width') else 'BookSideBySide') + '}\n')
        insert_notes(total)
        if pending_notes or note_insertions:
            raise ValueError('A page footnote was not rendered')
        if stack:
            raise ValueError("Unclosed semantic environment")
        if current:
            chapters.append("".join(current))
        if len(self.anchors) != len(set(self.anchors)) or set(self.link_targets) - (set(self.anchors) | set(self.source_anchors.values())):
            raise ValueError("Duplicate anchor or missing hyperlink destination")
        if sum(v["end"] - v["start"] for v in self.ledger) != total or any(a["end"] != b["start"] for a, b in zip(self.ledger, self.ledger[1:])):
            raise ValueError("Unexplained source loss/duplication")
        return chapters


def write_project(index, decisions, registry, references, metadata, config, directory, *, heading_layout=None, sample_mode=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("elegantbook.cls", "book-style.sty", "PROVENANCE.md"):
        shutil.copy2(ROOT / "book_templates" / name, directory / name)
    (directory / "chapters").mkdir(exist_ok=True)
    # Remove obsolete generated chapters only, never any source or user-authored file.
    for path in (directory / "chapters").glob("generated-*.tex"):
        path.unlink()
    renderer = Renderer(index, decisions, registry, references, directory, config, heading_layout)
    chapters = renderer.render()
    inputs = []
    for i, content in enumerate(chapters, 1):
        name = f"chapters/generated-{i:03d}.tex"
        (directory / name).write_text(content, encoding="utf-8")
        inputs.append("\\input{" + name + "}")
    font = Path(config["caption_font_file"]).expanduser()
    if not font.is_absolute():
        font = ROOT / font
    if not font.is_file():
        raise ValueError("Caption font missing: " + str(font))
    (directory / "fonts").mkdir(exist_ok=True)
    shutil.copy2(font, directory / "fonts/caption.ttf")
    license_file = font.parent / "OFL.txt"
    if license_file.is_file():
        shutil.copy2(license_file, directory / "fonts/OFL.txt")
    title, author = metadata.get("title") or "技术书籍", metadata.get("author") or ""
    typography = renderer.typography
    body = typography['body_size']
    # Keep the established CJK leading and note geometry. Latin prose needs
    # only the explicit 1.56 baseline, without the class's Chinese multiplier.
    from book_pipeline.ingestion.translation import language
    body_language = language(''.join(a['content'] for a in index.atoms
        if a['kind']=='text' and a.get('role') not in {'header','footer','page_number'}))
    body_spread = r'\linespread{1}' if body_language == 'en' else ''
    from book_pipeline.publishing.native_code import font_commands
    preamble = "\n".join([
        # Matched note labels are paired explicitly with physical page records.
        # There is no automatic footnotemark to pair with footnotetext.
        r"\PassOptionsToPackage{hyperfootnotes=false}{hyperref}",
        r"\documentclass[lang=cn,chinesefont=nofont,10pt,twoside,openany,math=newtx]{elegantbook}",
        "\\setCJKmainfont{" + escape(config["main_font"]) + "}",
        "\\setCJKsansfont[Scale=1,AutoFakeBold=2]{" + escape(config["heading_font"]) + "}",
        "\\setCJKfamilyfont{zhhei}[Scale=1,AutoFakeBold=2]{" + escape(config["heading_font"]) + "}",
        r"\newfontfamily\BookSubheadingLatinFont[Scale=1,Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]{texgyreheros}",
        r"\providecommand{\heiti}{\CJKfamily{zhhei}}",
        r"\newCJKfontfamily\BookCaptionFont[Path=fonts/,AutoFakeBold=2]{caption.ttf}",
        r"\newfontfamily\BookUnicodeFont[Path=fonts/,AutoFakeBold=2]{caption.ttf}",
        r"\newCJKfontfamily\BookExampleAnswerCJKFont[Scale=1]{FandolFang-Regular.otf}",
        r"\newCJKfontfamily\BookSourceKaiFont[Scale=1,AutoFakeBold=2]{FandolKai-Regular.otf}",
        font_commands(renderer.native_code),
        r"\usepackage{book-style}",
        color_definitions(validate_colors(config.get('block_colors', {}))),
        r'\colorlet{BookExampleInk}{BookColor' + validate_colors(config['block_colors'])['example'][1:] + '}' if config.get('block_colors', {}).get('example') else '',
        r'\renewcommand{\BookExampleQuestionFont}{\BookCaptionFont}',
        r'\renewcommand{\BookExampleAnswerFont}{\normalfont\rmfamily\BookExampleAnswerCJKFont}',
        r'\AtBeginDocument{' + body_spread + r'\fontsize{' + f'{body:g}' + 'pt}{' + f'{body * 1.56:g}' + r'pt}\selectfont}',
        r'\renewcommand{\BookFootnoteFont}{\normalfont\BookCaptionFont\fontsize{' + f'{body*.8:g}' + 'pt}{' + f'{body*1.12:g}' + r'pt}\selectfont}',
        renderer.heading_layout.tex_setup(),
        r"\pdfstringdefDisableCommands{\def\hypertarget#1#2{#2}\def\BookHeadingGap{ }}",
        "\\renewcommand{\\BookFooter}{" + escape(title + ("　" + author if author else "")) + "}",
        "\\hypersetup{pdftitle={" + escape(title) + "},pdfauthor={" + escape(author) + "}}",
        r"\begin{document}",
        '\n'.join(r'\BookDeclareFootnote{' + note['id'] + '}{' + note['marker']['style'] + '}'
                  for note in sorted((n for n in renderer.page_footnotes if n['status']=='matched'),
                                     key=lambda n: n['reference']['edited_lo'])),
        r"\pagestyle{empty}" if sample_mode else (r"\mainmatter" if renderer.body_excerpt else r"\frontmatter"),
        r"\tableofcontents" if not sample_mode and config.get('publication_scope','book') != 'excerpt'
            and renderer.toc_position is None and any(o['kind'] in HEADINGS for o in registry) else "",
        "\n".join(inputs), r"\end{document}", ""])
    (directory / "main.tex").write_text(preamble, encoding="utf-8")
    (directory / "README.md").write_text("# 编译\n\n安装 XeLaTeX、latexmk、Noto Serif/Sans CJK SC 后，在本目录运行：\n\n```bash\nlatexmk -xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex\n```\n\n模板固定于 ElegantBook v4.7；中文楷体字体与授权随工程提供。结构与疑点报告位于上一级 reports/。\n", encoding="utf-8")
    audit = {"source_units": index.prefix[-1], "accounted_units": sum(v["end"] - v["start"] for v in renderer.ledger),
             "coverage_complete": True, "ledger": renderer.ledger, "anchors": renderer.anchors,
             "source_anchors": renderer.source_anchors,
             "toc_source_position": renderer.toc_position,
             "publication_scope": config.get('publication_scope','book'),
             "heading_layout": renderer.heading_layout.describe(),
             "heading_levels": [{'anchor':o['anchor'],'level':renderer.heading_layout.level(o),
                                  'lo':o['lo'],'hi':o['hi'],'standalone':renderer.heading_layout.standalone(o)}
                                 for o in registry if o['kind'] in HEADINGS],
             "link_targets": renderer.link_targets, "assets": renderer.assets, "issues": renderer.issues,
             "external_links": renderer.rendered_external_links,
             "tex_compatibility":renderer.tex_compatibility,"source_order_layout":renderer.source_order_layout}
    audit['footnotes'] = renderer.rendered_footnotes
    from book_pipeline.publishing.project_assets import asset_manifest
    audit['asset_files'] = asset_manifest(directory, renderer.assets)
    save(directory.parent / "reports/coverage.json", audit)
    return audit
