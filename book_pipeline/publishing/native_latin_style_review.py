"""Review Latin formula font counts against native glyphs; never rewrite TeX."""
from collections import Counter, defaultdict
import re

from book_pipeline.ingestion.math_fonts import GREEK


def tex_latin_styles(formula):
    """Interpret a bounded TeX subset, abstaining on macros or font ambiguity."""
    tokens = re.findall(r'%[^\n]*|\\[A-Za-z]+|\\.|[{}]|[^\\{}%]+', formula)
    counts = Counter()
    environments = []
    styles = {'mathrm': 'upright', 'mathbf': 'bold_upright',
              'mathsf': 'sans_upright',
              'mathit': 'italic', 'mathnormal': 'italic',
              'boldsymbol': 'bold_italic', 'bm': 'bold_italic'}
    hidden = {'text', 'operatorname', 'tag'}
    transparent = set(GREEK) | set(('frac sqrt hat widehat bar overline underline '
        'left right sum prod int log ln exp min max lim infty cdot times '
        'partial nabla leq geq neq in notin mid bullet quad qquad limits '
        'nolimits big Big bigg Bigg bigl bigr Bigl Bigr ldots cdots textstyle').split())

    def group(pos, style='italic', nested=False, styled=False, skip=False):
        while pos < len(tokens):
            token = tokens[pos]; pos += 1
            if token.startswith('%'):
                continue
            if token == '}':
                if not nested: raise ValueError('unmatched group')
                return pos
            if token == '{':
                pos = group(pos, style, True, styled, skip)
            elif token.startswith('\\'):
                name = token[1:]
                if name == 'underset':
                    # Optimization parameters are math, whereas the upright
                    # argmin/argmax label is an operator, not Latin variables.
                    # Accept only bounded operator spellings; an arbitrary underset
                    # can introduce unfamiliar math or change font semantics.
                    while pos < len(tokens) and tokens[pos].isspace(): pos += 1
                    if pos == len(tokens) or tokens[pos] != '{':
                        raise ValueError('unbraced optimization parameter')
                    pos = group(pos+1, style, True, styled, skip)
                    while pos < len(tokens) and tokens[pos].isspace(): pos += 1
                    tail = ''.join(tokens[pos:])
                    operator = re.match(
                        r'\{\s*(?:\\(?:mathrm|operatorname)\s*\{\s*(?:argmin|argmax|min|max)\s*\}'
                        r'|\\arg\s*\\(?:min|max)\b)\s*\}', tail)
                    if not operator:
                        raise ValueError('unsupported underset operator')
                    remaining = len(operator[0])
                    while remaining:
                        remaining -= len(tokens[pos]); pos += 1
                        if remaining < 0:
                            raise ValueError('partial operator token')
                elif name in styles or name in hidden or name in {'begin', 'end'}:
                    if (name == 'operatorname' and pos < len(tokens)
                            and tokens[pos].strip() == '*'):
                        pos += 1
                    while pos < len(tokens) and tokens[pos].isspace(): pos += 1
                    if pos == len(tokens) or tokens[pos] != '{':
                        raise ValueError('unbraced command')
                    if name in {'begin', 'end'}:
                        if (pos+2 >= len(tokens) or tokens[pos] != '{'
                                or tokens[pos+1] not in {'aligned', 'bmatrix'}
                                or tokens[pos+2] != '}'):
                            raise ValueError('unsupported environment')
                        environment = tokens[pos+1]
                        if name == 'begin':
                            environments.append(environment)
                        elif not environments or environments.pop() != environment:
                            raise ValueError('unmatched environment')
                        pos += 3
                    else:
                        if name in styles and styled:
                            raise ValueError('nested font switches')
                        pos = group(pos+1, styles.get(name, style), True,
                                    styled or name in styles, skip or name in hidden)
                elif name not in transparent and name not in {'\\', ',', ';', ':', '!', ' ', '{', '}', '|'}:
                    raise ValueError('unsupported command')
            elif not skip:
                counts.update((letter, style) for letter in re.findall('[A-Za-z]', token))
        if nested: raise ValueError('unclosed group')
        return pos

    try:
        group(0)
        if environments:
            raise ValueError('unclosed environment')
    except ValueError:
        return None
    return counts


def isolated_native_letters(spans, clip):
    """Keep single-letter tokens, excluding operator words and clipped glyphs."""
    for span in spans:
        chars = span['chars']
        text = ''.join(c['c'] for c in chars)
        # Native character strings can contain ligatures; map text offsets
        # back to glyphs rather than assuming every glyph has one codepoint.
        offsets, offset = {}, 0
        for char in chars:
            if len(char['c']) == 1: offsets[offset] = char
            offset += len(char['c'])
        for match in re.finditer(r'(?<![A-Za-z])[A-Za-z](?![A-Za-z])', text):
            char = offsets.get(match.start())
            if char and clip.contains(char['bbox']):
                yield dict(symbol=char['c'], font=span['font'], bbox=list(char['bbox']))


def native_named_function_styles(formula, spans, clip):
    """Compare complete, explicitly styled function names in a display box.

    Single-letter counts deliberately exclude operator words. Check those
    words separately, requiring equal complete-name counts, contained native
    glyphs and known fonts. This is aggregate review evidence, not a proposed
    replacement or an identification of a particular mixed-style occurrence.
    """
    if tex_latin_styles(formula) is None:
        return []
    # Use the same token boundaries as the bounded TeX reader: an escaped
    # percent is a command, while a comment cannot introduce a visible call.
    formula = ''.join(token for token in re.findall(
        r'%[^\n]*|\\[A-Za-z]+|\\.|[{}]|[^\\{}%]+', formula)
        if not token.startswith('%'))
    # A size-only group around a complete function head leaves its font and
    # call intact. Normalize this review view after the full TeX validation;
    # keep the argument outside, where it may use a smaller script size.
    formula = re.sub(
        r'\{\s*\\textstyle\s*(\\(?:mathrm|mathbf|mathsf|mathit)\s*'
        r'\{\s*[A-Za-z]{2,24}\s*\})\s*\}', r'\1', formula)
    styles = {'mathrm': 'upright', 'text': 'upright', 'operatorname': 'upright',
              'mathsf': 'sans_upright',
              'mathbf': 'bold_upright', 'mathit': 'italic',
              'boldsymbol': 'bold_italic', 'bm': 'bold_italic'}
    pattern = re.compile(
        r'\\(mathrm|text|operatorname|mathbf|mathit|boldsymbol|bm|mathsf)\s*'
        r'\{\s*([A-Za-z]{2,24})\s*\}\s*'
        r'(?:_\s*(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9])\s*)?'
        r'(?:\\left\s*)?\[')
    tex = defaultdict(Counter)
    def parents_at(position):
        parents = []
        for token in re.finditer(r'\\([A-Za-z]+)\*?\s*\{|[{}]', formula[:position]):
            if token[0] == '}':
                if parents: parents.pop()
            else:
                parents.append(token[1])
        return parents

    for match in pattern.finditer(formula):
        parents = parents_at(match.start())
        if any(parent in styles for parent in parents):
            return []  # An enclosing font/text command changes the semantics.
        tex[match[2]][styles[match[1]]] += 1
    # A starred operator explicitly owns its limits, even when the limit is
    # a set expression. Keep a bold name inside that operator intact.
    for match in re.finditer(
            r'(?<!\\)\\operatorname\*\s*\{\s*(?:\\mathbf\s*\{\s*'
            r'([A-Za-z]{2,24})\s*\}|([A-Za-z]{2,24}))\s*\}', formula):
        if any(parent in styles for parent in parents_at(match.start())):
            return []
        tex[match[1] or match[2]]['bold_upright' if match[1] else 'upright'] += 1
    # Built-in extrema remain operators with arbitrary subscript expressions.
    # Their letters are upright even inside boldsymbol; do not treat them as
    # three independent variables or require the limit to be a simple token.
    for match in re.finditer(r'(?<!\\)\\(min|max)(?![A-Za-z])', formula):
        parents = parents_at(match.start())
        if any(parent in {'text', 'operatorname'} for parent in parents):
            continue
        fonts = [parent for parent in parents if parent in styles]
        if fonts and fonts != ['boldsymbol'] and fonts != ['bm']:
            return []
        tex[match[1]]['bold_upright' if fonts else 'upright'] += 1
    result = []
    for name, counts in sorted(tex.items()):
        native, glyphs, uncertain = Counter(), [], False
        for span in spans:
            chars = span['chars']
            # Ligatures or damaged encodings cannot establish full-name ink.
            if any(len(c['c']) != 1 for c in chars):
                continue
            text = ''.join(c['c'] for c in chars)
            for match in re.finditer(r'(?<![A-Za-z])'+re.escape(name)+r'(?![A-Za-z])', text):
                word = chars[match.start():match.end()]
                if not all(clip.contains(c['bbox']) for c in word):
                    continue
                font = re.sub(r'^[A-Z]{6}\+', '', span['font'])
                style = ('bold_upright' if re.fullmatch(r'CMBX\d+|LMRoman\d+-Bold', font) else
                         'upright' if re.fullmatch(r'CMR\d+|LMRoman\d+-Regular', font) else
                         'bold_italic' if re.fullmatch(r'CMMIB\d+|LMRoman\d+-BoldItalic', font) else
                         'italic' if re.fullmatch(r'CMMI\d+|LMRoman\d+-Italic', font) else
                         'sans_upright' if re.fullmatch(r'CMSS\d+|LMSans\d+-Regular', font) else None)
                uncertain |= style is None
                native[style] += 1
                glyphs.extend(dict(symbol=c['c'], font=span['font'], bbox=list(c['bbox']))
                              for c in word)
        if not uncertain and sum(native.values()) == sum(counts.values()) and native != counts:
            result.append(dict(name=name, native_count=sum(native.values()),
                               tex_count=sum(counts.values()), native_styles=dict(native),
                               tex_styles=dict(counts), native_glyphs=glyphs))
    return result


def native_latin_style_mismatches(formula, spans, clip):
    """Require complete per-letter counts and known fonts, report evidence only.

    Counts cannot identify a particular occurrence in mixed-style formulas.
    The caller must restrict this comparison to display boxes, where prose
    elsewhere in a paragraph cannot supply coincidentally matching letters.
    """
    tex = tex_latin_styles(formula)
    if tex is None:
        return [], []
    glyphs = list(isolated_native_letters(spans, clip))
    native, unknown = Counter(), set()
    by_symbol = defaultdict(list)
    for glyph in glyphs:
        font = re.sub(r'^[A-Z]{6}\+', '', glyph['font'])
        style = ('bold_italic' if re.fullmatch(r'CMMIB\d+|LMRoman\d+-BoldItalic', font) else
                 'italic' if re.fullmatch(r'CMMI\d+|LMRoman\d+-Italic', font) else
                 'bold_upright' if re.fullmatch(r'CMBX\d+|LMRoman\d+-Bold', font) else
                 'upright' if re.fullmatch(r'CMR\d+|LMRoman\d+-Regular', font) else
                 'sans_upright' if re.fullmatch(r'CMSS\d+|LMSans\d+-Regular', font) else None)
        if style is None:
            unknown.add(glyph['symbol'])
        else:
            native[glyph['symbol'], style] += 1
        by_symbol[glyph['symbol']].append(glyph)
    rows = []
    for symbol in sorted(by_symbol):
        a = {style: count for (letter, style), count in native.items() if letter == symbol}
        b = {style: count for (letter, style), count in tex.items() if letter == symbol}
        if symbol not in unknown and sum(a.values()) == sum(b.values()) and a != b:
            rows.append(dict(symbol=symbol, native_count=sum(a.values()),
                             tex_count=sum(b.values()), native_styles=a, tex_styles=b))
    return rows, [g for g in glyphs if g['symbol'] in {r['symbol'] for r in rows}]


def native_inline_latin_style_issues(index, corrections=()):
    """Compare complete inline groups, never each paragraph-sized math box.

    An inline leaf often shares its box with every other leaf in the paragraph.
    Require a common box, supported TeX, and complete per-letter native counts.
    A letter also present in prose is ambiguous and cannot establish a style
    mismatch. This produces review evidence only, including captions.
    """
    from pathlib import Path
    from book_pipeline.ingestion.source import corrected_content
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption', 'table_caption',
             'aside_text', 'page_footnote'}
    pages = defaultdict(list)
    for positions in index.groups.values():
        atoms = [index.atoms[n] for n in positions]
        if (not any(a['kind'] == 'math' for a in atoms)
                or any(a['kind'] not in {'text', 'math'} or a['role'] not in roles
                       or not a.get('bbox') or a['bbox'] != atoms[0].get('bbox')
                       or a['page'] != atoms[0]['page'] for a in atoms)):
            continue
        text = ' '.join(corrected_content(a, edits[a['id']])
                        for a in atoms if a['kind'] == 'text')
        formula = ' '.join(corrected_content(a, edits[a['id']])
                           for a in atoms if a['kind'] == 'math')
        literal = set(re.findall(r'(?<![A-Za-z0-9])([A-Za-z])(?![A-Za-z0-9])', text))
        pages[atoms[0]['page']].append((atoms, formula, literal))
    import pymupdf
    result = []
    with pymupdf.open(source) as pdf:
        for number, groups in sorted(pages.items()):
            page = pdf[number]
            spans = [s for b in page.get_text('rawdict',
                         flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)['blocks']
                     for l in b.get('lines', []) if tuple(l.get('dir', (1, 0))) == (1, 0)
                     for s in l['spans']]
            for atoms, formula, literal in groups:
                clip = pymupdf.Rect(*(v*(page.rect.width if n % 2 == 0 else page.rect.height)
                                     for n, v in enumerate(atoms[0]['bbox']))) + (-.6, -.6, .6, .6)
                rows, glyphs = native_latin_style_mismatches(formula, spans, clip)
                rows = [r for r in rows if r['symbol'] not in literal]
                if rows:
                    symbols = {r['symbol'] for r in rows}
                    result.append(dict(page=number+1, group=atoms[0]['group'],
                        atoms=[a['id'] for a in atoms if a['kind'] == 'math'],
                        reason='possible_inline_latin_math_style_mismatch', formula=formula,
                        style_mismatches=rows, bbox=list(atoms[0]['bbox']),
                        native_glyphs=[g for g in glyphs if g['symbol'] in symbols]))
                cases, case_glyphs = native_latin_case_mismatches(formula, spans, clip)
                # Either spelling in prose makes the whole case pair ambiguous.
                cases = [r for r in cases if r['letter'] not in {s.lower() for s in literal}]
                if cases:
                    letters = {r['letter'] for r in cases}
                    result.append(dict(page=number+1, group=atoms[0]['group'],
                        atoms=[a['id'] for a in atoms if a['kind'] == 'math'],
                        reason='possible_inline_latin_math_case_mismatch', formula=formula,
                        case_mismatches=cases, bbox=list(atoms[0]['bbox']),
                        native_glyphs=[g for g in case_glyphs if g['symbol'].lower() in letters]))
    return result


def native_latin_case_mismatches(formula, spans, clip):
    """Report case counts only when the complete case pair has native evidence.

    Upper/lower counts are separate from font style: matching only the exact
    spelling silently misses an O substituted for o. Equal combined counts do
    not identify which occurrence is wrong, so this never rewrites a formula.
    """
    styles = tex_latin_styles(formula)
    if styles is None:
        return [], []
    tex = Counter()
    for (symbol, _), count in styles.items():
        tex[symbol] += count
    glyphs = list(isolated_native_letters(spans, clip))
    native, unknown = Counter(), set()
    for g in glyphs:
        font = re.sub(r'^[A-Z]{6}\+', '', g['font'])
        # A standalone roman article "a" in the English prose must not
        # supply a missing matrix A. Restrict case evidence to dedicated
        # Computer Modern math letters (including established bold vectors).
        if re.fullmatch(r'CM(?:MI(?:B)?|BX)\d+', font):
            native[g['symbol']] += 1
        else:
            unknown.add(g['symbol'].lower())
    rows = []
    for letter in sorted({s.lower() for s in native} - unknown):
        pair = [letter, letter.upper()]
        a = {s: native[s] for s in pair if native[s]}
        b = {s: tex[s] for s in pair if tex[s]}
        if sum(a.values()) == sum(b.values()) and a != b:
            rows.append(dict(letter=letter, native_cases=a, tex_cases=b,
                             native_count=sum(a.values()), tex_count=sum(b.values())))
    return rows, [g for g in glyphs if g['symbol'].lower() in {r['letter'] for r in rows}]
