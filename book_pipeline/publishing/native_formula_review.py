"""Compare simple formula terms and scripts with native PDF glyph evidence.

This is a review diagnostic, never a transcription or an automatic correction.
Outlined letters, damaged encodings and incomplete source boxes can all explain
a mismatch. Agreement does not establish that the formula is correct.
"""
from collections import Counter, defaultdict
from pathlib import Path
import re

from book_pipeline.ingestion.source import corrected_content

REVIEW_METHOD = 'native_radical_scripts_weight_styles_domains_closing_scripts_and_case_v20'
REVIEW_LIMITS = ('Only single ASCII-letter radicands; native glyphs within the saved '
                 'formula box may be incomplete. Each candidate requires original-page '
                 'comparison. Letter subscripts are checked only in display formulas '
                 'with adjacent dedicated TeX math spans and simple TeX scripts; '
                 'inline boxes can cover whole paragraphs and are excluded. '
                 'Display Greek weight is checked in formula boxes with matching '
                 'native/TeX symbol counts and recognized Computer Modern math '
                 'fonts. Individual inline boxes and unknown font switches are excluded. '
                 'Greek candidates include each native glyph font and page-point box; '
                 'their extraction order is evidence, not a TeX replacement order. '
                 'Inline Greek weight compares all math leaves in one complete '
                 'prose/caption or explicit algorithm block, with contained leaf boxes and equal symbol '
                 'counts; Greek symbols also present literally in prose are excluded. '
                 'Bundled figure captions require an explicit contiguous common caption '
                 'box outside the image and all other caption boxes. '
                 'Micro-sign and ohm-sign encodings share Greek mu/omega counts; '
                 'Starred operator labels are excluded from Greek counts. '
                 'evidence retains the original encoded symbol. '
                 'Complex notation may be missed. '
                 'Latin style candidates use a bounded TeX subset, isolated native '
                 'letters, known Computer Modern/Latin Modern fonts and equal '
                 'per-letter display-box counts; mixed occurrences still require review. '
                 'Explicit multi-letter bracketed function names are compared separately '
                 'using equal complete-name display counts and contained known-font glyphs. '
                 'Built-in min/max and starred named operators include complex limits and weight; '
                 'bounded Latin style parsing also accepts balanced bmatrix environments. '
                 'Inline Latin styles compare complete common-box groups, excluding '
                 'letters also present literally in prose; individual inline boxes '
                 'cannot establish a style mismatch. '
                 'Inline Latin case candidates compare complete case-pair counts '
                 'with known fonts; either spelling in prose excludes the pair. '
                 'Optimization-domain arguments require one native min/max and a '
                 'complete centered small bracket pair below it; a bounded search '
                 'below the saved box separately flags cropped arguments without '
                 'changing its geometry. Only missing '
                 'bracketed arguments are flagged, never inferred or corrected. '
                 'A closing-bracket i script is flagged only when every native i '
                 'in the complete display is a CMEX delimiter encoding, with '
                 'enough matching encoded closers and no other TeX i. '
                 'Gradient operand/subscript boundaries require a complete two-vector '
                 'TeX subscript, one native CMSY nabla, an adjacent small lowered '
                 'CMBX first vector and a full-size baseline CMBX second vector. '
                 'No candidate is a correction or a quality verdict.')

from book_pipeline.ingestion.math_fonts import (
    tex_greek_weight as _tex_greek_weight, native_greek_weight_mismatches,
    canonical_greek)


def _greek_weight_mismatches(formula, spans, clip):
    # Keep unknown fonts in the clipped evidence so they cannot accidentally
    # turn a partial native count into a complete scalar/vector comparison.
    clipped = [dict(font=span['font'], text=''.join(
        char['c'] for char in span['chars'] if clip.contains(char['bbox'])))
        for span in spans]
    return native_greek_weight_mismatches(formula, clipped)


def _missing_greek_weight(formula, spans, clip):
    return [row for row in _greek_weight_mismatches(formula, spans, clip)
            if row['native_bold_count'] > row['tex_bold_count']]


def _greek_glyph_evidence(spans, clip, symbols):
    """Locate every occurrence, including regular neighbors of bold glyphs.

    Counts alone cannot identify which occurrence needs review in a mixed
    scalar/vector formula. Keep PDF extraction order and original fonts/boxes;
    neither that order nor font evidence authorizes an automatic replacement.
    """
    return [dict(symbol=canonical_greek(char['c']), native_symbol=char['c'], font=span['font'],
                 bbox=list(char['bbox']))
            for span in spans for char in span['chars']
            if canonical_greek(char['c']) in symbols
            and clip.contains(char['bbox'])]


def native_inline_greek_weight_issues(index, corrections=()):
    """Review whole inline blocks, including leaves with narrower line boxes.

    A line-sized math box cannot supply evidence about all occurrences in a
    paragraph. Use the common parent block only when every leaf has consistent
    geometry, and compare the complete group without assigning individual
    glyphs to formulas. Literal prose symbols remain ambiguous.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    from book_pipeline.ingestion.math_fonts import GREEK
    edits, pages = defaultdict(list), defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption', 'table_caption',
             'aside_text', 'page_footnote'}
    from book_pipeline.publishing.caption_math_review import inline_review_groups
    for atoms in inline_review_groups(index):
        algorithm = all(a.get('role') == 'algorithm_body'
                        and a.get('block_type') == 'code' for a in atoms)
        if (not any(a['kind'] == 'math' for a in atoms)
                or any(a['kind'] not in {'text', 'math'} or (a['role'] not in roles and not algorithm)
                       or not a.get('bbox') or a['page'] != atoms[0]['page']
                       for a in atoms)):
            continue
        parent = atoms[0].get('block_bbox') or atoms[0]['bbox']
        if (len(parent) != 4 or not 0 <= parent[0] < parent[2] <= 1
                or not 0 <= parent[1] < parent[3] <= 1
                or any((a.get('block_bbox') or a['bbox']) != parent
                       or len(a['bbox']) != 4
                       or not (parent[0]-.003 <= a['bbox'][0] < a['bbox'][2] <= parent[2]+.003
                               and parent[1]-.003 <= a['bbox'][1] < a['bbox'][3] <= parent[3]+.003)
                       for a in atoms)):
            continue
        text = ''.join(corrected_content(a, edits[a['id']])
                       for a in atoms if a['kind'] == 'text')
        literal = set(canonical_greek(text)) & set(GREEK.values())
        formula = ' '.join(corrected_content(a, edits[a['id']])
                           for a in atoms if a['kind'] == 'math')
        if not any(c in canonical_greek(formula) for c in GREEK.values()) and not any(
                re.search(r'\\'+name+r'(?![A-Za-z])', formula) for name in GREEK):
            continue
        pages[atoms[0]['page']].append((atoms, parent, formula, literal))
    if not pages:
        return []
    import pymupdf
    result = []
    with pymupdf.open(source) as pdf:
        for number, groups in sorted(pages.items()):
            page = pdf[number]
            spans = [s for b in page.get_text('rawdict',
                         flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)['blocks']
                     for l in b.get('lines', []) if tuple(l.get('dir', (1, 0))) == (1, 0)
                     for s in l['spans']]
            for atoms, parent, formula, literal in groups:
                clip = pymupdf.Rect(*(v*(page.rect.width if n % 2 == 0 else page.rect.height)
                                     for n, v in enumerate(parent))) + (-.6, -.6, .6, .6)
                rows = [r for r in _greek_weight_mismatches(formula, spans, clip)
                        if r['symbol'] not in literal]
                if rows:
                    result.append(dict(page=number+1, group=atoms[0]['group'],
                        atoms=[a['id'] for a in atoms if a['kind'] == 'math'],
                        reason='possible_inline_greek_math_weight_mismatch', formula=formula,
                        weight_mismatches=rows, bbox=list(parent),
                        native_glyphs=_greek_glyph_evidence(spans, clip,
                            {r['symbol'] for r in rows})))
    return result


def _letter_subscripts(spans, *, first_only=False):
    """Yield simple native letter pairs only with independent script geometry."""
    for n, (base, script) in enumerate(zip(spans, spans[1:])):
        if first_only and n:
            break
        letter, suffix = base['text'].strip(), script['text'].strip()
        font = re.sub(r'^[A-Z]{6}\+', '', base.get('font', ''))
        script_font = re.sub(r'^[A-Z]{6}\+', '', script.get('font', ''))
        if not (re.fullmatch(r'[A-Za-z]', letter) and re.fullmatch(r'[A-Za-z]', suffix)
                and re.fullmatch(r'CM(?:BX|MI(?:B)?)\d+', font)
                and re.fullmatch(r'CMMI\d+', script_font)
                and base.get('color') == script.get('color')
                and 0 < script['size'] < .8*base['size']):
            continue
        shift = script['origin'][1]-base['origin'][1]
        gap = script['bbox'][0]-base['bbox'][2]
        following = spans[n+2] if n+2 < len(spans) else None
        if (following and following['size'] <= script['size']*1.15
                and abs(following['origin'][1]-script['origin'][1]) < .3*script['size']
                and -.1*base['size'] <= following['bbox'][0]-script['bbox'][2] < .4*base['size']):
            # The first letter of k+1 or K-1 is not a complete subscript.
            continue
        if (.08*base['size'] < shift < .5*base['size']
                and -.1*base['size'] <= gap < .3*base['size']):
            yield letter, suffix


def _tex_formula_letters(formula):
    # Unwrap only simple font groups; do not interpret arbitrary TeX or text.
    plain = formula
    for _ in range(3):
        plain = re.sub(r'\\(?:mathbf|boldsymbol|mathit|mathrm)\s*\{([^{}]*)\}', r' \1 ', plain)
    plain = re.sub(r'\\(?:text|operatorname|tag)\s*\{[^{}]*\}', '', plain)
    plain = plain.replace(r'\\', ' ')
    plain = re.sub(r'\\[A-Za-z]+', ' ', plain)
    return plain


def _tex_letter_subscripts(formula):
    plain = _tex_formula_letters(formula)
    return Counter((base, a or b) for base, a, b in re.findall(
        r'([A-Za-z])\s*(?:\^\s*(?:\{[^{}]*\}|[A-Za-z0-9])\s*)?'
        r'_\s*(?:\{\s*([A-Za-z])\s*\}|([A-Za-z]))', plain))


def _closing_script_mismatch(formula, spans, clip):
    """Expose a delimiter encoding copied as a script; never delete it.

    CMEX10's extracted `i` represents a large right square bracket. Count
    agreement alone cannot assign glyphs to individual rows, so abstain when
    another native/TeX i could be a real variable or when a glyph is cropped.
    """
    scripts = re.findall(r'\]\s*_\s*(?:\{\s*i\s*\}|i(?![A-Za-z]))', formula)
    plain = re.sub(r'\\(?:begin|end)\s*\{[^{}]*\}', '', formula)
    if not scripts or _tex_formula_letters(plain).count('i') != len(scripts):
        return None
    glyphs = [dict(symbol='i', font=s['font'], bbox=list(c['bbox']))
              for s in spans for c in s['chars']
              if c['c'] == 'i' and clip.intersects(c['bbox'])]
    if (len(glyphs) < len(scripts) or any(
            re.sub(r'^[A-Z]{6}\+', '', g['font']) != 'CMEX10'
            or not clip.contains(g['bbox']) for g in glyphs)):
        return None
    return dict(script='i', tex_count=len(scripts), native_letter_count=0,
                encoded_closer_count=len(glyphs), native_glyphs=glyphs)


def _gradient_subscript_operand_mismatch(formula, spans, clip):
    """A gradient operand may have been swallowed by its subscript; review only.

    Match a complete two-vector subscript, then require a unique native nabla,
    its small lowered first vector and its full-size baseline second vector.
    Mixed derivatives, repeated nablas and unrecognized fonts cannot prove
    this boundary. Never infer a replacement from the TeX pattern alone.
    """
    match = re.fullmatch(
        r'\s*\\nabla\s*_\s*\{\s*\\mathbf\s*\{\s*([A-Za-z])\s*\}'
        r'\s*\\mathbf\s*\{\s*([A-Za-z])\s*\}\s*\}\s*', formula)
    if not match or match[1] == match[2]:
        return
    import pymupdf
    glyphs = [dict(symbol=c['c'], font=s['font'], size=s['size'],
                   origin=c['origin'], bbox=c['bbox'])
              for s in spans for c in s.get('chars', [])
              if c['c'].strip() and clip.contains(pymupdf.Point(
                  (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2))]
    nablas = [g for g in glyphs if g['symbol'] == '∇']
    if len(nablas) != 1:
        return
    nabla, = nablas
    if not re.fullmatch(r'(?:[A-Z]{6}\+)?CMSY\d+', nabla['font']):
        return
    size = nabla['size']
    if size <= 0:
        return
    following = sorted((g for g in glyphs
        if nabla['bbox'][2]-.1*size <= g['bbox'][0] < nabla['bbox'][2]+2*size
        and abs(g['origin'][1]-nabla['origin'][1]) < .5*size),
        key=lambda g: g['bbox'][0])
    if len(following) < 2:
        return
    subscript, operand = following[:2]
    if (subscript['symbol'] != match[1] or operand['symbol'] != match[2]
            or not all(re.fullmatch(r'(?:[A-Z]{6}\+)?CMBX\d+', g['font'])
                       for g in (subscript, operand))
            or not (.5*size < subscript['size'] < .8*size
                    and .9*size < operand['size'] < 1.1*size
                    and .08*size < subscript['origin'][1]-nabla['origin'][1] < .4*size
                    and abs(operand['origin'][1]-nabla['origin'][1]) < .05*size
                    and -.1*size <= subscript['bbox'][0]-nabla['bbox'][2] < .25*size
                    and -.1*size <= operand['bbox'][0]-subscript['bbox'][2] < .25*size)):
        return
    return dict(subscript=match[1], baseline_operand=match[2],
                native_glyphs=[nabla, subscript, operand])


def native_formula_issues(index, corrections=()):
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits, pages = defaultdict(list), defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    for atom in index.atoms:
        if (atom['kind'] not in {'math', 'display_math'} or not atom.get('bbox')
                or atom['role'] in {'code', 'code_body', 'image_body', 'chart_body',
                                    'header', 'footer', 'page_number'}):
            continue
        formula = corrected_content(atom, edits[atom['id']])
        variables = sorted(set(re.findall(r'(?<!\\)\\sqrt\s*\{\s*([A-Za-z])\s*\}', formula)))
        pages[atom['page']].append((atom, formula, variables))
    if not pages:
        return []
    import pymupdf
    result = []
    with pymupdf.open(source) as pdf:
        for number, atoms in sorted(pages.items()):
            page = pdf[number]
            raw = page.get_text('rawdict')
            chars = [c for b in raw['blocks'] for l in b.get('lines', [])
                     if tuple(l.get('dir', (1, 0))) == (1, 0)
                     for s in l['spans'] for c in s['chars']]
            math_spans = [s for b in raw['blocks'] for l in b.get('lines', [])
                          if tuple(l.get('dir', (1, 0))) == (1, 0) for s in l['spans']]
            pairs = []
            for block in raw['blocks']:
                for line in block.get('lines', []):
                    if tuple(line.get('dir', (1, 0))) != (1, 0):
                        continue
                    spans = [dict(s, text=''.join(c['c'] for c in s['chars']))
                             for s in line['spans']]
                    spans = [s for s in spans if s['text'].strip()]
                    for n, (base, script) in enumerate(zip(spans, spans[1:])):
                        for pair in _letter_subscripts(spans[n:n+3], first_only=True):
                            points = [pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                                   (c['bbox'][1]+c['bbox'][3])/2)
                                      for s in (base, script) for c in s['chars']
                                      if c['c'].strip()]
                            pairs.append((pair, points))
            for atom, formula, variables in atoms:
                box = pymupdf.Rect(*(v*(page.rect.width if n % 2 == 0 else page.rect.height)
                                        for n, v in enumerate(atom['bbox'])))
                clip = box+(-.6, -.6, .6, .6)
                gradient = _gradient_subscript_operand_mismatch(formula, math_spans, clip)
                if gradient:
                    result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_gradient_operand_inside_subscript',
                        formula=formula, bbox=list(atom['bbox']), **gradient))
                native = (Counter(pair for pair, points in pairs
                                  if all(clip.contains(point) for point in points))
                          if atom['kind'] == 'display_math' else Counter())
                current = _tex_letter_subscripts(formula)
                # A split native k+1 or t,t-1 can resemble a simple k or t.
                # Abstain for that base/letter when current TeX is complex.
                complex_pairs = set(re.findall(
                    r'([A-Za-z])\s*(?:\^\s*(?:\{[^{}]*\}|[A-Za-z0-9])\s*)?'
                    r'_\s*\{\s*([A-Za-z])\s*[^}\s]', _tex_formula_letters(formula)))
                absent = [dict(base=a, subscript=b, native_count=count,
                               tex_count=current[(a, b)])
                          for (a, b), count in sorted(native.items())
                          if current[(a, b)] < count and (a, b) not in complex_pairs]
                missing = []
                observed = ''
                if variables or absent:
                    observed = ''.join(c['c'] for c in chars if clip.contains(pymupdf.Point(
                        (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2)))
                # A blank box supplies no glyph evidence at all.
                missing = [v for v in variables if v not in observed]
                if observed.strip() and missing:
                    result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_unobserved_radical_variable', formula=formula,
                        missing_variables=missing, observed_text=observed, bbox=list(atom['bbox'])))
                if absent:
                    result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_missing_letter_subscript', formula=formula,
                        missing_subscripts=absent, observed_text=observed, bbox=list(atom['bbox'])))
                weight = (_greek_weight_mismatches(formula, math_spans, clip)
                          if atom['kind'] == 'display_math' else [])
                missing_weight = [r for r in weight if r['native_bold_count'] > r['tex_bold_count']]
                excess_weight = [r for r in weight if r['native_bold_count'] < r['tex_bold_count']]
                if missing_weight:
                    result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_missing_bold_greek_symbol', formula=formula,
                        missing_bold_symbols=missing_weight, bbox=list(atom['bbox']),
                        native_glyphs=_greek_glyph_evidence(math_spans, clip,
                            {row['symbol'] for row in missing_weight})))
                if excess_weight:
                    result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_excess_bold_greek_symbol', formula=formula,
                        excess_bold_symbols=excess_weight, bbox=list(atom['bbox']),
                        native_glyphs=_greek_glyph_evidence(math_spans, clip,
                            {row['symbol'] for row in excess_weight})))
                if atom['kind'] == 'display_math':
                    closing_script = _closing_script_mismatch(formula, math_spans, clip)
                    if closing_script:
                        result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                            reason='possible_delimiter_encoding_as_letter_subscript',
                            formula=formula, bbox=list(atom['bbox']), **closing_script))
                    from book_pipeline.publishing.optimization_domains import missing_domain_arguments, cropped_domain_arguments
                    domains = missing_domain_arguments(formula, math_spans, clip)
                    reason = 'possible_missing_optimization_domain_arguments'
                    if not domains:
                        domains = cropped_domain_arguments(formula, math_spans, clip)
                        reason = 'possible_cropped_optimization_domain_arguments'
                    if domains:
                        result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                            reason=reason,
                            formula=formula, domains=domains, bbox=list(atom['bbox'])))
                    from book_pipeline.publishing.native_latin_style_review import native_latin_style_mismatches
                    styles, glyphs = native_latin_style_mismatches(formula, math_spans, clip)
                    if styles:
                        result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                            reason='possible_latin_math_style_mismatch', formula=formula,
                            style_mismatches=styles, native_glyphs=glyphs, bbox=list(atom['bbox'])))
                    from book_pipeline.publishing.native_latin_style_review import native_named_function_styles
                    names = native_named_function_styles(formula, math_spans, clip)
                    if names:
                        result.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                            reason='possible_named_function_style_mismatch', formula=formula,
                            style_mismatches=names, bbox=list(atom['bbox'])))
    from book_pipeline.publishing.native_latin_style_review import native_inline_latin_style_issues
    return (result + native_inline_latin_style_issues(index, corrections)
            + native_inline_greek_weight_issues(index, corrections))
