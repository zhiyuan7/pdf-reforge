"""Review bracketed optimization domains against native glyph geometry."""
from collections import Counter
import re


def _domain(formula):
    # Only one explicit operator with a braced, bounded subscript. Hidden TeX
    # and multiple operators cannot be associated safely with native glyphs.
    if re.search(r'\\(?:text|operatorname|def|newcommand)\b', formula):
        return None
    operators = list(re.finditer(r'(?<!\\)\\(min|max)(?![A-Za-z])', formula))
    if len(operators) != 1:
        return None
    operator = operators[0]
    tail = formula[operator.end():]
    start = re.match(r'\s*(?:\\limits\s*)?_\s*\{', tail)
    if not start:
        return None
    depth, end = 1, start.end()
    while end < len(tail) and depth:
        depth += (tail[end] == '{') - (tail[end] == '}')
        end += 1
    if depth:
        return None
    domain = tail[start.end():end-1]
    from book_pipeline.ingestion.math_fonts import GREEK
    commands = set(re.findall(r'\\([A-Za-z]+)', domain))
    if commands - (set(GREEK) | {'mathbf', 'mathrm', 'mathit', 'boldsymbol',
                                 'bm', 'bullet', 'cdot'}):
        return None
    plain = re.sub(r'\\[A-Za-z]+|[{}\s]', '', domain)
    if re.search(r'[^A-Za-z0-9\[\](),.+\-]', plain):
        return None
    stack = []
    for char in plain:
        if char in '[(':
            stack.append(char)
        elif char in '])':
            if not stack or stack.pop() != {']': '[', ')': '('}[char]:
                return None
    return None if stack else (operator[1], domain, Counter(c for c in plain if c in '[('))


def missing_domain_arguments(formula, spans, clip):
    """Return candidates, without inferring variables or changing source text.

    Require one known-font native min/max and a small, centered bracket pair
    below it, enclosing at least one known-font argument on the same baseline.
    Cropped, inline, side-script and ambiguous geometry supply no evidence.
    """
    parsed = _domain(formula)
    if parsed is None:
        return []
    name, domain, tex_pairs = parsed
    glyphs, operators = [], []
    for span in spans:
        font = re.sub(r'^[A-Z]{6}\+', '', span['font'])
        chars = span['chars']
        text = ''.join(c['c'] for c in chars)
        if re.fullmatch(r'(?:CMR\d+|LMRoman\d+-Regular)', font):
            for match in re.finditer(r'(?<![A-Za-z])(min|max)(?![A-Za-z])', text):
                selected = chars[match.start():match.end()]
                if all(clip.contains(c['bbox']) for c in selected):
                    operators.append((match[1], span, selected))
        for char in chars:
            if clip.contains(char['bbox']) and not char['c'].isspace():
                glyphs.append(dict(char, font=font, size=span['size'], color=span.get('color')))
    if len(operators) != 1 or operators[0][0] != name:
        return []
    _, span, op = operators[0]
    size, baseline = span['size'], op[0]['origin'][1]
    center = (op[0]['bbox'][0] + op[-1]['bbox'][2])/2
    candidates = []
    for left in glyphs:
        if not (left['c'] in '[(' and re.fullmatch(r'CMR\d+', left['font'])
                and 0 < left['size'] < .85*size
                and .4*size < left['origin'][1]-baseline < 1.6*size):
            continue
        for right in glyphs:
            if not (right['c'] == {'[': ']', '(': ')'}[left['c']]
                    and right['font'] == left['font'] and right['color'] == left['color']
                    and abs(right['size']-left['size']) < .1
                    and abs(right['origin'][1]-left['origin'][1]) < .15*size
                    and left['bbox'][2] < right['bbox'][0]
                    and abs((left['bbox'][0]+right['bbox'][2])/2-center) < .5*size
                    and right['bbox'][2]-left['bbox'][0] < 4*size):
                continue
            inside = [g for g in glyphs if left['bbox'][2]-.1 <= g['bbox'][0]
                      and g['bbox'][2] <= right['bbox'][0]+.1
                      and abs(g['origin'][1]-left['origin'][1]) < .15*size]
            if (not inside or any(g['color'] != left['color'] or not re.fullmatch(
                    r'CM(?:R|BX|MI(?:B)?|SY)\d+|LMRoman\d+-(?:Regular|Bold)', g['font'])
                    for g in inside)):
                continue
            candidates.append((left, right, inside))
    if len(candidates) != 1:
        return []
    left, right, inside = candidates[0]
    if tex_pairs[left['c']]:
        return []
    evidence = [left] + sorted(inside, key=lambda g: g['bbox'][0]) + [right]
    return [dict(operator=name, tex_subscript=domain,
                 native_argument_text=''.join(g['c'] for g in evidence),
                 native_glyphs=[dict(symbol=g['c'], font=g['font'], bbox=list(g['bbox']))
                                for g in evidence])]


def cropped_domain_arguments(formula, spans, clip):
    """Report arguments cut off by a saved box; never extend the saved box.

    Only search directly below a unique known-font operator already contained
    in the original box. The same centered bracket/argument checks apply.
    """
    import pymupdf
    sizes = []
    for span in spans:
        font = re.sub(r'^[A-Z]{6}\+', '', span['font'])
        if not re.fullmatch(r'CMR\d+|LMRoman\d+-Regular', font):
            continue
        text = ''.join(c['c'] for c in span['chars'])
        for match in re.finditer(r'(?<![A-Za-z])(min|max)(?![A-Za-z])', text):
            if all(clip.contains(c['bbox']) for c in span['chars'][match.start():match.end()]):
                sizes.append(span['size'])
    if len(sizes) != 1:
        return []
    extended = pymupdf.Rect(clip.x0, clip.y0, clip.x1, clip.y1 + 1.6*sizes[0])
    return [row for row in missing_domain_arguments(formula, spans, extended)
            if any(not clip.contains(g['bbox']) for g in row['native_glyphs'])]
