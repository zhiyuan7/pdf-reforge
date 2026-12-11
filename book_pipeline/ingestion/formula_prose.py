"""Translate top-level conjunctions without exposing mathematical tokens."""
import re


CONNECTOR = re.compile(r'\\text\{(\s*)(and|or)(\s*)\}')
MATH_ROLES = {'equation', 'equation_inline', 'inline_equation'}


def formula_connector_items(node):
    """Return separate translation items referring to unchanged formula leaves.

    Nested labels, operators and arbitrary text inside TeX remain opaque.
    Each surrounding mathematical fragment is one immutable placeholder.
    """
    if isinstance(node, list):
        return [r for child in node for r in formula_connector_items(child)]
    if not isinstance(node, dict):
        return []
    role = node.get('type')
    if role in MATH_ROLES:
        formula = node.get('content')
        if isinstance(formula, list):
            return formula_connector_items(formula)
        if not isinstance(formula, str) or '$' in formula:
            return []
        matches = list(CONNECTOR.finditer(formula))
        if not matches:
            return []
        # A subscript/underbrace text label is mathematical notation rather
        # than a conjunction between expressions. Leave nested text alone.
        for match in matches:
            prefix = re.sub(r'\\[{}]', '', formula[:match.start()])
            if prefix.count('{') != prefix.count('}'):
                return []
        parts = []; start = 0
        for match in matches:
            parts.extend([formula[start:match.start()], match[2]])
            start = match.end()
        parts.append(formula[start:])
        if not any(s.strip() for s in parts[::2]):
            return []
        text = ' '.join(('$'+s+'$' if i%2==0 else s)
                        for i,s in enumerate(parts) if s)
        return [dict(target=node, original=formula, parts=parts,
                     leaf=dict(type='text', content=text, role='formula_connectors'))]
    if role in {'header','footer','page_number','code','code_body','image_body','chart_body'}:
        return []
    return formula_connector_items(node.get('content'))


def validate_connector_template(source, translated):
    """Keep every formula fragment and conjunction in its original slot."""
    tokens = re.findall(r'⟪KEEP_\d+⟫|\b(?:and|or)\b', source)
    pattern = r'\s*'.join(re.escape(t) if t.startswith('⟪') else r'[\u3400-\u9fff]{1,4}'
                         for t in tokens)
    if not re.fullmatch(r'\s*'+pattern+r'\s*', translated):
        raise ValueError('Formula conjunction slots or mathematical order changed')


def restore_formula_connectors(row):
    """Materialize Chinese text slots, retaining all other original bytes."""
    parts = row['parts']
    pattern = r'\s*'.join(re.escape('$'+s+'$') if i%2==0 else r'([\u3400-\u9fff]{1,4})'
                         for i,s in enumerate(parts) if s)
    match = re.fullmatch(r'\s*'+pattern+r'\s*', row['leaf']['content'])
    if not match:
        raise ValueError('Formula conjunction translation changed mathematical content')
    words = iter(match.groups())
    result = CONNECTOR.sub(lambda m: r'\text{'+m[1]+next(words)+m[3]+'}', row['original'])
    row['target']['content'] = result
    return dict(original=row['original'], translated=result)
