"""Translate explicit pseudocode explanations without translating its syntax."""
from copy import deepcopy
import re

METHOD = 'explicit_algorithm_line_prose_v1'
TOKEN = re.compile(r'⟪MATH_(\d+)⟫')


def algorithm_prose_items(block):
    """Return detached translation leaves; ordinary executable code is opaque.

    Only an explicitly classified algorithm with plain text and inline math is
    eligible. Each source line owns its indentation, control words and comment
    delimiter. The translator sees one line at a time, with those bytes and
    all math protected. No line geometry is inferred from flattened code.
    """
    if block.get('type') != 'code' or block.get('sub_type') != 'algorithm':
        return []
    bodies = block.get('content')
    if not isinstance(bodies, list) or len(bodies) != 1:
        return []
    body = bodies[0]
    if (not isinstance(body, dict) or body.get('type') != 'algorithm_body'
            or not isinstance(body.get('content'), list)):
        return []
    nodes = body['content']
    if any(not isinstance(n, dict)
           or n.get('type') not in {'text', 'equation_inline', 'inline_equation'}
           or not isinstance(n.get('content'), str) for n in nodes):
        return []
    if any('⟪' in n['content'] or '\n' in n['content'] and n['type'] != 'text' for n in nodes):
        return []
    opaque, text = [], ''
    def keep(node):
        opaque.append(deepcopy(node))
        return f'⟪MATH_{len(opaque)-1}⟫'
    for node in nodes:
        text += node['content'] if node['type'] == 'text' else keep(node)
    if text.count('\n') < 3:
        return []
    rows = []
    for line in text.split('\n'):
        indent = re.match(r'[ \t]*', line)[0]
        content = line[len(indent):]
        # Preserve syntax only in its syntactic position, not words in prose.
        content = re.sub(r'^(else[ \t]+if|end[ \t]+(?:for|if|while)|repeat|for|until|'
                         r'while|if|else|return|endfor|endif|endwhile|end)(?=\s|$)|'
                         r'\b(?:do|then)(?=\s*(?://|$))|//',
                         lambda m: keep(dict(type='text', content=m[0])), content)
        rows.append(dict(leaf=dict(type='text', role='algorithm_prose', content=content),
                         original=content, indent=indent, opaque=opaque, body=body))
    return rows


def restore_algorithm_prose(rows):
    """Validate the entire result before changing any source node."""
    if not rows:
        return []
    nodes, records = [], []
    for n, row in enumerate(rows):
        original, translated = row['original'], row['leaf']['content']
        if ('\n' in translated or '\r' in translated
                or TOKEN.findall(original) != TOKEN.findall(translated)):
            raise ValueError('Algorithm translation changed source lines or protected syntax')
        prefix = ('\n' if n else '') + row['indent']
        if prefix:
            nodes.append(dict(type='text', content=prefix))
        for part in re.split(r'(⟪MATH_\d+⟫)', translated):
            if not part:
                continue
            match = TOKEN.fullmatch(part)
            nodes.append(deepcopy(row['opaque'][int(match[1])]) if match
                         else dict(type='text', content=part))
        records.append(dict(original=original, translated=translated))
    rows[0]['body']['content'] = nodes
    return records
