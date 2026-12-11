"""Keep explicit algorithm text and inline mathematics on their source lines."""
import re


def algorithm_heading_keep_lines(atoms):
    """Protect a complete title/Input/Output preamble and its first step.

    Only explicit algorithm groups reach this helper. Mathematics cannot
    supply line breaks or labels; it is represented by an opaque placeholder.
    A missing field, blank line or indentation leaves the source untouched.
    """
    lines = ''.join(a['content'] if a['kind'] == 'text' else '\ufffc'
                    for a in atoms).split('\n')
    protected = set()
    for n in range(len(lines)-3):
        if (re.match(r'^(?:Algorithm(?:\s+\d+(?:\.\d+)*)?|算法\s*\d+(?:\.\d+)*)\s*[:：]\s*\S', lines[n])
                and re.match(r'^(?:Input|输入)\s*[:：]\s*\S', lines[n+1])
                and re.match(r'^(?:Output|输出)\s*[:：]\s*\S', lines[n+2])
                and lines[n+3].strip()):
            protected.update(range(n, n+3))
    return protected


def algorithm_line_rows(index, registry=(), exclusions=(), changed=(), native_code=()):
    rows=[]
    for group, positions in index.groups.items():
        atoms=[index.atoms[n] for n in positions]
        lo,hi=index.prefix[positions[0]],index.prefix[positions[-1]+1]
        if (positions!=list(range(positions[0],positions[-1]+1))
                or len({a['page'] for a in atoms})!=1
                or any(a['kind'] not in {'text','math'} or a.get('role')!='algorithm_body'
                       or a.get('block_type')!='code' or a.get('source_panel')
                       or a['id'] in changed or a['id'] in native_code for a in atoms)
                or sum(a['content'].count('\n') for a in atoms)<3
                or any(r['lo']<hi and lo<r['hi'] for r in [*registry,*exclusions])):
            continue
        rows.append(dict(method='explicit_algorithm_source_lines',lo=lo,hi=hi,
                         group=group,page=atoms[0]['page']+1,targets=[]))
    return rows
