"""Validate exact source-bound render edits before applying any of them."""
from collections import defaultdict
from copy import deepcopy
import re

from book_pipeline.config import fingerprint

METHOD = 'exact_nonoverlapping_plain_label_corrections_v1'


def validate_corrections(index, correction):
    if not isinstance(correction, dict) or correction.get('source_sha256') != fingerprint(index.source):
        raise ValueError('Render text corrections do not match the edited source')
    items = correction.get('items')
    if not isinstance(items, list):
        raise ValueError('Render text corrections require an items list')
    intervals = defaultdict(list)
    for row in items:
        if not isinstance(row, dict) or not isinstance(row.get('atom'), str) or row['atom'] not in index.ids:
            raise ValueError('Render text correction requires an existing atom')
        atom = index.atoms[index.ids[row['atom']]]
        lo, hi = row.get('start_offset'), row.get('end_offset')
        if (any(isinstance(v, bool) or not isinstance(v, int) for v in (lo, hi))
                or atom['kind'] not in {'text', 'math', 'display_math'}
                or not 0 <= lo < hi <= len(atom['content'])
                or atom['content'][lo:hi] != row.get('expected')
                or not isinstance(row.get('replacement'), str)):
            raise ValueError('Render text correction does not match its exact source interval')
        if atom['kind'] != 'text':
            # Checking only the two endpoints would also accept an interval
            # spanning "label} + mathematical content + \\text{label".
            labels = [m.span(1) for m in re.finditer(r'(?<!\\)\\text\{([^{}\\$%&#_^~]*)\}', atom['content'])]
            if (lo, hi) not in labels or re.search(r'[{}\\$%&#_^~]', row['replacement']):
                raise ValueError('Math text corrections must address a complete plain text label')
        intervals[row['atom']].append((lo, hi))
    for spans in intervals.values():
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError('Render text corrections overlap in the original source')
    return deepcopy(items)


def repeated_function_prefix(before, formula):
    """Return a duplicate prose name's interval, without approving its deletion.

    Recognized font wrappers keep names distinct from bare products. A simple
    numeric/symbolic script may intervene before the argument bracket, as with
    named special functions. A flattened one-letter name plus one subscript
    is also a candidate; nested TeX and incomplete scripts remain opaque.
    """
    prefix = re.search(r'(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9]*)\s*$', before)
    function = re.match(
        r'\s*\\(?:mathrm|mathbf)\s*\{\s*([A-Za-z]+)\s*\}'
        r'((?:\s*[_^]\s*(?:\{\s*[A-Za-z0-9]+\s*\}|[A-Za-z0-9]))*)\s*\[', formula)
    # A bare single-letter function is ambiguous in English ("f f[x]" may
    # name the function before using it). Adjacent Chinese prose gives a
    # useful review candidate; deletion still requires an exact, source-bound
    # editorial correction independently approved against the original page.
    if (prefix and not function and len(prefix[1]) == 1
            and prefix.start() and '\u3400' <= before[prefix.start()-1] <= '\u9fff'):
        function = re.match(r'\s*([A-Za-z])\s*\[', formula)
    if prefix and function and prefix[1] == function[1]:
        return prefix.span(1)
    # A text serializer can flatten the script into the duplicated name:
    # "qj" before \mathbf{q}_j[...]. Only one simple subscript and a
    # one-letter base establish this candidate; powers and compound scripts
    # remain ambiguous. This never approves deletion on its own.
    if prefix and function and len(function[1]) == 1 and function.lastindex == 2:
        script = re.fullmatch(r'\s*_\s*(?:\{\s*([A-Za-z0-9]+)\s*\}|([A-Za-z0-9]))', function[2])
        if script and prefix[1] == function[1] + (script[1] or script[2]):
            return prefix.span(1)
    return None


def function_prefix_layout_edits(index, corrections):
    """Reviewed duplicate-name deletions retain native paragraph geometry.

    This does not approve or create a correction. Callers must first validate
    the source-bound edits. All other edits remain layout barriers, including
    multiple edits in one atom, formula edits, and non-native text.
    """
    by_atom = defaultdict(list)
    for row in corrections:
        by_atom[row['atom']].append(row)
    compatible = set()
    for positions in index.groups.values():
        for left, right in zip(positions, positions[1:]):
            atom, math = index.atoms[left], index.atoms[right]
            rows = by_atom.get(atom['id'], ())
            if (len(rows) != 1 or atom['kind'] != 'text' or math['kind'] != 'math'
                    or atom.get('extraction_method') != 'native'
                    or atom.get('role') not in {'text', 'paragraph'}
                    or atom.get('block_type') not in {'text', 'paragraph'}):
                continue
            interval = repeated_function_prefix(atom['content'], math['content'])
            row = rows[0]
            if (interval
                    and (row['start_offset'], row['end_offset']) == interval
                    and row['expected'] == atom['content'][slice(*interval)]
                    and row['replacement'] == ''):
                compatible.add(atom['id'])
    return compatible
