"""Keep displayed derivations out of array's text style."""
import re


def _update_cell(cell):
    """Prove one assignment outside scripts, arguments and delimiter groups."""
    value = cell.strip()
    # OCR sometimes encloses the complete row in an ordinary TeX group.
    if value.startswith('{') and value.endswith('}'):
        depth = 0
        for n, char in enumerate(value):
            if char == '{': depth += 1
            elif char == '}': depth -= 1
            if depth == 0 and n != len(value)-1:
                break
        else:
            value = value[1:-1].strip()
    depth, assignments, i = 0, [], 0
    while i < len(value):
        if value[i] == '\\':
            command = re.match(r'\\(?:[A-Za-z]+|.)', value[i:])
            if not command:
                return False
            if depth == 0 and command[0] in {r'\leftarrow', r'\gets'}:
                assignments.append((i, i+len(command[0])))
            i += len(command[0]); continue
        if value[i] == '{': depth += 1
        elif value[i] == '}': depth -= 1
        if depth < 0: return False
        i += 1
    if depth or len(assignments) != 1:
        return False
    lo, hi = assignments[0]
    # Require one assigned variable, optionally font-wrapped and scripted.
    # A relation buried in a bracketed entry or a compound expression does
    # not independently prove a row of parameter updates.
    variable = (r'(?:[A-Za-z]|\\[A-Za-z]+(?:\s*\{\\?[A-Za-z]+\})?)'
                r'(?:\s*[_^]\s*(?:\{[^{}]+\}|[A-Za-z0-9]))*')
    return bool(re.fullmatch(variable, value[:lo].strip()) and value[hi:].strip())


def display_derivation_arrays(tex):
    """Add only style declarations to flat, relation-led derivation rows.

    Matrices, cases, nested environments and explicit style choices retain
    their original rendering. No delimiters, row breaks or math are removed.
    """
    count = 0

    def array(match):
        nonlocal count
        before, after = tex[:match.start()].strip(), tex[match.end():].strip()
        # Only a whole displayed array, optionally in one delimiter pair.
        # An array inside a script, matrix, cases or style group is not a
        # top-level derivation and must keep its inherited math style.
        if before or after:
            if (not re.fullmatch(r'\\left\s*(?:[|(\[.]|\\(?:lvert|lVert|langle|\{))', before)
                    or not re.fullmatch(r'\\right\s*(?:[|)\].]|\\(?:rvert|rVert|rangle|\}))', after)):
                return match[0]
        body = match['body']
        if re.search(r'\\(?:begin|end|textstyle|scriptstyle|scriptscriptstyle|displaystyle|hline|cline|hdashline|noalign)\b|(?<!\\)%', body):
            return match[0]
        columns = len(re.sub(r'\s', '', match['columns']))
        if columns not in {1, 2, 3}:
            return match[0]
        rows, row_cells, cells, start, cell_start, depth, i = [], [], [], 0, 0, 0, 0
        while i < len(body):
            char = body[i]
            if char == '\\':
                if i+1 < len(body) and body[i+1] == '\\' and depth == 0:
                    # Optional row spacing/star syntax belongs to the break,
                    # so leave these arrays to their existing renderer.
                    if re.match(r'\s*[\[*]', body[i+2:]):
                        return match[0]
                    rows.append(body[start:i]); start = i+2
                    row_cells.append(cells + [body[cell_start:i]])
                    cells, cell_start = [], i+2
                i += 2
                continue
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth < 0:
                    return match[0]
            elif char == '&' and depth == 0:
                if columns == 1:
                    return match[0]
                cells.append(body[cell_start:i]); cell_start = i+1
            i += 1
        rows.append(body[start:])
        row_cells.append(cells + [body[cell_start:]])
        if (depth or len(rows) < 2 or any(not r.strip() for r in rows)
                # TeX command names contain letters; an underscore starts a
                # script rather than extending the name (unlike regex \b).
                or not re.search(r'\\(?:frac|sum|prod|int|iint|iiint|iiiint|idotsint|oint)(?![A-Za-z])', body)):
            return match[0]
        relation = r'(?:[=<>≤≥≈]|\\(?:leq?|geq?|equiv|approx|sim|simeq|propto)(?![A-Za-z]))'
        if columns == 1:
            # Source derivations can indent continuation relations with
            # ordinary math spacing. Inspect past those commands, retaining
            # their bytes; arbitrary commands/groups still cannot prove a
            # relation-led row.
            spacing = r'(?:\s|\\(?:quad|qquad)(?![A-Za-z])|\\[,;:! ])*'
            continued_relations = all(re.match(spacing+relation, r) for r in rows[1:])
            # A long equality can put its entire right side on the second
            # line. The explicit trailing relation distinguishes that layout
            # from an ordinary one-column matrix with unrelated entries.
            hanging_equality = (len(rows) == 2
                                and re.search(r'\S\s*=\s*$', rows[0])
                                and not re.match(spacing+relation, rows[1]))
            if not (continued_relations or hanging_equality):
                return match[0]
        elif columns == 2:
            # An empty alignment column followed by complete assignment
            # rows is an update system, not a two-column numeric matrix.
            # Leave each row's grouping intact while restoring fractions.
            if any(len(cs) != 2 or cs[0].strip() or not _update_cell(cs[1])
                   for cs in row_cells):
                return match[0]
        elif (not row_cells[0][0].strip()
              or any(len(cs) != 3 or not cs[2].strip() for cs in row_cells)):
            # An independent relation alignment column distinguishes a
            # derivation from a matrix, cases, or a table of numeric entries.
            return match[0]
        else:
            # A continued sum can leave both the left side and relation
            # column empty. Require a complete initial relation and an
            # explicit additive sign with an operand on every such row;
            # ordinary matrices and incomplete alignment rows still abstain.
            spacing = r'(?:\s|\\(?:quad|qquad)(?![A-Za-z])|\\[,;:! ])*'
            additive = spacing + r'(?:[+-]|\\(?:pm|mp)(?![A-Za-z]))\s*\S'
            # A parenthesized sum split across exactly two rows can use
            # \right. / \left. to keep each array cell's delimiters balanced.
            # The invisible opener is layout syntax before the additive sign,
            # not an unknown operand. Require both matching visible ends and
            # preserve every delimiter byte; this never repairs parentheses.
            split_tail = (re.fullmatch(spacing+r'\\left\s*\.\s*'
                r'(?:[+-]|\\(?:pm|mp)(?![A-Za-z]))\s*(?P<operand>.*?)'
                r'\\right\s*\)\s*[.,;]?\s*', row_cells[1][2], re.S)
                if len(row_cells) == 2 else None)
            split_parenthesis = (split_tail
                and not re.fullmatch(spacing, split_tail['operand'])
                and re.search(r'\\left\s*\(', row_cells[0][2])
                and re.search(r'\\right\s*\.\s*$', row_cells[0][2]))
            # A parameter update can start with an assignment arrow, then
            # derive equivalent right sides on the remaining lines. Require
            # a single assigned variable and empty continuation left cells;
            # arrows in tables or unrelated assignments do not prove this.
            assignment = (row_cells[0][1].strip() in {r'\leftarrow', r'\gets'}
                and _update_cell(' '.join(row_cells[0]))
                and all(not cs[0].strip() for cs in row_cells[1:]))
            if (not (re.fullmatch(relation, row_cells[0][1].strip()) or assignment)
                    or any(not re.fullmatch(relation, cs[1].strip())
                           and (cs[0].strip() or cs[1].strip()
                                or not (re.match(additive, cs[2]) or split_parenthesis))
                           for cs in row_cells[1:])):
                return match[0]
        count += 1
        styled_rows = ['&'.join(r'\displaystyle '+cell for cell in cs) for cs in row_cells]
        return match['open'] + r'\\'.join(styled_rows) + match['close']

    rendered = re.sub(
        r'(?P<open>\\begin\{array\}\s*\{\s*(?P<columns>[lcr](?:\s*[lcr]){0,2})\s*\})(?P<body>.*?)(?P<close>\\end\{array\})',
        array, tex, flags=re.S)
    return rendered, count
