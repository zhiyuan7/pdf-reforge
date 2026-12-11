"""Surface suspicious formula/prose boundaries without changing source text."""
import re
from book_pipeline.ingestion.source import corrected_content
from book_pipeline.publishing.text_corrections import repeated_function_prefix
from book_pipeline.ingestion.translation import inline_ordinal

REVIEW_METHOD = 'formula_prose_boundaries_v32_literal_token_labels'


def _split_inline_delimiters(atoms, visible):
    """Report a bracketed expression split into separate inline math leaves.

    Only whitespace may separate the leaves. Require nested ordinary round/
    square brackets to balance jointly but not independently, in translated
    body prose. Intervals, escaped delimiters and opaque text commands cannot
    establish that evidence. This requests review; it never joins source math.
    """
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption'}
    if not any(a['kind'] == 'text' and a['role'] in roles
               and re.search(r'[\u3400-\u9fff]', visible(a)) for a in atoms):
        return []

    def scan(value, stack):
        if re.search(r'%|\\(?:text|operatorname|verb|left|right)\b', value):
            return None
        stack = list(stack)
        for token in re.findall(r'(?<!\\)[()\[\]]', value):
            if token in '([':
                stack.append(token)
            elif not stack or stack.pop() != {')': '(', ']': '['}[token]:
                return None
        return stack

    rows = []
    for n, left in enumerate(atoms):
        if left['kind'] != 'math' or left['role'] not in roles:
            continue
        m = n+1
        while (m < len(atoms) and atoms[m]['kind'] == 'text'
               and atoms[m]['role'] == left['role'] and not visible(atoms[m]).strip()):
            m += 1
        if m == len(atoms):
            continue
        right = atoms[m]
        if right['kind'] != 'math' or right['role'] != left['role']:
            continue
        prefix, suffix = visible(left), visible(right)
        stack = scan(prefix, [])
        if stack and scan(suffix, stack) == [] and scan(suffix, []) is None:
            rows.append(dict(atom=left['id'], right_atom=right['id'],
                page=left['page']+1, group=left['group'],
                reasons=['possible_split_inline_delimiters'],
                formula=prefix, following_formula=suffix,
                preceding_prose='', following_prose=''))
    return rows


def _decorated_numeric_power(formula):
    """An accent on a literal exponent can be an OCR artifact; review only.

    Require a complete numeric power and a tilde or stacked circle on digits.
    Variable estimates, repeating decimals, symbolic exponents and surrounding
    TeX are outside this hint. Even a matching power may be intentional.
    """
    digits = r'(?:[0-9]\s*)+'
    decoration = (r'(?:\\(?:tilde|widetilde)\s*\{\s*'+digits+r'\}'
                  r'|\\overset\s*\{\s*\\circ\s*\}\s*\{\s*'+digits+r'\})')
    return bool(re.fullmatch(r'\s*'+digits+r'\^\s*\{\s*[-+]?\s*'
        r'(?:[0-9]\s*)*'+decoration+r'\s*(?:[0-9]\s*)*\}\s*', formula))


def _empty_decorated_relation(formula):
    """An accent over blank relation annotation may be an OCR stroke.

    Require two complete brace arguments and only a bounded set of layout
    commands in the annotation. Genuine labels, unknown syntax and ordinary
    accented variables cannot establish this candidate. Never rewrite it.
    """
    def argument(start):
        while start < len(formula) and formula[start].isspace():
            start += 1
        if start == len(formula) or formula[start] != '{':
            return None
        depth, end = 1, start+1
        while end < len(formula) and depth:
            if formula[end] == '\\':
                end += 2
                continue
            depth += (formula[end] == '{') - (formula[end] == '}')
            end += 1
        return (formula[start+1:end-1], end) if not depth else None
    for match in re.finditer(r'(?<!\\)\\(?:stackrel|overset)\b', formula):
        top = argument(match.end())
        if not top:
            continue
        bottom = argument(top[1])
        if not bottom or not re.fullmatch(
                r'\s*(?:[=<>]|\\(?:leq|geq|neq|approx|propto))\s*', bottom[0]):
            continue
        annotation = top[0]
        if not re.search(r'(?<!\\)\\(?:bar|overline|tilde|widetilde)\s*\{', annotation):
            continue
        layout = re.sub(r'(?<!\\)\\(?:mathrm|text|scriptsize|scriptstyle|tiny|'
                        r'bar|overline|tilde|widetilde|quad|qquad)\b', '', annotation)
        layout = re.sub(r'(?<!\\)\\[,;:! ]', '', layout)
        if re.fullmatch(r'[\s{}~]*', layout):
            return True
    return False


def _trailing_tag_reasons(formula):
    """Two adjacent terminal numbers may be OCR residue, never remove either.

    Restrict this hint to complete numeric tags at the outer formula level.
    Per-row tags, nested labels, comments and literal escaped commands cannot
    prove that one displayed equation was assigned competing numbers.
    """
    if '%' in formula:
        return []
    tag = r'(?<!\\)\\tag\*?\s*\{\s*[0-9]+(?:\.[0-9]+)*\s*\}'
    tail = re.search(r'(?:'+tag+r'\s*){2,}$', formula)
    if not tail or not formula[:tail.start()].strip():
        return []
    depth, i = 0, 0
    prefix = formula[:tail.start()]
    while i < len(prefix):
        if prefix[i] == '\\':
            i += 2
            continue
        if prefix[i] == '{':
            depth += 1
        elif prefix[i] == '}':
            depth -= 1
            if depth < 0:
                return []
        i += 1
    return [] if depth else ['possible_consecutive_trailing_equation_tags']


def _glossary_suffix_repetitions(atoms, visible, glossary):
    """Flag possible term-expansion overlap; never decide which words to delete.

    A glossary may translate a phrase with a Chinese head noun already included.
    Translating the following English noun separately can then repeat that noun.
    Genuine source repetitions remain candidates too and require original review.
    Only contiguous prose leaves in one source group supply evidence.
    """
    terms = {zh for zh in glossary.values() if isinstance(zh, str)
             and (re.fullmatch(r'[\u3400-\u9fff]{4,40}', zh)
                  or re.fullmatch(r'[A-Za-z][A-Za-z0-9 .+_-]{0,40}[\u3400-\u9fff]{2,20}', zh))}
    runs = []
    for atom in atoms:
        if atom['kind'] == 'text' and atom['role'] in {
                'text', 'paragraph', 'image_caption', 'chart_caption',
                'paragraph_title', 'doc_title'}:
            if not runs or runs[-1] is None:
                runs.append([])
            runs[-1].append(atom)
        elif runs and runs[-1] is not None:
            runs.append(None)
    issues = []
    for run in filter(None, runs):
        text = ''.join(visible(a) for a in run)
        seen = set()
        for term in sorted(terms, key=lambda s: (-len(s), s)):
            if term not in text:
                continue
            for size in range(min(4, len(term)-1), 1, -1):
                if not re.fullmatch(r'[\u3400-\u9fff]{2,4}', term[-size:]):
                    continue
                repeated = term+term[-size:]
                for match in re.finditer(re.escape(repeated), text):
                    if any(lo <= match.start() and match.end() <= hi for lo, hi in seen):
                        continue
                    seen.add(match.span())
                    issues.append(dict(atom=run[0]['id'], atoms=[a['id'] for a in run],
                        page=run[0]['page']+1, group=run[0]['group'],
                        reasons=['possible_repeated_glossary_suffix'],
                        glossary_translation=term, repeated_suffix=term[-size:],
                        quote=match[0], start_offset=match.start(), end_offset=match.end()))
    return issues


def _display_introduction_separator(atoms, following, visible):
    """A terminal protected separator may belong to the prose before a display.

    Restrict the hint to a complete Chinese prose group immediately followed
    by a display on the same or next page. TeX spacing commands, captions,
    side notes and isolated math lists do not establish sentence punctuation.
    This cannot decide whether the original printed a colon or semicolon.
    """
    if (not atoms or not following or following['kind'] != 'display_math'
            or following['page'] not in {atoms[-1]['page'], atoms[-1]['page']+1}
            or any(a['role'] not in {'text', 'paragraph'}
                   or a['kind'] not in {'text', 'math'} for a in atoms)):
        return
    nonblank = [n for n,a in enumerate(atoms) if visible(a).strip()]
    if not nonblank:
        return
    n = nonblank[-1]; atom = atoms[n]; formula = visible(atom)
    prose = ''.join(visible(a) for a in atoms[:n] if a['kind'] == 'text')
    if (atom['kind'] == 'math' and re.search(r'[\u3400-\u9fff]', prose)
            and re.search(r'(?<!\\)[:;]\s*$', formula)
            and formula.rstrip()[:-1].strip()):
        yield dict(atom=atom['id'], page=atom['page']+1, group=atom['group'],
            reasons=['possible_prose_separator_before_display'], formula=formula,
            preceding_prose=prose, following_prose='', following_display=following['id'])


def _appended_math_cluster(atoms, visible):
    """A complete prose paragraph followed by several bare formulas needs review.

    Cached extraction can serialize all inline formulas after the full prose.
    Translation then faithfully preserves the wrong positions. This is only a
    diagnostic: a genuine formula list can look identical without the original.
    """
    if not atoms or any(a['role'] not in {
            'text', 'paragraph', 'image_caption', 'chart_caption'}
            or a['kind'] not in {'text', 'math'} for a in atoms):
        return
    start = next((n for n,a in enumerate(atoms) if a['kind']=='math'), None)
    if start is None:
        return
    prose = ''.join(visible(a) for a in atoms[:start]).strip()
    tail = atoms[start:]
    if (len(prose) >= 16 and re.search(r'[。！？.!?:：]$', prose)
            and sum(a['kind']=='math' for a in tail) >= 2
            and all(a['kind']=='math' or not visible(a).strip() for a in tail)):
        yield dict(atom=atoms[start]['id'], page=atoms[start]['page']+1,
            group=atoms[start]['group'], reasons=['possible_appended_inline_math_cluster'],
            formula=' '.join(visible(a) for a in tail if a['kind']=='math'),
            preceding_prose=prose, following_prose='',
            math_atoms=[a['id'] for a in tail if a['kind']=='math'])


def _connective_residues(atoms, visible):
    """Flag sentence connectives in Chinese prose, including searchable captions.

    Keep this diagnostic narrow: English quotations, bilingual terms, code,
    formula contents and page furniture are not sentence-level evidence.
    Never rewrite the word or treat a candidate as a translation verdict.
    """
    eligible = lambda a: a['kind'] == 'text' and a['role'] in {
        'text', 'paragraph', 'image_caption', 'chart_caption'}
    pattern = re.compile(r'(?:^|[。！？；.!?;])\s*'
        r'(Consequently|Therefore|However|Moreover|Nevertheless|Furthermore|'
        r'Hence|Otherwise|Conversely|Similarly)\s*[,，]')
    start = 0
    while start < len(atoms):
        if not eligible(atoms[start]):
            start += 1
            continue
        end = start+1
        while end < len(atoms) and eligible(atoms[end]):
            end += 1
        pieces = [visible(a) for a in atoms[start:end]]
        text = ''.join(pieces)
        if re.search(r'[\u3400-\u9fff]', text):
            for match in pattern.finditer(text):
                offset = match.start(1)
                n = 0
                while n < len(pieces)-1 and offset >= len(pieces[n]):
                    offset -= len(pieces[n])
                    n += 1
                atom = atoms[start+n]
                yield dict(atom=atom['id'], page=atom['page']+1,
                    group=atom['group'], reasons=['possible_untranslated_sentence_connective'],
                    formula='', preceding_prose=text[:match.start(1)],
                    following_prose=text[match.end(1):], connective=match[1],
                    text_offset=offset)
        start = end


def _outer_bar_relation(formula):
    """An entire equality inside one absolute-value pair warrants review.

    Preserve genuine absolute values on either side of an equality, and
    equalities in a subscript, annotation or nested delimiter. This diagnoses
    a possible OCR enclosure only; it cannot decide whether bars are intended.
    """
    outer = re.fullmatch(r'\s*\\left\s*(?:\||\\(?:vert|lvert)\b)\s*'
        r'(.*?)\\right\s*(?:\||\\(?:vert|rvert)\b)\s*[,.;]?\s*'
        r'(?:\\tag\*?\s*\{\s*[A-Za-z0-9]+(?:\.[0-9]+)*\s*\})?\s*',
        formula, re.S)
    if not outer or re.search(r'%|\\(?:begin|end|def|newcommand)\b', outer[1]):
        return False
    depth, delimiters, found, n = 0, 0, False, 0
    ordinary = []
    body = outer[1]
    while n < len(body):
        char = body[n]
        if char == '\\':
            command = re.match(r'\\[A-Za-z]+|\\.', body[n:])
            if not command:
                return False
            name = command[0]
            n += len(name)
            if name in {r'\left', r'\right'}:
                delimiter = re.match(r'\s*(?:\\[A-Za-z]+|\\.|[^\s])', body[n:])
                if not delimiter:
                    return False
                n += len(delimiter[0])
                delimiters += 1 if name == r'\left' else -1
                if delimiters < 0:
                    return False
            continue
        if char == '{': depth += 1
        elif char == '}': depth -= 1
        elif char in '([': ordinary.append(char)
        elif char in ')]':
            if not ordinary or ordinary.pop() != {')':'(',']':'['}[char]:
                return False
        elif char == '=' and depth == delimiters == 0 and not ordinary: found = True
        if depth < 0:
            return False
        n += 1
    return found and depth == delimiters == 0 and not ordinary


def _delimiter_reasons(formula):
    """Flag source review candidates, including TeX that compiles normally."""
    reasons = []
    # A misplaced left/right bar can balance globally while closing a square
    # bracket's inner scope. TeX then prints an unintended extra bracket.
    # Intervals, Dirac notation and invisible evaluation delimiters are valid;
    # only square/brace versus bar pairings are candidates, never corrections.
    scalable = re.findall(
        r'(?<!\\)\\(left|right|(?:big|Big|bigg|Bigg)[lr])\s*'
        r'(\\[A-Za-z]+|\\[^A-Za-z]|[^\s])', formula)
    stack = []
    brackets = {'[', ']', r'\{', r'\}', r'\lbrace', r'\rbrace',
                r'\lbrack', r'\rbrack'}
    bars = {'|', r'\|', r'\vert', r'\Vert', r'\lvert', r'\rvert',
            r'\lVert', r'\rVert'}
    for direction, token in scalable:
        if direction == 'left' or direction.endswith('l'):
            stack.append(token)
        elif stack:
            opening = stack.pop()
            if ((opening in brackets and token in bars)
                    or (opening in bars and token in brackets)):
                reasons.append('possible_mismatched_scalable_bracket_bar')
                break
    # A one-sided scalable delimiter can intentionally denote evaluation or
    # a restriction. Otherwise a lone named floor/ceiling is worth comparing
    # with the original, even though TeX happily prints it.
    if not re.search(r'\\(?:left|right)\s*\.', formula):
        stack = []
        partners = {'rceil': 'lceil', 'rfloor': 'lfloor'}
        for token in re.findall(r'\\(lceil|rceil|lfloor|rfloor)\b', formula):
            if token in partners:
                if not stack or stack.pop() != partners[token]:
                    reasons.append('possible_unpaired_named_delimiter')
                    break
            else:
                stack.append(token)
        if stack and not reasons:
            reasons.append('possible_unpaired_named_delimiter')
    # OCR can invent a single pair of determinant bars around a multi-line
    # list of identities, or lose the bars belonging to individual rows.
    # An equality alignment column is the evidence, not just an array or |.
    if (re.search(r'\\left\s*(?:\||\\(?:vert|lvert)\b)\s*\\begin\s*\{\s*array\s*\}', formula)
            and len(re.findall(r'&\s*=\s*&', formula)) >= 2):
        reasons.append('possible_relation_array_inside_determinant')
    if _outer_bar_relation(formula):
        reasons.append('possible_entire_relation_inside_absolute_value')
    return reasons


def _opaque_prose_reasons(formula):
    """Identify visible OCR words/labels and decorated relations for review.

    These heuristics deliberately do not remove accents or expose math to a
    translator. An accent, English word or comma can be intentional notation.
    Original-page evidence is required even when several checks agree.
    """
    reasons = []
    if _decorated_numeric_power(formula):
        reasons.append('possible_decorated_numeric_exponent')
    if _empty_decorated_relation(formula):
        reasons.append('possible_empty_decorated_relation_annotation')
    # A hyphenated figure reference can be swallowed by OCR math protection.
    # The short word alone is ambiguous; require the entire fragment and a
    # base-less hyphen script. Never interpret it as a numeric reference.
    if re.fullmatch(r'\s*\(?\s*\\(?:mathrm|text)\s*\{\s*f\s*i\s*g\s*\}'
                    r'\s*_\s*\{\s*-\s*\}\s*', formula, re.IGNORECASE):
        reasons.append('possible_truncated_figure_reference_inside_math')
    # Look inside literal font wrappers, or for OCR's letter-by-letter word
    # serialization. TeX command names and ordinary products such as xyz are
    # not words. Operators and long variable names can still be candidates.
    wrapped = re.findall(r'\\(?:mathrm|text)\s*\{\s*((?:[A-Za-z]\s*){4,})\}', formula)
    spaced = re.search(r'(?<![A-Za-z\\])(?:[A-Za-z]\s+){3,}[A-Za-z](?![A-Za-z])', formula)
    if wrapped or spaced:
        reasons.append('possible_prose_word_inside_math')
    # Vector-valued probability functions are possible, so this is a review
    # hint only. OCR sometimes turns a figure stroke into an arrow spanning
    # a whole probability expression. Arrows over a variable remain clear.
    for match in re.finditer(r'(?<!\\)\\(?:vec|overrightarrow)\s*\{', formula):
        start = match.end(); depth = 1; end = start
        while end < len(formula) and depth:
            depth += (formula[end] == '{') - (formula[end] == '}')
            end += 1
        if not depth and re.match(r'\s*(?:[pq]|P\s*r)\s*[([]', formula[start:end-1]):
            reasons.append('possible_vector_accent_on_probability')
            break
    panel = re.search(r'(?:^|[.;])\s*[a-z]\s*\)\s*$', formula)
    # A final argument in f(x;y) is not a freestanding panel label. The
    # preceding delimiters must be balanced before a bare a)/b) candidate.
    prefix = formula[:panel.start()] if panel else ''
    bare_panel = panel and prefix.count('(') == prefix.count(')')
    if (re.search(r'\\(?:mathrm|text)\s*\{\s*(?:(?:\\(?:quad|qquad)|~)\s*)*[a-z]\s*\)\s*\}', formula)
            or bare_panel):
        reasons.append('possible_panel_label_inside_math')
    # OCR sometimes converts image strokes into accents over <, =, or Pr.
    # Inspect the accented expression itself: a neighbouring legitimate
    # accented variable must not make an unrelated relation suspicious.
    for match in re.finditer(r'\\(?:bar|overline|tilde|widetilde)\s*\{', formula):
        start = match.end(); depth = 1; end = start
        while end < len(formula) and depth:
            depth += (formula[end] == '{') - (formula[end] == '}')
            end += 1
        if depth:
            continue
        body = formula[start:end-1].strip()
        if (re.fullmatch(r'[<>=]|\\(?:leq|geq|le|ge|neq|approx|propto)', body)
                or re.match(r'P\s*r\b', body)
                or (body == 'P' and re.match(r'\s*r\s*[([]', formula[end:]))):
            reasons.append('possible_accent_on_relation_or_probability')
            break
        if re.fullmatch(r'\\mathbb\s*\{\s*E\s*\}', body):
            reasons.append('possible_accent_on_expectation')
            break
        if (re.fullmatch(r'\\(?:nabla|mathbf\s*\{\s*\\nabla\s*\})', body)
                and re.match(r'\s*P\s*r\s*[([]', formula[end:])):
            reasons.append('possible_decorated_probability_prefix')
            break
    return reasons


def formula_prose_issues(index, corrections=()):
    """Return review candidates, never corrections or a quality-pass claim.

    Inline formula protection can faithfully preserve OCR punctuation and
    broken operator fragments. Check the neighbouring prose as well as the
    formula itself; displays receive delimiter and terminal-number checks. Skip code
    and image metadata.
    """
    # Rendering may have source-bound, validated editorial corrections. Inspect
    # their visible result while keeping the original atoms and IDs intact.
    by_atom = {}
    for correction in corrections:
        by_atom.setdefault(correction['atom'], []).append(correction)
    def visible(atom):
        return corrected_content(atom, by_atom.get(atom['id'], ()))
    issues = []
    for positions in index.groups.values():
        atoms = [index.atoms[i] for i in positions]
        next_position = max(positions)+1
        following = index.atoms[next_position] if next_position < len(index.atoms) else None
        issues.extend(_display_introduction_separator(atoms, following, visible))
        issues.extend(_connective_residues(atoms, visible))
        issues.extend(_appended_math_cluster(atoms, visible))
        issues.extend(_glossary_suffix_repetitions(atoms, visible,
            index.source.get('translation', {}).get('glossary', {})))
        issues.extend(_split_inline_delimiters(atoms, visible))
        for n, atom in enumerate(atoms):
            if atom['kind'] not in {'math', 'display_math'} or atom['role'] in {
                    'code', 'code_body', 'image_body', 'chart_body',
                    'header', 'footer', 'page_number'}:
                continue
            # Displays have no prose neighbour boundary, but their printed
            # delimiters can contain the same source recognition defects.
            if atom['kind'] == 'display_math':
                formula = visible(atom)
                reasons = _delimiter_reasons(formula) + _trailing_tag_reasons(formula)
                if _decorated_numeric_power(formula):
                    reasons.append('possible_decorated_numeric_exponent')
                if reasons:
                    issues.append(dict(atom=atom['id'], page=atom['page']+1,
                        group=atom['group'], reasons=reasons, formula=formula,
                        preceding_prose='', following_prose=''))
                continue
            def prose_run(start, step):
                pieces = []
                while (0 <= start < len(atoms) and atoms[start]['kind'] == 'text'
                        and atoms[start]['role'] not in {'code', 'code_body',
                            'image_body', 'chart_body', 'header', 'footer', 'page_number'}):
                    pieces.append(visible(atoms[start]))
                    start += step
                return ''.join(reversed(pieces) if step < 0 else pieces)
            # Native extraction can put whitespace and ordinary words in
            # separate leaves. Inspect the uninterrupted neighbouring prose,
            # without crossing a formula, image, code or group boundary.
            previous = atoms[n-1] if n else None
            following = atoms[n+1] if n+1 < len(atoms) else None
            before = visible(previous) if previous and previous['kind'] == 'text' else ''
            after = visible(following) if following and following['kind'] == 'text' else ''
            formula = visible(atom)
            reasons = []
            # A literal token label can be protected as a product of italic
            # letters between relation signs. Require a complete alphabetic
            # label and nearby prose identifying a token; tuples, inequalities,
            # displays and unknown TeX remain outside this review hint.
            # The original page must decide typography, never this detector.
            if (atom['role'] in {'text', 'paragraph', 'image_caption', 'chart_caption'}
                    and re.search(r'词元|标记|\btokens?\b',
                                  prose_run(n-1, -1)+prose_run(n+1, 1), re.I)
                    and re.fullmatch(r'\s*<\s*(?:[A-Za-z]{2,24}'
                        r'|\\(?:mathrm|text)\s*\{\s*[A-Za-z]{2,24}\s*\})\s*>\s*',
                        formula)):
                reasons.append('possible_literal_token_label_inside_math')
            # A caption panel range may be protected as two roman formulas,
            # e.g. e followed by -f). Require the complete range marker and
            # translated caption prose; subtraction within an expression is
            # insufficient evidence. Only request comparison with the figure.
            roman = r'(?<!\\)\\(?:mathrm|text)\s*\{\s*'
            if (atom['role'] in {'image_caption', 'chart_caption'}
                    and re.search(r'[\u3400-\u9fff]',
                                  prose_run(n-1, -1)+prose_run(n+1, 1))
                    and re.fullmatch(r'\s*(?:'+roman+r'[a-z]\s*[-–]\s*[a-z]\s*\)\s*\}'
                        r'|'+roman+r'[a-z]\s*\}\s*'+roman+r'[-–]\s*[a-z]\s*\)\s*\})\s*',
                        formula)):
                reasons.append('possible_panel_range_label_inside_math')
            # A quotation stroke or a split expression can become a script
            # before its base. TeX accepts this and faithfully preserves the
            # defect through translation. Require adjacent translated prose
            # and a complete simple script followed by a variable; explicit
            # empty bases (e.g. isotope notation) are outside this hint.
            # A genuine prescript may still match, so never repair it here.
            if (atom['role'] in {'text', 'paragraph', 'image_caption', 'chart_caption'}
                    and re.search(r'[\u3400-\u9fff]',
                                  prose_run(n-1, -1)+prose_run(n+1, 1))
                    and re.match(
                        r'\s*[_^]\s*(?:\{\s*(?:[A-Za-z0-9]+'
                        r'|\\(?:mathrm|mathbf|mathit)\s*\{\s*[A-Za-z0-9]+\s*\})'
                        r'\s*\}|[A-Za-z0-9])'
                        r'\s*(?:[A-Za-z]|\\(?:mathrm|mathbf|mathit)\s*\{\s*[A-Za-z])',
                        formula)):
                reasons.append('possible_leading_script_without_base')
            # Short prose connectives evade the long-word hint when OCR
            # protects them as roman math. Require a complete flat wrapper
            # and adjacent Chinese prose in the same source group. A genuine
            # symbol can still match, so report evidence without rewriting.
            if (atom['role'] in {'text', 'paragraph', 'image_caption', 'chart_caption'}
                    and re.search(r'[\u3400-\u9fff]',
                                  prose_run(n-1, -1)+prose_run(n+1, 1))
                    and re.search(
                        r'(?<!\\)\\(?:mathrm|text)\s*\{[\s~]*'
                        r'(?:[Bb][\s~]*[Yy]|[Aa][\s~]*[Ss])[\s~]*\}', formula)):
                reasons.append('possible_short_prose_connective_inside_math')
            # A wrapped prose word can lose its final syllable to a protected
            # tuple. Short fragments evade ordinary long-word diagnostics.
            # Require a font-wrapped prefix directly before an angle tuple
            # with at least three fields; comparisons and plain tuples do not
            # establish this boundary. A genuine named tuple constructor can
            # look the same, so only request original-page review.
            if re.search(
                    r'\\(?:operatorname|mathrm|text)\s*\{\s*(?:[A-Za-z]\s*){2,}\}'
                    r'\s*<\s*\}?[\s&{]*[^<>]*,[^<>]*,[^<>]*>', formula):
                reasons.append('possible_prose_prefix_inside_inline_tuple')
            # A protected formula can swallow an English connective and the
            # next prose list marker. In Chinese prose this survives literally
            # and may be repeated by translation. Keep the diagnostic tied to
            # an explicit connective/roman marker, not a variable named i or
            # an ordinary mathematical condition. Never move source content.
            if (atom['role'] in {'text', 'paragraph', 'image_caption', 'chart_caption'}
                    and re.search(r'[\u3400-\u9fff]',
                                  prose_run(n-1, -1)+prose_run(n+1, 1))
                    and re.search(
                        r'\\(?:mathrm|text)\s*\{\s*(?:o\s*r|a\s*n\s*d)\s*\}'
                        r'\s*\(\s*(?:\\(?:mathrm|text)\s*\{\s*(?:i\s*){1,4}\}'
                        r'|i{1,4})\s*\)\s*$', formula)):
                reasons.append('possible_prose_enumeration_inside_math')
            # A truncated function can still compile when its final parameter
            # and closing bracket leaked into prose. Require both halves of
            # this boundary; an open interval or a bracket alone is ambiguous.
            brackets = re.findall(r'(?<!\\)[\[\]]', formula)
            if (brackets.count('[') == brackets.count(']')+1
                    and re.search(r'[A-Za-z}]\s*\[', formula)
                    and re.match(r'\s*[,，、]\s*[A-Za-z\u0370-\u03ff]\s*\]',
                                 prose_run(n+1, 1))
                    and following and following['role'] in {
                        'text', 'paragraph', 'image_caption', 'chart_caption'}):
                reasons.append('possible_split_inline_bracket_argument')
            # A short parameter value can retain OCR's prose-closing marks
            # inside its protected formula, followed by the translated close
            # again. Restrict this to a complete flat numeric equality and a
            # Chinese closing mark; split expressions and intervals abstain.
            # This is evidence to inspect, never permission to strip marks.
            if (re.fullmatch(r'\s*[A-Za-z]\s*=\s*[-+]?\d+(?:\.\d+)?\s*(?:[)\]]\s*)+', formula)
                    and re.match(r'\s*[）】]', prose_run(n+1, 1))):
                reasons.append('possible_repeated_closing_prose_delimiter')
            if (re.search(r'[\u3400-\u9fff]', prose_run(n-1, -1)+prose_run(n+1, 1))
                    and inline_ordinal(formula)):
                reasons.append('english_ordinal_suffix_inside_translated_math')
            # These are candidates only: a period can have mathematical
            # meaning, so native-page comparison must decide its ownership.
            if (re.search(r'(?<![.\\])\.\s*$', formula)
                    and not re.search(r'\\(?:left|right)\s*\.\s*$', formula)):
                if re.match(r'\s*[。，；：！？]', after):
                    reasons.append('math_period_before_prose_punctuation')
                elif re.match(r'\s*[\u3400-\u9fff]', after):
                    reasons.append('math_period_before_prose_continuation')
            if re.search(r'(?<![A-Za-z])(?:e\s*\.\s*g|i\s*\.\s*e)\s*\.', formula):
                reasons.append('prose_abbreviation_inside_math')
            # A question ending an English sentence can be captured inside
            # its last protected formula. Chinese translation then leaves it
            # in the middle of a question or repeats the punctuation. A bare
            # terminal mark is only a candidate: unknown values and annotated
            # relations may legitimately use ?. Never remove it here.
            if (re.search(r'(?<![\\?])\?\s*$', formula)
                    and formula.rstrip()[:-1].strip()
                    and re.match(r'\s*[\u3400-\u9fff，。；：！？]', prose_run(n+1, 1))):
                reasons.append('possible_prose_question_mark_inside_math')
            if re.search(r'(?<!\\)[,;]\s*$', formula):
                if re.match(r'\s*[，、；。]', after):
                    reasons.append('math_separator_before_prose_punctuation')
                elif re.match(r'\s*[\u3400-\u9fff]', after):
                    reasons.append('math_separator_before_prose_continuation')
            reasons.extend(_opaque_prose_reasons(formula))
            reasons.extend(_delimiter_reasons(formula))
            # Placeholder counts alone cannot catch a visible second copy of
            # the protected operator. Compare both text/math boundaries; this
            # remains a review candidate, including in searchable captions.
            for command, glyph in [('times', '×'), ('div', '÷'),
                                   ('cdot', '⋅'), ('otimes', '⊗')]:
                if ((re.match(r'\s*\\'+command+r'\b', formula)
                     and prose_run(n-1, -1).rstrip().endswith(glyph))
                        or (re.search(r'\\'+command+r'\s*$', formula)
                            and prose_run(n+1, 1).lstrip().startswith(glyph))):
                    reasons.append('possible_repeated_boundary_operator')
                    break
            # A protected leaf can retain a truncated tensor dimension such
            # as R^D followed by a bare multiplication operator. Diagnose it
            # even when TeX accepts it; only the original proves the operand.
            right = n+1
            while (right < len(atoms) and atoms[right]['kind'] == 'text'
                   and not visible(atoms[right]).strip()):
                right += 1
            operand = atoms[right] if right < len(atoms) else None
            right_operand = (operand and operand['kind'] == 'math'
                and visible(operand).strip()
                and not re.match(r'\s*\\(?:times|otimes|cdot)\b', visible(operand)))
            right_operand = right_operand or (operand and operand['kind'] == 'text'
                and re.match(r'\s*(?:[A-Za-z0-9(]|\\[A-Za-z])', visible(operand)))
            if re.search(r'\\(?:times|otimes)\s*$', formula) and not right_operand:
                reasons.append('possible_incomplete_inline_product')
            # A complete operand can be left in ordinary prose after a
            # protected sum, losing its mathematical font and role. Even a
            # compilable trailing + needs the original page, rather than a
            # guessed operand or automatic merge. A separate math leaf is
            # legitimate; scripts and unary signs are not this boundary.
            if re.search(r'[A-Za-z0-9}\])]\s*[+-]\s*$', formula):
                if (operand and operand['kind'] == 'text'
                        and re.match(r'\s*[A-Za-z](?![A-Za-z0-9_])', visible(operand))
                        and operand['role'] in {'text', 'paragraph', 'image_caption', 'chart_caption'}):
                    reasons.append('possible_split_inline_additive_operand')
                elif not right_operand:
                    reasons.append('possible_incomplete_inline_sum')
            # A name can be duplicated across the text/math boundary, with a
            # subscript either attached to the name or left in a base-less leaf.
            # Superscripts can be legitimate exercise stars and footnote calls.
            if re.match(r'\s*_', formula):
                reasons.append('possible_script_without_base')
            if repeated_function_prefix(before, formula):
                reasons.append('possible_repeated_function_prefix')
            elif ((isolated := re.fullmatch(r'\s*[。！？；，：]?\s*([A-Za-z])\s*', before))
                    and re.match(r'\s*'+re.escape(isolated[1])+r'\s*\[', formula)
                    and any(a['kind']=='text' and re.search(r'[\u3400-\u9fff]', visible(a)) for a in atoms)):
                # The duplicate may be an entire tiny leaf between two
                # translated sentences. Chinese context belongs to this same
                # group; an isolated English function declaration stays clear.
                reasons.append('possible_repeated_function_prefix')
            # A named function can lose its script structure across three
            # leaves: prose "Name", a small variable, then its arguments.
            # Only flag the boundary; a variable following a name does not
            # prove that it should be a subscript without the original page.
            next_math = atoms[n+1] if n+1 < len(atoms) else None
            if (re.search(r'(?<![A-Za-z])[A-Za-z]{2,}\s*$', before)
                    and re.fullmatch(r'\s*(?:[A-Za-z]|\\(?:mathbf|mathrm)\s*\{\s*[A-Za-z]\s*\})\s*', formula)
                    and next_math and next_math['kind'] == 'math'
                    and re.match(r'\s*\[', visible(next_math))):
                reasons.append('possible_split_function_script')
            # An operator name split across a text/math boundary cannot be
            # recovered from the formula placeholder alone.
            if (re.search(r'(?<![A-Za-z])(?:mi(?:n[A-Za-z]?)?|argma)\s*$', before)
                    and re.match(r'\s*(?:\{\s*)?\\mathrm\s*\{', formula)):
                reasons.append('possible_split_operator')
            # A named function can be ordinary prose while its bracketed
            # argument is protected math. This permits a line break inside
            # log[Pr(...)] and loses the operator's mathematical role. Only
            # surface a review hint in translated prose; a mention of the
            # function name can be intentional and must never be merged here.
            if (atom['role'] in {'text', 'paragraph', 'image_caption', 'chart_caption'}
                    and re.search(r'[\u3400-\u9fff]',
                                  prose_run(n-1, -1)+prose_run(n+1, 1))
                    and re.search(r'(?<![A-Za-z\\])(?:log|ln|exp|sin|cos|tan)\s*$',
                                  prose_run(n-1, -1))
                    and re.match(r'\s*(?:\\left\s*)?[\[(]', formula)):
                reasons.append('possible_split_named_function')
            if reasons:
                issues.append(dict(atom=atom['id'], page=atom['page']+1,
                    group=atom['group'], reasons=reasons, formula=formula,
                    preceding_prose=before, following_prose=after))
    from book_pipeline.publishing.native_article_review import native_article_issues
    return issues + native_article_issues(index, corrections)
