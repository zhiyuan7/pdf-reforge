"""Separate native prose paragraphs with independently visible line spacing."""
from copy import deepcopy
import re
from statistics import median


def split_internal_run_in_paragraphs(rows, lookup):
    """Recover an internal run-in paragraph from its gap and live bold prefix.

    A larger bold label can defeat uniform-size paragraph detection. Require
    ordinary aligned prose on both sides, a short completed sentence before
    the gap, and an inline roman body after the colon. Mathematics and lists
    cannot establish this boundary.
    """
    result = []
    bold = lambda s: bool(re.search(r'Bold|CMBX', s.get('font', ''), re.I))
    for original in rows:
        parts = original.get('parts', [])
        ids = [sid for p in parts for sid in p.get('spans', [])]
        ink = [lookup[sid] for sid in ids]
        if (original.get('type') not in {'text', 'paragraph'} or not ink
                or any(p.get('kind') != 'text' or not p.get('spans') for p in parts)
                or any(len(s.get('bbox', [])) != 4 or len(s.get('origin', [])) != 2
                       or s.get('size', 0) <= 0 for s in ink)):
            result.append(deepcopy(original)); continue
        size = median(s['size'] for s in ink)
        height = median(s['bbox'][3]-s['bbox'][1] for s in ink)
        if height <= 0 or any(not .85*size <= s['size'] <= 1.2*size for s in ink):
            result.append(deepcopy(original)); continue
        lines = []
        for sid, span in zip(ids, ink):
            if not lines or abs(span['origin'][1]-lines[-1][0][1]['origin'][1]) > .3*height:
                lines.append([])
            lines[-1].append((sid, span))
        info = [dict(y=median(s['origin'][1] for _, s in line),
                     x0=min(s['bbox'][0] for _, s in line),
                     x1=max(s['bbox'][2] for _, s in line),
                     text=''.join(s['text'] for _, s in line).strip()) for line in lines]
        steps = [b['y']-a['y'] for a, b in zip(info, info[1:])]
        leading = median(steps) if steps else 0
        left = median(r['x0'] for r in info)
        right = max(r['x1'] for r in info)
        width = right-left
        if (len(lines) < 6 or leading <= 0 or width < .25
                or any(d <= 0 for d in steps)
                or any(abs(r['x0']-left) > .003 for r in info)
                or any(re.match(r'^(?:[•◦▪‣]|\d+[.)]|[a-z][.)])\s', r['text']) for r in info)):
            result.append(deepcopy(original)); continue
        cuts = []
        for n in range(3, len(lines)-2):
            prefix = []
            for sid, s in lines[n]:
                if s['text'].strip() and not bold(s): break
                prefix.append(sid)
            label = ''.join(lookup[s]['text'] for s in prefix).strip()
            tail = [s for sid, s in lines[n] if sid not in prefix and s['text'].strip()]
            if (not 4 <= len(label) <= 120 or not label.endswith((':', '：'))
                    or re.match(r'^(?:\d|Chapter\b|Part\b)', label, re.I)
                    or not tail or any(bold(s) for s in tail)
                    or sum(len(s['text'].strip()) for s in tail) < 12
                    or any(abs(s['size']-size) > .05*size for s in tail)
                    or not 1.6*leading <= steps[n-1] <= 2.8*leading
                    or any(not .9*leading <= steps[k] <= 1.1*leading
                           for k in (n-2, n, n+1))
                    or info[n-1]['x1'] > right-.12*width
                    or not re.search(r'[.!?][\"\u201d\u2019)]*$', info[n-1]['text'])
                    or abs(info[n-2]['x1']-right) > .025*width
                    or abs(info[n]['x1']-right) > .025*width):
                continue
            cuts.append(n)
        if not cuts:
            result.append(deepcopy(original)); continue
        for start, end in zip([0, *cuts], [*cuts, len(lines)]):
            owned = {sid for line in lines[start:end] for sid, _ in line}
            row = deepcopy(original)
            row['parts'] = [{**deepcopy(p), 'spans': [sid for sid in p['spans'] if sid in owned]}
                            for p in parts if any(sid in owned for sid in p['spans'])]
            boxes = [lookup[s]['bbox'] for s in owned]
            row['bbox'] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                           max(b[2] for b in boxes), max(b[3] for b in boxes)]
            if start:
                row['type'] = 'paragraph_title'
                row['native_paragraph_start'] = dict(method='native_gap_bold_run_in_v1',
                    previous_span=lines[start-1][-1][0], first_span=lines[start][0][0])
            result.append(row)
    return result


def join_native_prose_around_margin_notes(rows, lookup):
    """Join an unfinished native sentence across independently proven notes.

    The body must continue on its ordinary baseline grid and column. Smaller,
    differently colored lateral text stays separate; row boxes alone cannot
    establish either the continuation or the note role.
    """
    def spans(row):
        parts = row.get('parts', [])
        if not parts or any(p.get('kind') != 'text' or not p.get('spans') for p in parts):
            return []
        ink = [lookup[sid] for p in parts for sid in p['spans']]
        if any(len(s.get('origin', [])) != 2 or len(s.get('bbox', [])) != 4
               or s.get('size', 0) <= 0 or 'color' not in s for s in ink):
            return []
        return ink

    def lines(ink):
        result = []
        for s in ink:
            if not result or abs(s['origin'][1]-result[-1][0]['origin'][1]) > .001:
                result.append([])
            result[-1].append(s)
        return result

    result, pos = [], 0
    while pos < len(rows):
        row = deepcopy(rows[pos]); ink = spans(row)
        body = lines(ink)
        end = pos+1
        while end < min(pos+4, len(rows)):
            candidate = rows[end]
            note = spans(candidate)
            if not (ink and note and candidate.get('type') in {'text', 'paragraph', 'aside_text'}
                    and max(s['size'] for s in note) < .86*min(s['size'] for s in ink)
                    and len({s['color'] for s in note}) == 1
                    and note[0]['color'] not in {s['color'] for s in ink}):
                break
            end += 1
        following = rows[end] if end < len(rows) else {}
        tail = spans(following)
        accepted = False
        if (end > pos+1 and len(body) >= 4 and tail
                and row.get('type') in {'text', 'paragraph'}
                and following.get('type') in {'text', 'paragraph'}
                and not following.get('native_paragraph_start')
                and len({s['color'] for s in ink+tail}) == 1
                and max(s['size'] for s in ink+tail) <= 1.05*min(s['size'] for s in ink+tail)
                and not re.match(r'\s*(?:[•◦▪‣]|\d+[.)]|[a-z][.)])\s', ink[0]['text'])
                and re.search(r'[A-Za-z]$', ''.join(s['text'] for s in ink).strip())
                and re.match(r'[a-z]', ''.join(s['text'] for s in tail).lstrip())
                and not re.search(r'Bold|CMBX', tail[0].get('font', ''), re.I)):
            leading = median(b[0]['origin'][1]-a[0]['origin'][1] for a, b in zip(body, body[1:]))
            left = median(min(s['bbox'][0] for s in line) for line in body[1:])
            right = max(s['bbox'][2] for s in ink)
            width = right-left
            tail_lines = lines(tail)
            notes = [s for r in rows[pos+1:end] for s in spans(r)]
            accepted = (leading > 0 and width > .25
                and all(abs((b[0]['origin'][1]-a[0]['origin'][1])-leading) < .1*leading
                        for a, b in zip(body+tail_lines, (body+tail_lines)[1:]))
                and abs(max(s['bbox'][2] for s in body[-1])-right) < .02*width
                and all(abs(min(s['bbox'][0] for s in line)-left) < .005 for line in body[1:])
                and all(abs(min(s['bbox'][0] for s in line)-left) < .005 for line in tail_lines)
                and all(s['bbox'][2] <= right+.005 for s in tail)
                and (max(s['bbox'][2] for s in notes) < left-.02
                     or min(s['bbox'][0] for s in notes) > right+.02)
                and max(s['bbox'][2] for s in notes)-min(s['bbox'][0] for s in notes) < .3*width
                and all(body[-1][0]['origin'][1]-3*leading <= s['origin'][1]
                        <= tail_lines[0][0]['origin'][1]+leading for s in notes))
        if accepted:
            row['parts'].extend(deepcopy(following['parts']))
            owned = ink+tail
            row['bbox'] = [min(s['bbox'][0] for s in owned), min(s['bbox'][1] for s in owned),
                           max(s['bbox'][2] for s in owned), max(s['bbox'][3] for s in owned)]
            row['native_margin_continuation'] = dict(method='native_baseline_lateral_note_v1',
                previous_span=ink[-1]['id'], first_span=tail[0]['id'])
            result.extend([row, *deepcopy(rows[pos+1:end])])
            pos = end+1
        else:
            result.append(row); pos += 1
    return result


def split_native_prose_paragraphs(rows, lookup):
    """Preserve parts while separating short sentence ends from new paragraphs.

    Only the uniformly aligned text prefix proves boundaries. Later inline
    mathematics stays intact in the final paragraph; it cannot prove a cut.
    Lists, mixed sizes, missing baselines and uncertain columns abstain.
    """
    result = []
    for original in rows:
        row = deepcopy(original)
        parts = row.get('parts', [])
        ids = [sid for part in parts for sid in part.get('spans', [])]
        prefix_parts = []
        for part in parts:
            if part.get('kind') != 'text':
                break
            prefix_parts.append(part)
        prefix_ids = [sid for part in prefix_parts for sid in part.get('spans', [])]
        spans = [lookup[sid] for sid in prefix_ids]
        if (row.get('type') not in {'text', 'paragraph'} or not spans
                or any(part.get('kind') not in {'text', 'math'} or not part.get('spans')
                       for part in parts)
                or any(len(lookup[sid].get('bbox', [])) != 4 for sid in ids)
                or any(not isinstance(s.get('origin'), list) or len(s['origin']) != 2
                       or s.get('size', 0) <= 0 or len(s.get('bbox', [])) != 4
                       for s in spans)):
            result.append(row)
            continue
        size = median(s['size'] for s in spans)
        if any(abs(s['size']-size) > .05*size for s in spans):
            result.append(row)
            continue
        lines = []
        for sid, span in zip(prefix_ids, spans):
            if not lines or abs(span['origin'][1]-lines[-1]['baseline']) > .001:
                lines.append(dict(baseline=span['origin'][1], ids=[], spans=[]))
            lines[-1]['ids'].append(sid)
            lines[-1]['spans'].append(span)
        if len(lines) < 6:
            result.append(row)
            continue
        for line in lines:
            ink = line['spans']
            line.update(x0=min(s['bbox'][0] for s in ink), x1=max(s['bbox'][2] for s in ink),
                        text=''.join(s['text'] for s in ink).strip())
        steps = [b['baseline']-a['baseline'] for a, b in zip(lines, lines[1:])]
        leading = median(steps)
        left = median(line['x0'] for line in lines)
        right = max(line['x1'] for line in lines)
        width = right-left
        if (leading <= 0 or width < .25 or any(step <= 0 for step in steps)
                or any(abs(line['x0']-left) > .003 for line in lines)
                or any(re.match(r'^(?:[\u2022\u2013\u2014]|\d+[.)]|[a-z][.)])\s', line['text'])
                       for line in lines)):
            result.append(row)
            continue
        cuts = []
        for n in range(2, len(lines)-1):
            before, end, start, after = lines[n-2:n+2]
            if (1.25*leading <= steps[n-1] <= 1.8*leading
                    and .9*leading <= steps[n-2] <= 1.1*leading
                    and .9*leading <= steps[n] <= 1.1*leading
                    and abs(before['x1']-right) <= .025*width
                    and abs(start['x1']-right) <= .025*width
                    and end['x1'] < right-.12*width
                    and re.search(r'[.!?][\"\u201d\u2019)]*$', end['text'])
                    and re.match(r'[A-Z]', start['text'])):
                cuts.append(n)
        if not cuts:
            result.append(row)
            continue
        for start, end in zip([0, *cuts], [*cuts, len(lines)]):
            owned = {sid for line in lines[start:end] for sid in line['ids']}
            if end == len(lines):
                owned.update(ids[len(prefix_ids):])
            paragraph = deepcopy(row)
            if start:
                paragraph['native_paragraph_start'] = dict(
                    method='native_spacing_short_sentence_end_v1',
                    previous_span=lines[start-1]['ids'][-1], first_span=lines[start]['ids'][0])
            paragraph['parts'] = []
            for part in parts:
                kept = [sid for sid in part['spans'] if sid in owned]
                if kept:
                    paragraph['parts'].append({**deepcopy(part), 'spans': kept})
            boxes = [lookup[sid]['bbox'] for sid in owned]
            paragraph['bbox'] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                 max(b[2] for b in boxes), max(b[3] for b in boxes)]
            result.append(paragraph)
    return result


def split_indented_math_paragraphs(rows, lookup):
    """Recover indented prose starts without splitting inline math parts.

    A completed line, an ordinary capitalized inset line, subsequent
    full-column wraps and consistent native baselines prove the boundary.
    A full-width sentence end is accepted only on an initial lowercase
    continuation line, with three following wraps at the common column edge.
    Scripts are assigned to the nearest full-size baseline. Every part must
    stay on one side of a cut; display math, lists and uncertain ink abstain.
    Coordinates are the normalized native span coordinates.
    """
    result = []
    for original in rows:
        parts = original.get('parts', [])
        ids = [sid for p in parts for sid in p.get('spans', [])]
        if (original.get('type') not in {'text', 'paragraph'} or not ids
                or len(ids) != len(set(ids))
                or any(p.get('kind') not in {'text', 'math'} or not p.get('spans') for p in parts)
                or any(sid not in lookup or len(lookup[sid].get('bbox', [])) != 4
                       or len(lookup[sid].get('origin', [])) != 2
                       or lookup[sid].get('size', 0) <= 0 for sid in ids)):
            result.append(deepcopy(original)); continue
        text_ids = [sid for p in parts if p['kind'] == 'text' for sid in p['spans']
                    if lookup[sid]['text'].strip()]
        if not text_ids:
            result.append(deepcopy(original)); continue
        size = median(lookup[sid]['size'] for sid in text_ids)
        height = median(lookup[sid]['bbox'][3]-lookup[sid]['bbox'][1] for sid in text_ids)
        if (height <= 0 or any(abs(lookup[sid]['size']-size) > .05*size for sid in text_ids)
                or len({lookup[sid].get('color') for sid in text_ids}) > 1):
            result.append(deepcopy(original)); continue
        bases = sorted(lookup[sid]['origin'][1] for sid in ids
                       if lookup[sid]['text'].strip() and lookup[sid]['size'] >= .85*size)
        ys = []
        for y in bases:
            if not ys or y-ys[-1][-1] > .3*height: ys.append([])
            ys[-1].append(y)
        baselines = [median(v) for v in ys]
        if len(baselines) < 4:
            result.append(deepcopy(original)); continue
        owners = {sid: min(range(len(baselines)), key=lambda n: abs(lookup[sid]['origin'][1]-baselines[n]))
                  for sid in ids}
        if any(abs(lookup[sid]['origin'][1]-baselines[owners[sid]]) > .75*height for sid in ids):
            result.append(deepcopy(original)); continue
        lines = []
        for n, y in enumerate(baselines):
            ink = sorted((lookup[sid] for sid in ids if owners[sid] == n and lookup[sid]['text'].strip()),
                         key=lambda s:s['bbox'][0])
            lines.append(dict(y=y, x0=min(s['bbox'][0] for s in ink),
                              x1=max(s['bbox'][2] for s in ink),
                              text=''.join(s['text'] for s in ink)))
        leading = median(b['y']-a['y'] for a,b in zip(lines,lines[1:]))
        left = min(l['x0'] for l in lines); right = max(l['x1'] for l in lines); width = right-left
        if (leading <= 0 or width < .25
                or any(not .9*leading <= b['y']-a['y'] <= 1.3*leading
                       for a,b in zip(lines,lines[1:]))
                or any(re.match(r'^(?:[•◦▪‣]|[\(]?(?:\d+|[a-z])[.)])', l['text']) for l in lines)):
            result.append(deepcopy(original)); continue
        cuts = []
        for n in range(1,len(lines)-2):
            end,start = lines[n-1:n+1]
            first_ids = [sid for sid in text_ids if owners[sid] == n]
            full_continuation = (
                n == 1 and len(lines) >= 5
                and re.match(r'[a-z]', end['text'].lstrip())
                and abs(end['x0']-left) <= .003
                and right-.08*width < end['x1'] <= right+.025*width
                and all(abs(l['x0']-left) <= .003 for l in lines[n+1:n+4]))
            if (not first_ids or not re.match(r'[A-Z]', lookup[first_ids[0]]['text'].lstrip())
                    or re.search(r'Bold|CMBX', lookup[first_ids[0]].get('font',''), re.I)
                    or not re.search(r'[.!?][\"\u201d\u2019)]*$', end['text'])
                    or (end['x1'] > right-.08*width and not full_continuation)
                    or not .025*width <= start['x0']-left <= .08*width
                    or abs(start['x1']-right) > .025*width
                    or any(abs(l['x0']-left) > .003 for l in lines[n+1:n+3])
                    or any(min(owners[sid] for sid in p['spans']) < n <= max(owners[sid] for sid in p['spans'])
                           for p in parts if p['kind'] == 'math')):
                continue
            cuts.append(n)
        if (not cuts or any(abs(l['x0']-left) > .003 and n not in {0,*cuts}
                            for n,l in enumerate(lines))):
            result.append(deepcopy(original)); continue
        for start,end in zip([0,*cuts],[*cuts,len(lines)]):
            owned = {sid for sid in ids if start <= owners[sid] < end}
            row = deepcopy(original)
            row['parts'] = [{**deepcopy(p),'spans':[sid for sid in p['spans'] if sid in owned]}
                            for p in parts if any(sid in owned for sid in p['spans'])]
            boxes = [lookup[sid]['bbox'] for sid in owned]
            row['bbox'] = [min(b[0] for b in boxes),min(b[1] for b in boxes),
                           max(b[2] for b in boxes),max(b[3] for b in boxes)]
            if start:
                row['native_paragraph_start'] = dict(method='native_indented_math_prose_v1',
                    first_span=next(sid for sid in ids if owners[sid] == start))
            result.append(row)
    return result
