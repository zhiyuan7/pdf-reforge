"""Recover reviewed example ink and literal labeled rows from native glyphs.

Uniform ink needs no character-offset mapping after translation. Label rows
require exact values and repeated native bold labels, even when labels translate.
"""
from collections import Counter
from pathlib import Path
import re
from statistics import median

from book_pipeline.publishing.native_lateral import native_groups


INK_METHOD = 'native_uniform_block_ink_v1'


def native_examples(index, registry=(), exclusions=(), changed=(), *, pages=()):
    source = index.source.get('source_pdf')
    if not pages or not source or not Path(source).is_file():
        return {}, {}
    groups = [g for g in native_groups(index) if g['page']+1 in pages
              and all(a['kind'] == 'text' and a['role'] in {'text', 'paragraph'}
                      and not a.get('recovery_issue') and a['id'] not in changed for a in g['atoms'])
              and not any(r['lo'] < g['hi'] and g['lo'] < r['hi'] for r in [*registry, *exclusions])]
    import pymupdf
    ink, labels = {}, {}
    compact = lambda text: re.sub(r'\s+', '', text)
    with pymupdf.open(source) as pdf:
        for number in sorted({g['page'] for g in groups}):
            page = pdf[number]
            glyphs = [dict(c, color=s['color'], bold=bool(s['flags'] & 16), size=s['size'])
                      for b in page.get_text('rawdict')['blocks'] for l in b.get('lines', [])
                      if l.get('dir') == (1., 0.) for s in l['spans'] for c in s['chars']]
            def observed(box):
                clip = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                       for n,v in enumerate(box)))+(-.6,-.6,.6,.6)
                return [c for c in glyphs if clip.contains(pymupdf.Point(
                    (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2))]
            for group in (g for g in groups if g['page'] == number):
                chars = observed(group['bbox'])
                colors = {c['color'] for c in chars if c['c'].strip()}
                # Never infer the offsets of a mixed-color translated block.
                if len(colors) == 1:
                    color = next(iter(colors))
                    rgb = [(color>>shift & 255)/255 for shift in (16,8,0)]
                    for atom in group['atoms']:
                        if max(rgb)-min(rgb) > .08 and not atom.get('source_text_runs'):
                            ink[atom['id']] = [dict(start=0, end=atom['length'], color=rgb,
                                method=INK_METHOD, page=number+1, bbox=group['bbox'])]
                # Bold field labels are genuine row boundaries, unlike the
                # ordinary physical line wraps inside their example values.
                # Require repeated labels and an exact complete glyph match.
                if len(group['atoms']) != 1:
                    continue
                atom = group['atoms'][0]
                if compact(atom['content']) != compact(''.join(c['c'] for c in chars)):
                    continue
                candidates = []
                for start,c in enumerate(chars):
                    if not c['bold'] or not c['c'].strip():
                        continue
                    previous = chars[start-1] if start else None
                    if previous and (previous['bold'] or abs(previous['origin'][1]-c['origin'][1]) < .5*c['size']):
                        continue
                    end = start
                    while end < len(chars) and chars[end]['bold'] and abs(chars[end]['origin'][1]-c['origin'][1]) < .3*c['size']:
                        end += 1
                    text = ''.join(v['c'] for v in chars[start:end]).strip()
                    if (3 <= len(text) <= 60 and text.endswith((':','：'))
                            and abs(c['bbox'][0]-group['bbox'][0]*page.rect.width) <= c['size']*.6):
                        candidates.append(text)
                counts = Counter(candidates)
                if len(counts) < 2 or sum(counts.values()) < 4:
                    # Individual source blocks can each hold a single example
                    # row. Verify the same labels recur elsewhere on the page.
                    all_bold = ''.join(c['c'] if c['bold'] else '\n' for c in glyphs)
                    if not candidates or any(all_bold.count(t) < 2 for t in candidates):
                        continue
                cursor, runs = 0, []
                for text in candidates:
                    found = re.search(r'\s+'.join(re.escape(w) for w in text.split()), atom['content'][cursor:])
                    if not found:
                        runs = []
                        break
                    start, end = cursor+found.start(), cursor+found.end()
                    runs.append(dict(start=start, end=end, quote=atom['content'][start:end],
                                     method='native_literal_example_label', page=number+1))
                    cursor = end
                if runs and not atom['content'][:runs[0]['start']].strip():
                    labels[atom['id']] = runs
            translated_ink, translated_labels = translated_literal_rows(
                index, [g for g in groups if g['page'] == number], observed,
                page.rect.width, number+1)
            ink.update(translated_ink)
            labels.update(translated_labels)
    return ink, labels


def translated_literal_rows(index, groups, observed, width, page):
    """Map translated labels only through complete, unchanged example values.

    No language dictionary or label-word splitting: native bold row starts,
    exact values, bijective labels and repeated alternating pairs must agree.
    A failed block cannot supply partial rows or color offsets.
    """
    provisional, colors = {}, {}
    for group in groups:
        if len(group['atoms']) != 1:
            continue
        atom = group['atoms'][0]
        chars = observed(group['bbox'])
        starts = []
        for n, c in enumerate(chars):
            if not c['bold'] or not c['c'].strip():
                continue
            if n and (chars[n-1]['bold'] or
                      abs(chars[n-1]['origin'][1]-c['origin'][1]) < .5*c['size']):
                continue
            end = n
            while (end < len(chars) and chars[end]['bold'] and
                   abs(chars[end]['origin'][1]-c['origin'][1]) < .3*c['size']):
                end += 1
            label = ''.join(v['c'] for v in chars[n:end]).strip()
            if (3 <= len(label) <= 60 and label.endswith((':', '：')) and
                    abs(c['bbox'][0]-group['bbox'][0]*width) <= c['size']*.6):
                starts.append((n, end, label))
        if not starts or any(c['c'].strip() for c in chars[:starts[0][0]]):
            continue
        live = atom['content']
        cursor, runs, ink = 0, [], []
        for row, (start, end, label) in enumerate(starts):
            stop = starts[row+1][0] if row+1 < len(starts) else len(chars)
            value = ''.join(c['c'] for c in chars[end:stop] if not c['c'].isspace())
            match = re.match(r'\s*([^\n:：]{3,60}[:：])\s*', live[cursor:])
            if not match or not value:
                break
            lo, hi = cursor+match.start(1), cursor+match.end(1)
            value_start = cursor+match.end()
            positions = [n for n in range(value_start, len(live)) if not live[n].isspace()]
            if ''.join(live[n] for n in positions[:len(value)]) != value:
                break
            cursor = positions[len(value)-1]+1
            runs.append(dict(start=lo, end=hi, quote=live[lo:hi], original_label=label,
                method='native_literal_example_label', page=page,
                value_start=value_start, value_end=cursor))
            row_colors = {c['color'] for c in chars[start:stop] if c['c'].strip()}
            spans = [(lo, cursor, row_colors)] if len(row_colors) == 1 else [
                (lo, hi, {c['color'] for c in chars[start:end] if c['c'].strip()}),
                (value_start, cursor, {c['color'] for c in chars[end:stop] if c['c'].strip()})]
            for a, z, palette in spans:
                if len(palette) != 1:
                    continue
                color = next(iter(palette))
                rgb = [(color >> shift & 255)/255 for shift in (16, 8, 0)]
                if max(rgb)-min(rgb) > .08:
                    ink.append(dict(start=a, end=z, color=rgb,
                        method=INK_METHOD, page=page, bbox=group['bbox']))
        else:
            if (not live[cursor:].strip() and
                    any(r['quote'] != r['original_label'] for r in runs)):
                provisional[atom['id']] = runs
                colors[atom['id']] = [] if atom.get('source_text_runs') else ink
    # The full source order (including omitted/edited groups) supplies barriers.
    pairs = literal_example_pairs(index, provisional)
    accepted = {a for pair in pairs for a in pair['atoms']}
    forward, backward = {}, {}
    for atom in accepted:
        for run in provisional[atom]:
            original, translated = run['original_label'], run['quote']
            forward.setdefault(original, set()).add(translated)
            backward.setdefault(translated, set()).add(original)
    if any(len(v) != 1 for v in [*forward.values(), *backward.values()]):
        return {}, {}
    return ({a: colors[a] for a in accepted if colors[a]},
            {a: provisional[a] for a in accepted})


def literal_example_pairs(index, labels, barriers=()):
    """Keep repeated, glyph-verified labeled examples in complete pairs.

    Labels alone do not imply a question/answer relationship. Require a run
    of at least two identical alternating label pairs on the same source page,
    without unrelated content or an intervening semantic/layout boundary.
    """
    groups = native_groups(index)
    chains, chain = [], []
    for group in groups:
        runs = labels.get(group['atoms'][0]['id']) if len(group['atoms']) == 1 else None
        if (not runs or any(r['lo'] < group['hi'] and group['lo'] < r['hi'] for r in barriers)):
            if chain: chains.append(chain)
            chain = []
            continue
        if chain and (chain[-1]['hi'] != group['lo'] or chain[-1]['page'] != group['page']):
            chains.append(chain); chain = []
        chain.append(dict(group, labels=[r['quote'] for r in runs],
            originals=[r.get('original_label', r['quote']) for r in runs]))
    if chain: chains.append(chain)
    result = []
    for chain in chains:
        sequence = [label for group in chain for label in group['labels']]
        originals = [label for group in chain for label in group['originals']]
        if (len(sequence) < 4 or len(sequence) % 2 or sequence[0] == sequence[1]
                or originals[0] == originals[1]
                or any(label != originals[n % 2] for n, label in enumerate(originals))
                or any(label != sequence[n % 2] for n, label in enumerate(sequence))):
            continue
        pending = []
        for group in chain:
            pending.append(group)
            if sum(len(g['labels']) for g in pending) % 2:
                continue
            result.append(dict(method='native_literal_example_pair', lo=pending[0]['lo'],
                hi=group['hi'], page=group['page']+1,
                atoms=[g['atoms'][0]['id'] for g in pending],
                labels=[label for g in pending for label in g['labels']]))
            pending = []
    return result


def literal_pair_attributions(index, pairs, barriers=()):
    """Keep a proven short, right-aligned citation with its example pair.

    A narrow box alone proves neither alignment nor ownership. Require the
    immediately following group, live single-line parentheses, a shared author
    and year, and the same native right edge as the labeled example values.
    """
    source = index.source.get('source_pdf')
    if not pairs or not source or not Path(source).is_file():
        return []
    groups = {g['lo']: g for g in native_groups(index)}
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for pair in pairs:
            group = groups.get(pair['hi'])
            if (not group or group['page']+1 != pair['page'] or len(group['atoms']) != 1
                    or not 0 <= group['page'] < len(pdf)
                    or any(r['lo'] < group['hi'] and group['lo'] < r['hi'] for r in barriers)):
                continue
            atom = group['atoms'][0]; text = atom['content'].strip()
            if (atom['kind'] != 'text' or atom['role'] not in {'text', 'paragraph'}
                    or atom.get('recovery_issue') or not 8 <= len(text) <= 120
                    or text[0] not in '(（' or text[-1] != (')' if text[0] == '(' else '）')):
                continue
            page = pdf[group['page']]
            box = pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                                    for n, v in enumerate(group['bbox'])))
            previous = index.atoms[index.ids[pair['atoms'][-1]]]
            edge = previous.get('bbox')
            if (not edge or not .1 <= group['bbox'][2]-group['bbox'][0] <= .4
                    or group['bbox'][0]-edge[0] < .15
                    or abs(group['bbox'][2]-edge[2])*page.rect.width > 1):
                continue
            lines = [l for b in page.get_text('dict', clip=box+(-.6, -.6, .6, .6))['blocks']
                     for l in b.get('lines', [])]
            if len(lines) != 1 or lines[0].get('dir') != (1., 0.):
                continue
            spans = lines[0]['spans']; native = ''.join(s['text'] for s in spans).strip()
            years = re.findall(r'(?<!\d)(?:18|19|20)\d{2}[a-z]?(?!\d)', native)
            name_pattern = r'(?<![A-Za-z])[A-Z][a-zA-Z]{2,}(?![A-Za-z])'
            names = set(re.findall(name_pattern, native))
            if (not native.startswith('(') or not native.endswith(')') or len(years) != 1
                    or re.findall(r'(?<!\d)(?:18|19|20)\d{2}[a-z]?(?!\d)', text) != years
                    or not names.intersection(re.findall(name_pattern, text))
                    or any(s['flags'] & 16 or max((s['color'] >> k & 255) for k in (16,8,0))
                           - min((s['color'] >> k & 255) for k in (16,8,0)) > .08*255 for s in spans)):
                continue
            size = max(s['size'] for s in spans)
            if (not 0 <= box.y0-edge[3]*page.rect.height <= 2*size
                    or abs(lines[0]['bbox'][2]-edge[2]*page.rect.width) > size*.6
                    or abs(lines[0]['bbox'][0]-box.x0) > size*.6
                    or not (box+(-.8,-.8,.8,.8)).contains(pymupdf.Rect(lines[0]['bbox']))
                    or lines[0]['bbox'][3]-lines[0]['bbox'][1] > 1.5*size):
                continue
            previous_box = pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                                             for n,v in enumerate(edge)))
            previous_sizes = [s['size'] for b in page.get_text('dict',clip=previous_box)['blocks']
                              for l in b.get('lines',[]) for s in l['spans'] if s['text'].strip()]
            if not previous_sizes or not .8 <= size/median(previous_sizes) <= 1.05:
                continue
            rows.append(dict(method='native_literal_example_attribution',
                lo=group['lo'], hi=group['hi'], atom=atom['id'], group=group['group'],
                page=group['page']+1, previous_pair_atoms=pair['atoms'],
                native_text=native, alignment='right', small=size < .95*median(previous_sizes)))
    return rows
