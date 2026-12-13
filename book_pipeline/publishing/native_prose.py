"""Repair page-local native prose fragmentation without changing source atoms.

Splits on a live source baseline or at a filled source-column line can seed a
chain. Continuations must resume at its left edge with ordinary line leading.
This is a layout decision, never a repair of a fragment's translated meaning.
"""
from collections import Counter
from pathlib import Path
import re
from statistics import median

from book_pipeline.publishing.native_lateral import native_groups


def _overlapping_wrap_glyphs(groups, glyphs, adjacent, page):
    """Partition a shared last/first baseline using live column wraps.

    Some native boxes cover the whole final line of the left fragment while
    the next box retains its inset first-line edge for all subsequent lines.
    Only reviewed pages call this; bounding-box overlap alone is insufficient.
    """
    import pymupdf
    result = {}
    def box(g):
        return pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                              for n,v in enumerate(g['bbox'])))
    def inside(c, r):
        return r.contains(pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                        (c['bbox'][1]+c['bbox'][3])/2))
    for left, right in zip(groups, groups[1:]):
        a, b = box(left), box(right)
        # A two-line union can include a separately serialized complete last
        # line, including its subscripts. Use live baselines to give that line
        # to the smaller box. The regular wrap checks below still decide
        # whether it belongs to the preceding paragraph.
        if (adjacent(left, right) and a.width >= .3*page.rect.width
                and abs(a.x0-b.x0) <= .6 and a.y0 < b.y0 < a.y1
                and abs(a.y1-b.y1) <= 2 and b.x1 <= a.x1+.6):
            ink = [c for c in glyphs if inside(c, a+(-.6,-.6,.6,.6))]
            tail = [c for c in glyphs if inside(c, b+(-.6,-.6,.6,.6))]
            if ink and tail:
                size = Counter(round(c['size'],1) for c in ink).most_common(1)[0][0]
                normal = [c for c in tail if c['size'] >= .85*size]
                if normal:
                    y = median(c['origin'][1] for c in normal)
                    prefix = [c for c in ink if c['origin'][1] < y-.3*size]
                    prefix_ids = {id(c) for c in prefix}
                    tail_ids = {id(c) for c in tail}
                    if (prefix and all(abs(c['origin'][1]-y) <= .3*size for c in normal)
                            and abs(min(c['bbox'][0] for c in normal)-a.x0) <= .25*size
                            and not prefix_ids & tail_ids
                            and {id(c) for c in ink} <= prefix_ids | tail_ids):
                        result[left['group']] = prefix
                        result[right['group']] = tail
                        continue
        # Both boxes can retain the full column edge when a hyphenated word
        # ends at the start of their shared baseline. The live word ending,
        # period and following capital identify one boundary independently of
        # the translated text. Other equal-left overlaps remain ambiguous.
        if (adjacent(left, right) and abs(a.x0-b.x0) <= .6
                and a.y0 < b.y0 < a.y1 < b.y1 and abs(a.x1-b.x1) <= 1):
            ink = sorted((c for c in glyphs if inside(c, a+(-.6,-.6,.6,.6))),
                         key=lambda c:(c['origin'][1],c['bbox'][0]))
            if ink:
                size = Counter(round(c['size'],1) for c in ink).most_common(1)[0][0]
                normal = [c for c in ink if c['size'] >= .85*size]
                y = max(c['origin'][1] for c in normal)
                shared = sorted((c for c in normal if abs(c['origin'][1]-y) <= .3*size),
                                key=lambda c:c['bbox'][0])
                previous = [c for c in normal if c['origin'][1] < y-.3*size]
                if previous:
                    py = max(c['origin'][1] for c in previous)
                    previous = sorted((c for c in previous if abs(c['origin'][1]-py) <= .3*size),
                                      key=lambda c:c['bbox'][0])
                    text = ''.join(c['c'] for c in shared)
                    end = re.match(r'^[a-z]{1,12}[.!?](?=[A-Z])',text)
                    if (end and previous[-1]['c'] == '-'
                            and .95*size <= y-py <= 1.5*size
                            and abs(shared[0]['bbox'][0]-a.x0) <= .25*size):
                        b.x0 = shared[end.end()]['bbox'][0]
        # A single line may be serialized as a whole-line box followed by
        # its own suffix box. Partition live ink at the suffix's actual edge;
        # equal-height boxes cannot use the multiline-wrap case below.
        if (adjacent(left, right) and a.width >= .3*page.rect.width
                and a.x0 < b.x0 < a.x1 and abs(a.x1-b.x1) <= 1
                and abs(a.y0-b.y0) <= .6 and abs(a.y1-b.y1) <= .6):
            chars=[c for c in glyphs if inside(c,a+(-.6,-.6,.6,.6))]
            if chars:
                size=Counter(round(c['size'],1) for c in chars).most_common(1)[0][0]
                normal=[c for c in chars if c['size']>=.85*size]
                prefix=[c for c in chars if c['bbox'][2]<=b.x0+.6]
                tail=[c for c in chars if c['bbox'][0]>=b.x0-.6]
                if (normal and prefix and tail
                        and max(c['origin'][1] for c in normal)-min(c['origin'][1] for c in normal)<=.3*size
                        and abs(min(c['bbox'][0] for c in tail)-b.x0)<=.6*size
                        and 0 <= min(c['bbox'][0] for c in tail)-max(c['bbox'][2] for c in prefix)<=1.8*size
                        and len(prefix)+len(tail)==len(chars)):
                    result[left['group']]=prefix
                    result[right['group']]=tail
                    continue
        if (not adjacent(left, right) or a.width < .3*page.rect.width
                or not a.x0 < b.x0 < a.x1 or not a.y0 < b.y0 < a.y1 < b.y1
                or abs(a.x1-b.x1) > 1):
            continue
        region = pymupdf.Rect(a.x0-.6,b.y0-.6,a.x1+.6,b.y1+.6)
        candidates = [c for c in glyphs if inside(c, region)]
        if not candidates:
            continue
        size = Counter(round(c['size'],1) for c in candidates).most_common(1)[0][0]
        lines = []
        for c in sorted((c for c in candidates if c['size'] >= .85*size),
                        key=lambda c:(c['origin'][1],c['bbox'][0])):
            if not lines or abs(median(x['origin'][1] for x in lines[-1])-c['origin'][1]) > .3*size:
                lines.append([])
            lines[-1].append(c)
        if len(lines) < 2:
            continue
        y = median(c['origin'][1] for c in lines[0])
        tail = [c for c in lines[0] if inside(c,b+(-.6,-.6,.6,.6))]
        prefix = [c for c in lines[0] if c['bbox'][2] <= b.x0+.6]
        if (not tail or not prefix or abs(max(c['bbox'][2] for c in prefix)-b.x0) > 1.8*size
                or abs(min(c['bbox'][0] for c in tail)-b.x0) > .6*size
                or any(abs(min(c['bbox'][0] for c in line)-a.x0) > .25*size for line in lines[1:])
                or any(not .95*size <= median(c['origin'][1] for c in q)-median(c['origin'][1] for c in p) <= 1.5*size
                       for p,q in zip(lines,lines[1:]))):
            continue
        result[left['group']] = [c for c in glyphs if inside(c,a+(-.6,-.6,.6,.6))
                                and not (abs(c['origin'][1]-y) <= .3*size
                                         and c['bbox'][0] >= b.x0-.6)]
        result[right['group']] = [c for c in candidates if c['origin'][1] > y+.3*size
                                 or c['bbox'][0] >= b.x0-.6]
    return result


def fragmented_native_prose(index, registry=(), exclusions=(), changed=(), *, margin_notes=None, reviewed_pages=()):
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    groups = native_groups(index)
    if margin_notes is None:
        from book_pipeline.publishing.native_margin_notes import native_margin_evidence
        margin_notes = native_margin_evidence(index, allow_fragmented_owners=True)
    # Only live small-font margin glyphs may be bypassed in source order.
    # A note with several fragmented owners is not attached until those
    # owners have independently proved their paragraph continuity below.
    notes = [g for g in groups if g['group'] in margin_notes
             and not any(a['id'] in changed for a in g['atoms'])
             and not any(r['lo'] < g['hi'] and g['lo'] < r['hi']
                         for r in [*registry, *exclusions])]
    note_groups = {g['group'] for g in notes}
    def adjacent(left, right):
        cursor = left['hi']
        for note in notes:
            if note['lo'] == cursor and note['hi'] <= right['lo']:
                cursor = note['hi']
        return cursor == right['lo']
    eligible = []
    for group in groups:
        if (group['group'] in note_groups or any(a['kind'] not in {'text', 'math'} or a['role'] not in {'text', 'paragraph'}
                or a['block_type'] not in {'text', 'paragraph'} or a['id'] in changed
                or a.get('recovery_issue') for a in group['atoms'])
                or any(r['lo'] < group['hi'] and group['lo'] < r['hi']
                       for r in [*registry, *exclusions])):
            continue
        eligible.append(group)
    if not eligible:
        return []
    # A serialized run-in body can retain the first line's inset left edge
    # even though its later lines extend to the label's column edge. On a
    # reviewed page, the independently verified bold label supplies that edge;
    # the normal fill, leading, font and continuation checks still apply.
    from book_pipeline.structure.run_in_titles import run_in_title_rows
    run_in_boxes = {r['right']: r['source_boxes'][0]
                    for r in run_in_title_rows(index, [*registry, *exclusions], changed)
                    if r['page'] in reviewed_pages} if reviewed_pages else {}
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number in sorted({g['page'] for g in eligible}):
            if not 0 <= number < len(pdf):
                continue
            page = pdf[number]
            glyphs = [dict(c, size=s['size'], bold=bool(s['flags'] & 16))
                      for b in page.get_text('rawdict')['blocks'] for line in b.get('lines', [])
                      if line.get('dir') == (1., 0.)
                      for s in line['spans'] for c in s['chars'] if c['c'].strip()]
            units = []
            page_groups = [g for g in eligible if g['page'] == number]
            overlap_glyphs = (_overlapping_wrap_glyphs(page_groups, glyphs, adjacent, page)
                              if number+1 in reviewed_pages else {})
            for group in page_groups:
                b = group['bbox']
                box = pymupdf.Rect(b[0]*page.rect.width, b[1]*page.rect.height,
                                   b[2]*page.rect.width, b[3]*page.rect.height)
                expanded = box + (-.6, -.6, .6, .6)
                label = run_in_boxes.get(group['atoms'][0]['id'])
                label_box = None
                if label:
                    label_box = pymupdf.Rect(label[0]*page.rect.width, label[1]*page.rect.height,
                                            label[2]*page.rect.width, label[3]*page.rect.height)
                    expanded.x0 = min(expanded.x0, label_box.x0-.6)
                # A multiline union may enclose the separately serialized tail
                # of its final line. The smaller adjacent box owns that tail.
                tails = []
                for other in page_groups:
                    # A reviewed multiline box can also enclose an earlier
                    # first-line prefix. That smaller preceding block owns
                    # its ink; otherwise this body appears to start before
                    # the prefix ends and the same-baseline join is lost.
                    prefix = (number+1 in reviewed_pages and adjacent(other, group))
                    if prefix:
                        c = other['bbox']
                        head = pymupdf.Rect(c[0]*page.rect.width, c[1]*page.rect.height,
                                           c[2]*page.rect.width, c[3]*page.rect.height)
                        if (expanded.contains(head) and head.height < .75*box.height
                                and head.width < .8*box.width
                                and abs(head.x0-box.x0) <= .6
                                and abs(head.y0-box.y0) <= .6):
                            tails.append(head + (-.1, -.1, .1, .1))
                    if not adjacent(group, other):
                        continue
                    c = other['bbox']
                    tail = pymupdf.Rect(c[0]*page.rect.width, c[1]*page.rect.height,
                                        c[2]*page.rect.width, c[3]*page.rect.height)
                    if (expanded.contains(tail) and tail.height < .75*box.height
                            and tail.width < .8*box.width):
                        tails.append(tail + (-.1, -.1, .1, .1))
                owned = [c for c in glyphs if expanded.contains(pymupdf.Point(
                    (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2))
                    and not (label_box and (label_box+(-.6,-.6,.6,.6)).contains(pymupdf.Point(
                        (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2)))
                    and not any(t.contains(pymupdf.Point(
                        (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2)) for t in tails)]
                if group['group'] in overlap_glyphs:
                    owned = overlap_glyphs[group['group']]
                if not owned:
                    continue
                # The dominant body size excludes sub/superscript baselines.
                size = Counter(round(c['size'], 1) for c in owned).most_common(1)[0][0]
                lines = []
                for c in sorted((c for c in owned if c['size'] >= .85*size),
                                key=lambda c: (c['origin'][1], c['bbox'][0])):
                    if not lines or abs(median(x['origin'][1] for x in lines[-1])-c['origin'][1]) > .3*size:
                        lines.append([])
                    lines[-1].append(c)
                if not lines:
                    continue
                def line_info(chars):
                    chars = sorted(chars, key=lambda c: c['bbox'][0])
                    return dict(x0=min(c['bbox'][0] for c in chars),
                                x1=max(c['bbox'][2] for c in chars),
                                y=median(c['origin'][1] for c in chars),
                                text=''.join(c['c'] for c in chars))
                column_x0 = b[0]*page.rect.width
                if (number+1 in reviewed_pages and len(lines) > 1
                        and box.width >= .3*page.rect.width):
                    # Slightly padded extraction boxes can miss a column's
                    # live left edge. Only several unindented native lines
                    # may establish it; a first-line indent remains evidence
                    # of a real paragraph boundary.
                    live_x0 = line_info(lines[0])['x0']
                    if (abs(live_x0-column_x0) <= .8*size
                            and all(abs(line_info(cs)['x0']-live_x0) <= .25*size
                                    for cs in lines[1:])):
                        column_x0 = live_x0
                if number+1 in reviewed_pages and len(lines) > 1:
                    # A hanging bullet owns a narrower text column than its
                    # first-line box. Require its live marker and every later
                    # baseline to agree before joining a serialized suffix.
                    first = sorted(lines[0],key=lambda c:c['bbox'][0])
                    if len(first) > 1 and first[0]['c'] in {'•','▪','·'}:
                        inset = first[1]['bbox'][0]
                        if (.7*size <= inset-first[0]['bbox'][2] <= 2.5*size
                                and all(abs(line_info(cs)['x0']-inset) <= .25*size for cs in lines[1:])):
                            column_x0 = inset
                # For a one-line body the next group's live first line must
                # prove the wrap below. The label alone cannot create a join.
                if (label_box
                        and all(abs(line_info(cs)['x0']-label_box.x0) <= .25*size for cs in lines[1:])):
                    column_x0 = min(column_x0, label_box.x0)
                units.append(dict(group, size=size, first=line_info(lines[0]), last=line_info(lines[-1]),
                                  column_x0=column_x0,
                                  bold_label=len(lines)==1 and all(c['bold'] for c in owned)))
            chain = None
            for left, right in zip(units, units[1:]):
                a, b = left['last'], right['first']
                size = left['size']
                is_adjacent = (adjacent(left, right) and .9 <= right['size']/size <= 1.1
                            and not left['bold_label'])
                same_line = (is_adjacent and abs(a['y']-b['y']) <= .3*size
                             and -.3 <= b['x0']-a['x1'] <= 1.8*size)
                if not chain or chain['end'] != left['lo']:
                    chain = dict(x0=left['column_x0'],
                                 x1=left['bbox'][2]*page.rect.width, seeded=False, end=left['lo'])
                list_marker = re.match(r'^\s*(?:[\(（]?(?:[A-Za-z]|\d{1,3}|[一二三四五六七八九十]{1,3})[.)）、]|[•·])',b['text'])
                # A source line can break just before a parenthesized citation
                # year. The live unmatched opening parenthesis distinguishes
                # this continuation from a numbered list or ordinary number.
                citation_year = (number+1 in reviewed_pages
                    and re.search(r'\([^()]*$', a['text'])
                    and re.match(r'^\d{4}[a-z]?\)', b['text']))
                continuation = (is_adjacent and chain['seeded']
                    and .95*size <= b['y']-a['y'] <= 1.5*size
                    and abs(b['x0']-chain['x0']) <= .25*size
                    and abs(a['x1']-chain['x1']) <= .6*size
                    and not re.search(r'[.!?。！？:：;；][\"\'”’）)]*$', a['text'])
                    and bool(citation_year or re.match(r'[\(（\"\'“‘]*[a-z\u3400-\u9fff]', b['text']))
                    and not list_marker)
                # Some extractors serialize every physical line as a block.
                # A prior same-baseline split then never exists. Require live
                # right-edge fill, the same column and ordinary leading, and
                # a lower-case/parenthetical continuation before joining it.
                full_column_wrap = (is_adjacent and not chain['seeded']
                    and .3*page.rect.width <= (chain['x1']-chain['x0'])
                    and .95*size <= b['y']-a['y'] <= 1.5*size
                    and abs(b['x0']-chain['x0']) <= .25*size
                    and abs(a['x1']-chain['x1']) <= .6*size
                    and abs(right['bbox'][0]*page.rect.width-chain['x0']) <= (
                        .8*size if number+1 in reviewed_pages else .5*size)
                    # A paragraph's last line can stop before the column edge.
                    # The preceding filled line proves the wrap; the new line
                    # must stay within that column, not fill it again.
                    and right['bbox'][2]*page.rect.width <= chain['x1']+size
                    and (number+1 in reviewed_pages or
                         not re.search(r'[.!?。！？:：;；][\"\'”’）)]*$',a['text']))
                    and bool(citation_year or re.match(r'[\(（\"\'“‘]*['+
                        ('A-Z' if number+1 in reviewed_pages else '')+r'a-z\u3400-\u9fff]',b['text']))
                    and not list_marker)
                if not (same_line or continuation or full_column_wrap):
                    chain = None
                    continue
                rows.append(dict(method='native_fragmented_prose_continuation',
                    left=left['atoms'][-1]['id'], right=right['atoms'][0]['id'],
                    page=number+1, boundary=('same_source_baseline' if same_line else
                        'native_full_column_wrap' if full_column_wrap else 'source_column_wrap'),
                    source_boxes=[left['bbox'], right['bbox']]))
                chain.update(seeded=True, end=right['lo'],
                             x0=min(chain['x0'], right['bbox'][0]*page.rect.width),
                             x1=max(chain['x1'], right['bbox'][2]*page.rect.width))
    return rows
