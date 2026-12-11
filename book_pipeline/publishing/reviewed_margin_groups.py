"""Recover reviewed marginal ranges without editing source atoms or text."""
from pathlib import Path
import re
from statistics import median


_REFERENCE = re.compile(r'(?P<appendix>Appendix|附录)\s*(?P<letter>[A-Z](?:\.\d+)*)'
    r'|(?P<problem>Problems?|Exercises?|习题|练习)\s*'
    r'(?P<number>\d+(?:\.\d+)+(?:\s*[–−-]\s*\d+(?:\.\d+)*)?)')


def _identity(match):
    value = match['letter'] if match['appendix'] else match['number']
    return ('appendix' if match['appendix'] else 'problem',
            re.sub(r'\s', '', value).replace('–', '-').replace('−', '-'))


def _multiline_column(index, group, page, groups, barriers, changed):
    """Recover a paragraph whose saved right edge follows its last short line.

    A full-width neighboring paragraph witnesses the column. Multiple live
    lines must share that left edge and size, use normal leading, and end at
    the saved short right edge. This changes only the rendering geometry.
    """
    box = group['bbox']
    def available(g):
        return (all(a['kind'] in {'text', 'math'} and a['role'] in {'text', 'paragraph'}
                    and a.get('extraction_method') == 'native' and a['id'] not in changed
                    and not a.get('recovery_issue') and not a.get('source_panel')
                    for a in g['atoms'])
                and not any(r['lo'] < g['hi'] and g['lo'] < r['hi'] for r in barriers))
    if (not .15 <= box[2]-box[0] <= .7 or not .025 <= box[3]-box[1] <= .18
            or not available(group)):
        return group
    lines = [line for b in page.get_text('dict')['blocks'] for line in b.get('lines', [])
             if line.get('dir') == (1., 0.) and line['spans']]
    def observed(b):
        return [l for l in lines
                if abs(l['bbox'][0]/page.rect.width-b[0]) <= .003
                and b[1]-.003 <= (l['bbox'][1]+l['bbox'][3])/2/page.rect.height <= b[3]+.003]
    live = sorted(observed(box), key=lambda l:l['bbox'][1])
    if len(live) < 2:
        return group
    size = median(s['size'] for l in live for s in l['spans'])
    def same_size(line):
        spans = [s for s in line['spans'] if s['text'].strip()]
        normal = [s for s in spans if .85*size <= s['size'] <= 1.15*size]
        if not normal:
            return False
        baseline = median(s['origin'][1] for s in normal)
        return all(s in normal or (.45*size <= s['size'] < .85*size
                   and re.fullmatch(r'CM(?:MI|R|SY|B|TI)\d+',s['font'])
                   and .08*size <= abs(s['origin'][1]-baseline) <= .75*size)
                   for s in spans)
    right = max(l['bbox'][2] for l in live)/page.rect.width
    if (right <= box[2]+.03 or right-box[0] > .8
            or abs(live[-1]['bbox'][2]/page.rect.width-box[2]) > .005
            or not all(same_size(l) for l in live)
            or any(not .95*size <= b['spans'][0]['origin'][1]-a['spans'][0]['origin'][1] <= 1.5*size
                   for a,b in zip(live,live[1:]))):
        return group
    witnesses = []
    for other in groups:
        b = other['bbox']
        if (other is group or other['page'] != group['page'] or not available(other)
                or not .025 <= b[3]-b[1] <= .28 or abs(b[0]-box[0]) > .003
                or abs(b[2]-right) > .005):
            continue
        ink = observed(b)
        if (len(ink) >= 2 and abs(max(l['bbox'][2] for l in ink)/page.rect.width-right) <= .005
                and all(same_size(l) for l in ink)):
            witnesses.append(other['group'])
    if not witnesses:
        return group
    # The newly recovered strip must not contain another source group.
    if any(g is not group and g['page'] == group['page']
           and min(g['bbox'][3],box[3])-max(g['bbox'][1],box[1]) > .003
           and min(g['bbox'][2],right)-max(g['bbox'][0],box[2]) > .003 for g in groups):
        return group
    column = [box[0],box[1],right,box[3]]
    return dict(group, bbox=column, main_column_evidence=dict(
        method='native_multiline_short_last_line_column', original_bbox=box,
        bbox=column, witnesses=witnesses, source_lines=[
            ''.join(s['text'] for s in line['spans']) for line in live]))


def _physical_body_lines(selected, size):
    # PDF line objects can end at an inline subscript and resume on the
    # same physical baseline. Require normal-size ink on that baseline;
    # allow only bounded, recognized TeX scripts beside it.
    spans = [s for line in selected for s in line['spans'] if s['text'].strip()]
    normal = [s for s in spans if .85*size <= s['size'] <= 1.15*size]
    rows = []
    for span in sorted(normal,key=lambda s:(s['origin'][1],s['bbox'][0])):
        if not rows or abs(median(s['origin'][1] for s in rows[-1])-span['origin'][1]) > .3*size:
            rows.append([])
        rows[-1].append(span)
    for span in spans:
        if span in normal:
            continue
        if (not rows or not .45*size <= span['size'] < .85*size
                or not re.fullmatch(r'CM(?:MI|R|SY|B|TI)\d+',span['font'])):
            return []
        row = min(rows,key=lambda r:abs(median(s['origin'][1] for s in r)-span['origin'][1]))
        baseline = median(s['origin'][1] for s in row)
        shift = abs(baseline-span['origin'][1])
        # TeX prime glyphs can be raised within the font while retaining the
        # base's PDF origin. Their ink box must independently prove the raise.
        raised_prime = (span['text'].strip() in {'′', '″'}
            and re.fullmatch(r'CMSY\d+',span['font']) and shift <= .08*size
            and span['bbox'][1] < baseline-.6*size
            and span['bbox'][3] <= baseline+.2*size)
        if not (.08*size <= shift <= .75*size or raised_prime):
            return []
        row.append(span)
    return [dict(spans=sorted(row,key=lambda s:s['bbox'][0]),
                 bbox=[min(s['bbox'][0] for s in row),min(s['bbox'][1] for s in row),
                       max(s['bbox'][2] for s in row),max(s['bbox'][3] for s in row)])
            for row in rows]


def _introduction_column(index, group, page, groups, barriers, changed):
    """Witness an indented single-line formula introduction's column in ink.

    A short line's ink width is not its paragraph column width. Require a
    live colon, a full-width multiline neighbor and the bounded next display;
    keep the source atoms and all their coordinates unchanged.
    """
    box = group['bbox']
    if (not 0 < box[3]-box[1] < .025
            or not .3 <= box[2]-box[0] <= .8
            or not index.text(group['lo'], group['hi']).rstrip().endswith((':', '：'))
            or any(a['kind'] not in {'text', 'math'} or a['role'] not in {'text', 'paragraph'}
                   or a.get('extraction_method') != 'native' or a['id'] in changed
                   or a.get('recovery_issue') or a.get('source_panel') for a in group['atoms'])
            or any(r['lo'] < group['hi'] and group['lo'] < r['hi'] for r in barriers)):
        return group
    lines = [line for block in page.get_text('dict')['blocks'] for line in block.get('lines', [])
             if line.get('dir') == (1., 0.) and line['spans']]
    def within(b, line):
        q = line['bbox']
        return (b[0]-.002 <= q[0]/page.rect.width and q[2]/page.rect.width <= b[2]+.002
                and b[1]-.003 <= (q[1]+q[3])/2/page.rect.height <= b[3]+.003)
    live = [line for line in lines if within(box, line)]
    if not live:
        return group
    size = median(s['size'] for line in live for s in line['spans'])
    live = _physical_body_lines(live,size)
    if len(live) != 1 or not ''.join(s['text'] for s in live[0]['spans']).rstrip().endswith(':'):
        return group
    witnesses = []
    for other in groups:
        b = other['bbox']
        if (other['page'] != group['page'] or other is group
                or not .025 <= b[3]-b[1] <= .28 or not .3 <= b[2]-b[0] <= .8
                or not 0 <= (box[0]-b[0])*page.rect.width <= 3*size
                or b[2] <= box[2]+.03
                or any(a['kind'] not in {'text','math'} or a['role'] not in {'text','paragraph'}
                       or a['id'] in changed or a.get('recovery_issue') or a.get('source_panel')
                       for a in other['atoms'])
                or any(r['lo'] < other['hi'] and other['lo'] < r['hi'] for r in barriers)):
            continue
        ink = _physical_body_lines([line for line in lines if within(b, line)],size)
        if (len(ink) < 2 or any(abs(median(s['size'] for s in line['spans'])-size) > .1*size
                               for line in ink)
                or not any(abs(line['bbox'][0]/page.rect.width-b[0]) <= .005 for line in ink)
                or not any(abs(line['bbox'][2]/page.rect.width-b[2]) <= .005 for line in ink)):
            continue
        witnesses.append(other)
    if not witnesses or max(g['bbox'][2] for g in witnesses)-min(g['bbox'][2] for g in witnesses) > .01:
        return group
    column = [box[0],box[1],max(g['bbox'][2] for g in witnesses),box[3]]
    def colored_note(g):
        spans = [s for line in lines if within(g['bbox'],line)
                 for s in line['spans'] if s['text'].strip()]
        colors = {s['color'] for s in spans}
        if not spans or len(colors) != 1 or any(s['size'] > .93*size for s in spans):
            return False
        color = colors.pop()
        rgb = [(color>>k & 255)/255 for k in (16,8,0)]
        return max(rgb)-min(rgb) > .08
    notes = [g for g in groups if g['page'] == group['page']
               and .035 <= (c := g['bbox'])[2]-c[0] <= .22
               and 0 < c[3]-c[1] <= .12
               and min(c[3],box[3])-max(c[1],box[1]) >= .003
               and (.008 <= c[0]-column[2] <= .12 or .008 <= column[0]-c[2] <= .12)
               and colored_note(g)]
    if not notes:
        return group
    from book_pipeline.publishing.side_notes import include_following_display
    proof = dict(method='native_single_line_introduction_column', original_bbox=box,
                 bbox=column, witnesses=[g['group'] for g in witnesses])
    probe = dict(method='explicit_geometric_side_note', lo=group['lo'], hi=group['hi'],
                 main_range=[group['lo'],group['hi']],
                 note_ranges=[[g['lo'],g['hi']] for g in notes], main_bbox=column,
                 main_column_evidence=proof)
    if not include_following_display(index,[probe],barriers,changed,
                                     for_column_evidence=True)[0].get('following_range'):
        return group
    return dict(group, bbox=column, main_column_evidence=proof)


def _reference_ink_box(group, page, text, bodies):
    """Recover column-crossing padding from matching small colored ink.

    The translated reference identity must match live ink inside the original
    vertical band. Body text, duplicate references and multiline labels abstain;
    the caller still validates disjoint columns and unique paragraph ownership.
    """
    match = _REFERENCE.fullmatch(text.strip())
    box = group['bbox']
    if not match or not .035 <= box[2]-box[0] <= .22 or not 0 < box[3]-box[1] <= .05:
        return group
    candidates = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            spans = line['spans']
            live = ''.join(s['text'] for s in spans).strip()
            observed = _REFERENCE.fullmatch(live)
            b = line['bbox']
            colors = {s['color'] for s in spans if s['text'].strip()}
            if (line.get('dir') != (1., 0.) or not observed
                    or _identity(observed) != _identity(match) or len(colors) != 1
                    or not box[1]-.003 <= (b[1]+b[3])/2/page.rect.height <= box[3]+.003
                    or b[0]/page.rect.width < box[0]-.01
                    or b[2]/page.rect.width > box[2]+.01):
                continue
            color = colors.pop()
            rgb = [(color>>k & 255)/255 for k in (16,8,0)]
            if max(rgb)-min(rgb) <= .08:
                continue
            candidates.append((b, live))
    if len(candidates) != 1:
        return group
    b, live = candidates[0]
    corrected = [v/(page.rect.width if n%2==0 else page.rect.height) for n,v in enumerate(b)]
    if not .035 <= corrected[2]-corrected[0] <= .22:
        return group
    # Only repair padding that crosses the body's column edge. Tightening
    # an already disjoint note can enlarge its gutter beyond the ownership
    # limit and discard a valid run-in paragraph/reference relationship.
    if (max(abs(a-b) for a,b in zip(box,corrected)) <= .01
            or not any(min(box[2],b[2])-max(box[0],b[0]) > .003
                       and min(corrected[3],b[3])-max(corrected[1],b[1]) > .003
                       and (.008 <= corrected[0]-b[2] <= .12
                            or .008 <= b[0]-corrected[2] <= .12) for b in bodies)):
        return group
    return dict(group, bbox=corrected, note_geometry_evidence=dict(
        method='reviewed_native_reference_ink_box', original_bbox=box,
        bbox=corrected, source_text=live, reference=match['letter'] or match['number']))


def reviewed_margin_groups(index, groups, reviewed_pages, barriers=(), changed=()):
    """Use live labels and reference identities to recover marginal geometry.

    A split run-in label supplies its body's column edge. A consolidated
    marginal block can be partitioned only when every translated reference
    matches a separate small, uniformly colored source cluster in that column.
    Single references with column-crossing padding use their matching live ink.
    These repairs are restricted to explicitly reviewed native-text pages.
    """
    source = index.source.get('source_pdf')
    if not reviewed_pages or not source or not Path(source).is_file():
        return groups
    from book_pipeline.structure.run_in_titles import run_in_title_rows
    run_ins = {r['left']: r for r in run_in_title_rows(index, barriers, changed)
               if r['page'] in reviewed_pages}
    merged = []
    for group in groups:
        previous = merged[-1] if merged else None
        row = run_ins.get(previous['atoms'][-1]['id']) if previous else None
        if row and row['right'] == group['atoms'][0]['id'] and previous['hi'] == group['lo']:
            a, b = previous['bbox'], group['bbox']
            merged[-1] = dict(previous, hi=group['hi'], atoms=previous['atoms']+group['atoms'],
                bbox=[min(a[0],b[0]), min(a[1],b[1]), max(a[2],b[2]), max(a[3],b[3])],
                members=[previous['group'],group['group']], run_in_label=row)
        else:
            merged.append(group)
    bodies = {}
    for group in merged:
        if (.3 <= group['bbox'][2]-group['bbox'][0] <= .8
                and all(a['kind'] in {'text','math'} and a['role'] in {'text','paragraph','paragraph_title'}
                        for a in group['atoms'])):
            bodies.setdefault(group['page'], []).append(group['bbox'])
    import pymupdf
    result = []
    with pymupdf.open(source) as pdf:
        for group in merged:
            if group['page']+1 in reviewed_pages and 0 <= group['page'] < len(pdf):
                group = _multiline_column(index,group,pdf[group['page']],merged,barriers,changed)
                group = _introduction_column(index,group,pdf[group['page']],merged,barriers,changed)
            text = index.text(group['lo'],group['hi'])
            if (group['page']+1 in reviewed_pages and 0 <= group['page'] < len(pdf)
                    and all(a['kind']=='text' and a.get('extraction_method')=='native'
                            and a['id'] not in changed and not a.get('recovery_issue')
                            and not a.get('source_panel') for a in group['atoms'])
                    and not any(r['lo'] < group['hi'] and group['lo'] < r['hi'] for r in barriers)):
                group = _reference_ink_box(group, pdf[group['page']], text, bodies.get(group['page'], []))
            box = group['bbox']
            matches = list(_REFERENCE.finditer(text))
            if (group['page']+1 not in reviewed_pages or not 0 <= group['page'] < len(pdf)
                    or not .035 <= box[2]-box[0] <= .22
                    or not .12 < box[3]-box[1] <= .8 or not 2 <= len(matches) <= 12
                    or text[:matches[0].start()].strip()
                    or any(a['kind'] != 'text' or a.get('extraction_method') != 'native'
                           or a['id'] in changed or a.get('recovery_issue')
                           or a.get('source_panel') for a in group['atoms'])
                    or any(r['lo'] < group['hi'] and group['lo'] < r['hi'] for r in barriers)):
                result.append(group)
                continue
            page = pdf[group['page']]
            ink = [dict(c, size=s['size'], color=s['color'])
                for b in page.get_text('rawdict')['blocks'] for line in b.get('lines',[])
                if line.get('dir') == (1.,0.) for s in line['spans'] for c in s['chars']
                if (box[0]*page.rect.width-.6 <= (c['bbox'][0]+c['bbox'][2])/2 <= box[2]*page.rect.width+.6)]
            colors = {c['color'] for c in ink if c['c'].strip()
                      and box[1]*page.rect.height-.6 <= (c['bbox'][1]+c['bbox'][3])/2 <= box[3]*page.rect.height+.6}
            if len(colors) != 1:
                result.append(group)
                continue
            color = colors.pop()
            rgb = [(color>>k & 255)/255 for k in (16,8,0)]
            ink = [c for c in ink if c['color'] == color]
            if not ink or max(rgb)-min(rgb) <= .08:
                result.append(group)
                continue
            size = median(c['size'] for c in ink)
            lines = []
            for c in sorted(ink,key=lambda c:(c['origin'][1],c['bbox'][0])):
                if not lines or abs(median(g['origin'][1] for g in lines[-1])-c['origin'][1]) > .3*size:
                    lines.append([])
                lines[-1].append(c)
            clusters = []
            for line in lines:
                if (not clusters or median(c['origin'][1] for c in line)
                        - median(c['origin'][1] for c in clusters[-1][-1]) > 1.6*size):
                    clusters.append([])
                clusters[-1].append(line)
            parts = []
            for n,(match,cluster) in enumerate(zip(matches,clusters)):
                live = ''.join(c['c'] for c in sorted(cluster[0],key=lambda c:c['bbox'][0])).strip()
                observed = _REFERENCE.fullmatch(live)
                end = matches[n+1].start() if n+1 < len(matches) else len(text)
                description = text[match.end():end].strip()
                if (not observed or _identity(observed) != _identity(match)
                        or bool(description) != (len(cluster)>1) or len(cluster)>3
                        or description and not match['appendix']
                        or any(not .8*size <= c['size'] <= 1.05*size for line in cluster for c in line)
                        or any(not .8*size <= median(c['origin'][1] for c in b)
                                   - median(c['origin'][1] for c in a) <= 1.6*size
                               for a,b in zip(cluster,cluster[1:]))):
                    break
                chars = [c for line in cluster for c in line if c['c'].strip()]
                b = [min(c['bbox'][0] for c in chars)/page.rect.width,
                     min(c['bbox'][1] for c in chars)/page.rect.height,
                     max(c['bbox'][2] for c in chars)/page.rect.width,
                     max(c['bbox'][3] for c in chars)/page.rect.height]
                lo = group['lo']+(match.start() if n else 0)
                parts.append(dict(group, group=f"{group['group']}:reference:{n}",lo=lo,
                    hi=group['lo']+end,bbox=b,reference_partition=dict(
                        method='reviewed_native_reference_column',source_group=group['group'],
                        reference=match['letter'] or match['number'],source_text=live,
                        original_bbox=box)))
            if len(parts) == len(matches) == len(clusters):
                result.extend(parts)
            else:
                result.append(group)
    return result
