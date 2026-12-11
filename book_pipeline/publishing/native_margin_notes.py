"""Native small-font margin geometry remains evidence after translation."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

from book_pipeline.publishing.native_lateral import native_groups


def native_formula_gap_evidence(index, groups, reviewed_pages, barriers=(), changed=()):
    """Recognize small colored ink between a colon paragraph and its display.

    The note must be serialized between the two, in the outer column. The
    bounded-display proof, live colon and uniform small native ink are all
    required; proximity alone cannot attach a note to an equation.
    """
    source = index.source.get('source_pdf')
    if not reviewed_pages or not source or not Path(source).is_file():
        return {}
    from book_pipeline.publishing.side_notes import include_following_display
    import pymupdf
    result = {}
    with pymupdf.open(source) as pdf:
        for main, note in zip(groups, groups[1:]):
            b,c = main['bbox'],note['bbox']
            if (main['page']+1 not in reviewed_pages or main['page'] != note['page']
                    or main['hi'] != note['lo'] or not .3 <= b[2]-b[0] <= .8
                    or not .035 <= c[2]-c[0] <= .22 or not 0 < c[3]-c[1] <= .05
                    or not 0 <= c[1]-b[3] <= .03
                    or not (.008 <= c[0]-b[2] <= .12 or .008 <= b[0]-c[2] <= .12)
                    or not 3 <= note['hi']-note['lo'] <= 240
                    or any(a['kind'] not in {'text','math'} or a['role'] not in {'text','paragraph','aside_text'}
                           or a['id'] in changed or a.get('recovery_issue') or a.get('source_panel')
                           for g in (main,note) for a in g['atoms'])
                    or any(r['lo'] < note['hi'] and main['lo'] < r['hi'] for r in barriers)):
                continue
            probe = dict(method='explicit_geometric_side_note',lo=main['lo'],hi=main['hi'],
                         main_range=[main['lo'],main['hi']],note_ranges=[[note['lo'],note['hi']]])
            extended = include_following_display(index,[probe],barriers,changed)[0]
            if not extended.get('following_range'):
                continue
            display = [a for a,_,_ in index.fragments(*extended['following_range'])]
            if c[3] > min(a['bbox'][1] for a in display)+.003:
                continue
            page=pdf[main['page']]
            glyphs=[dict(g,size=s['size'],color=s['color'])
                for block in page.get_text('rawdict')['blocks'] for line in block.get('lines',[])
                if line.get('dir')==(1.,0.) for s in line['spans'] for g in s['chars'] if g['c'].strip()]
            def observed(box):
                r=pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                 for n,v in enumerate(box)))+(-.6,-.6,.6,.6)
                return [g for g in glyphs if r.contains(pymupdf.Point(
                    (g['bbox'][0]+g['bbox'][2])/2,(g['bbox'][1]+g['bbox'][3])/2))]
            # A rounded or truncated paragraph box may omit its final source
            # line. The bounded next display supplies a strict upper limit;
            # live leading and column alignment must prove any extra line.
            display_top=min(a['bbox'][1] for a in display)
            body,small=observed([b[0],b[1],b[2],display_top]),observed(c)
            if not body or not small or len({g['color'] for g in small}) != 1:
                continue
            # Read the final baseline, rather than the PDF's serialization order.
            size=median(g['size'] for g in body)
            normal=[g for g in body if g['size']>=.85*size]
            if not normal:
                continue
            lines=[]
            for g in sorted(normal,key=lambda g:(g['origin'][1],g['bbox'][0])):
                if not lines or abs(median(t['origin'][1] for t in lines[-1])-g['origin'][1])>.3*size:
                    lines.append([])
                lines[-1].append(g)
            if (any(not .95*size <= median(g['origin'][1] for g in q)-median(g['origin'][1] for g in p) <= 1.5*size
                    for p,q in zip(lines,lines[1:]))
                    or any(abs(min(g['bbox'][0] for g in line)-b[0]*page.rect.width)>.25*size
                           for line in lines if median(g['origin'][1] for g in line)>b[3]*page.rect.height)):
                continue
            last=max(g['origin'][1] for g in normal)
            tail=sorted((g for g in normal if abs(g['origin'][1]-last)<=.3*size),key=lambda g:g['bbox'][0])
            color=small[0]['color'];rgb=[(color>>k & 255)/255 for k in (16,8,0)]
            if tail[-1]['c'] != ':' or max(rgb)-min(rgb)<=.08 or any(g['size']>.93*size for g in small):
                continue
            result[note['group']]=dict(method='native_small_margin_formula_gap',owner=main['group'],
                owners=[main['group']],page=main['page']+1,bbox=c,color=rgb,
                source_text=''.join(g['c'] for g in small),max_font_size=max(g['size'] for g in small),
                body_font_size=size,following_range=extended['following_range'],
                baseline_band=[min(g['origin'][1] for g in small)/page.rect.height,
                               max(g['origin'][1] for g in small)/page.rect.height],
                normalized_font_size=max(g['size'] for g in small)/page.rect.height)
    return result


def numbered_margin_parts(index, note, evidence):
    """Partition consolidated exercise references using separate live baselines.

    Translation can remove source newlines. Require the same ordered numeric
    references in both languages, uniform small colored ink and a source gap
    larger than ordinary line leading. Ordinary multiline notes stay intact.
    Ranges still address the original atoms; no text is rewritten.
    """
    pattern = re.compile(r'(?:Problems?|Exercises?|习题|练习)\s*'
                         r'(\d+(?:\.\d+)+(?:\s*[–−-]\s*\d+(?:\.\d+)*)?)')
    text = index.text(note['lo'], note['hi'])
    matches = list(pattern.finditer(text))
    if (not 2 <= len(matches) <= 8 or pattern.sub('', text).strip()
            or any(a['kind'] != 'text' for a in note['atoms'])
            or not evidence.get('color')
            or max(evidence['color'])-min(evidence['color']) <= .08):
        return []
    import pymupdf
    with pymupdf.open(index.source['source_pdf']) as pdf:
        page = pdf[note['page']]
        box = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                            for n,v in enumerate(note['bbox'])))+(-.6,-.6,.6,.6)
        glyphs = [dict(c, size=s['size'], color=s['color'])
            for b in page.get_text('rawdict')['blocks'] for line in b.get('lines', [])
            if line.get('dir') == (1.,0.) for s in line['spans'] for c in s['chars']
            if box.contains(pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                         (c['bbox'][1]+c['bbox'][3])/2))]
        if not glyphs or len({g['color'] for g in glyphs if g['c'].strip()}) != 1:
            return []
        size = evidence['max_font_size']
        lines = []
        for g in sorted(glyphs, key=lambda g:(g['origin'][1],g['bbox'][0])):
            if not lines or abs(median(c['origin'][1] for c in lines[-1])-g['origin'][1]) > .3*size:
                lines.append([])
            lines[-1].append(g)
        if len(lines) != len(matches) or any(
                not 1.6*size < median(c['origin'][1] for c in b)-median(c['origin'][1] for c in a) < 5*size
                for a,b in zip(lines,lines[1:])):
            return []
        result = []
        for n,(match,line) in enumerate(zip(matches,lines)):
            live = pattern.fullmatch(''.join(c['c'] for c in sorted(line,key=lambda c:c['bbox'][0])).strip())
            if not live or re.sub(r'\s','',live[1]) != re.sub(r'\s','',match[1]):
                return []
            ink = [c for c in line if c['c'].strip()]
            b = [min(c['bbox'][0] for c in ink)/page.rect.width,
                 min(c['bbox'][1] for c in ink)/page.rect.height,
                 max(c['bbox'][2] for c in ink)/page.rect.width,
                 max(c['bbox'][3] for c in ink)/page.rect.height]
            lo = note['lo']+(matches[n-1].end() if n else 0)
            hi = note['lo']+(match.end() if n+1 < len(matches) else len(text))
            result.append(dict(note, group=f"{note['group']}:reference:{n}", lo=lo, hi=hi,
                               bbox=b, reference_partition=dict(method='native_separate_reference_baselines',
                               source_group=note['group'], source_text=live[0], reference=match[1])))
        return result


def referenced_display_notes(index, rows, groups, reviewed_pages, barriers=(), changed=()):
    """Keep a separately printed exercise reference beside its owner's display.

    A previously owned note and a bounded colon-led display establish the
    column. Require the orphan reference in the complete introduction, live
    small colored ink, and a unique owner on an explicitly reviewed page.
    """
    from book_pipeline.publishing.side_notes import include_following_display
    from book_pipeline.publishing.reviewed_margin_groups import _REFERENCE, _identity
    if not reviewed_pages:
        return rows
    occupied = [span for row in rows for span in [row['main_range'], *row['note_ranges']]]
    candidates = defaultdict(list)
    for n, row in enumerate(rows):
        if (row['page'] not in reviewed_pages or len(row.get('main_ranges', [])) != 1
                or not row.get('note_ranges') or row.get('prose_joins')):
            continue
        proof = include_following_display(index, [row], barriers, changed)[0]
        if not proof.get('following_range'):
            continue
        display = [a for a, _, _ in index.fragments(*proof['following_range'])]
        if len(display) != 1:
            continue
        main = next((g for g in groups if [g['lo'], g['hi']] == row['main_range']), None)
        if not main:
            continue
        b, d, c = row['main_bbox'], display[0]['bbox'], row['note_bbox']
        if d[3] <= b[3] or d[3]-b[1] > .24:
            continue
        references = {_identity(m) for m in _REFERENCE.finditer(index.text(*row['main_range']))}
        virtual = dict(main, bbox=[b[0], b[1], b[2], d[3]])
        for note in groups:
            z = note['bbox'];span = [note['lo'], note['hi']]
            text = index.text(*span).strip();ref = _REFERENCE.fullmatch(text)
            if (not ref or not ref['problem'] or _identity(ref) not in references
                    or note['page']+1 != row['page'] or z[3]-z[1] > .05
                    or not d[1] <= z[1] < z[3] <= d[3]
                    or abs(z[0]-c[0]) > .02 or abs(z[2]-c[2]) > .02
                    or z[1] < c[3] or z[3] <= z[1]
                    or any(a['kind'] != 'text' or a['role'] != 'aside_text'
                           or a['id'] in changed or a.get('recovery_issue') for a in note['atoms'])
                    or any(lo < span[1] and span[0] < hi for lo, hi in occupied)
                    or any(r['lo'] < span[1] and span[0] < r['hi'] for r in barriers)):
                continue
            live = native_margin_evidence(index, groups=[virtual, note]).get(note['group'])
            if (not live or not live['color'] or max(live['color'])-min(live['color']) <= .08
                    or (source_ref := _REFERENCE.fullmatch(live['source_text'].strip())) is None
                    or _identity(source_ref) != _identity(ref)):
                continue
            candidates[note['group']].append((n, note, live, proof['following_range']))
    result = [dict(row) for row in rows]
    owner_counts = defaultdict(int)
    for choices in candidates.values():
        if len(choices) == 1:
            owner_counts[choices[0][0]] += 1
    for choices in candidates.values():
        if len(choices) != 1:
            continue
        n, note, live, display = choices[0];row = result[n]
        if owner_counts[n] != 1:
            continue
        row['note_ranges'] = [*row['note_ranges'], [note['lo'], note['hi']]]
        row['note_colors'] = [*row['note_colors'], live['color']]
        row['note_fragment_groups'] = [*row['note_fragment_groups'], [note['group']]]
        b = row['main_bbox'];d = index.atoms[index.ids[index.address(display[0])['atom']]]['bbox']
        height = d[3]-b[1]
        row['note_top_fractions'] = [f*(b[3]-b[1])/height for f in row['note_top_fractions']]
        row['note_top_fractions'].append(max(0,min(.8,(note['bbox'][1]-b[1])/height)))
        if 'note_partitions' in row:
            row['note_partitions'] = [*row['note_partitions'], None]
        row['note_bbox'] = [min(row['note_bbox'][0],note['bbox'][0]),row['note_bbox'][1],
                            max(row['note_bbox'][2],note['bbox'][2]),note['bbox'][3]]
        row['display_reference_evidence'] = [*row.get('display_reference_evidence', []),
            dict(live, method='native_referenced_display_margin', group=note['group'],
                 following_range=display)]
    return result


def observed_note_colors(index, rows):
    """Read ink for already-owned notes, including OCR on native-text pages.

    This supplies palette evidence only; it never infers or moves a note.
    Mixed ink, missing glyphs and body-size text retain the existing palette.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return rows
    from book_pipeline.structure.headings import valid_box
    import pymupdf
    result = []
    pages = {}
    with pymupdf.open(source) as pdf:
        for row in rows:
            if not row.get('note_ranges') or not 0 <= row.get('page', 0)-1 < len(pdf):
                result.append(row); continue
            number = row['page']-1
            page = pdf[number]
            if number not in pages:
                pages[number] = [dict(c, size=s['size'], color=s['color'])
                    for b in page.get_text('rawdict')['blocks'] for line in b.get('lines', [])
                    if line.get('dir') == (1., 0.) for s in line['spans']
                    for c in s['chars'] if c['c'].strip()]
            def observed(box):
                if not valid_box(box):
                    return []
                clip = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                     for n,v in enumerate(box)))+(-.6,-.6,.6,.6)
                return [g for g in pages[number] if clip.contains(pymupdf.Point(
                    (g['bbox'][0]+g['bbox'][2])/2, (g['bbox'][1]+g['bbox'][3])/2))]
            body = observed(row.get('main_bbox'))
            size = median(g['size'] for g in body) if body else 0
            colors = list(row['note_colors'])
            evidence = []
            for n, span in enumerate(row['note_ranges']):
                atoms = [a for a,_,_ in index.fragments(*span)]
                if any(a['page'] != number or not valid_box(a.get('bbox')) for a in atoms):
                    continue
                boxes = [a['bbox'] for a in atoms]
                box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
                glyphs = observed(box)
                inks = {g['color'] for g in glyphs}
                if not glyphs or len(inks) != 1 or any(g['size'] > .93*size for g in glyphs):
                    continue
                ink = inks.pop()
                observed_color = [(ink>>k & 255)/255 for k in (16,8,0)]
                # Earlier native ownership can already supply the palette.
                # It still needs live font/ink evidence for a carried note;
                # preserve that palette and reject a conflicting color.
                if colors[n] is not None and (len(colors[n]) != 3 or any(
                        abs(x-y) > 1/255 for x,y in zip(colors[n],observed_color))):
                    continue
                if colors[n] is None:
                    colors[n] = observed_color
                evidence.append(dict(method='native_owned_note_ink', range=span, bbox=box,
                    source_text=''.join(g['c'] for g in glyphs), color=observed_color,
                    max_font_size=max(g['size'] for g in glyphs), body_font_size=size))
            result.append(dict(row, note_colors=colors, note_ink_evidence=evidence) if evidence else row)
    return result


def native_margin_evidence(index, *, allow_fragmented_owners=False, groups=None):
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return {}
    groups = native_groups(index) if groups is None else groups
    allowed = {'text','paragraph','paragraph_title','index','aside_text','page_footnote'}
    body = [g for g in groups if .3 <= g['bbox'][2]-g['bbox'][0] <= .8
            and .009 <= g['bbox'][3]-g['bbox'][1] <= .28
            and all(a['kind'] in {'text','math'} and a['role'] in {'text','paragraph','paragraph_title'}
                    for a in g['atoms'])]
    candidates = defaultdict(list)
    for note in groups:
        c = note['bbox']
        if (not .035 <= c[2]-c[0] <= .22 or not 0 < c[3]-c[1] <= .12
                or not 1 <= note['hi']-note['lo'] <= 240
                or not all(a['kind'] in {'text','math'} and a['role'] in allowed
                           and not a.get('recovery_issue') for a in note['atoms'])):
            continue
        neighbors = [g for g in body if g['page']==note['page']
            and (.008 <= c[0]-g['bbox'][2] <= .12 or .008 <= g['bbox'][0]-c[2] <= .12)]
        owners = [g for g in neighbors if min(c[3],g['bbox'][3])-max(c[1],g['bbox'][1]) >=
                  .35*min(c[3]-c[1],g['bbox'][3]-g['bbox'][1])]
        # A bounded tail is fallback evidence. Adding it beside a fully
        # overlapping owner would make an already unambiguous note disappear.
        if not owners:
            owners = [g for g in neighbors
                if min(c[3],g['bbox'][3])-max(c[1],g['bbox'][1]) >= .003
                and g['bbox'][3]-.012 <= c[1] < g['bbox'][3]
                and c[3]-g['bbox'][3] <= .04 and c[3]-c[1] <= .05]
        if len(owners)==1 or allow_fragmented_owners and owners:
            candidates[note['page']].append((note,owners))
    if not candidates:
        return {}
    import pymupdf
    result = {}
    with pymupdf.open(source) as pdf:
        for number, pairs in candidates.items():
            if not 0 <= number < len(pdf):
                continue
            page = pdf[number]
            glyphs = [dict(c,size=s['size'],color=s['color'])
                for b in page.get_text('rawdict')['blocks'] for line in b.get('lines',[])
                if line.get('dir') == (1.,0.) for s in line['spans']
                for c in s['chars'] if c['c'].strip()]
            def observed(box):
                clip = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                     for n,v in enumerate(box)))+(-.6,-.6,.6,.6)
                return [g for g in glyphs if clip.contains(pymupdf.Point(
                    (g['bbox'][0]+g['bbox'][2])/2,(g['bbox'][1]+g['bbox'][3])/2))]
            for note, owners in pairs:
                small = observed(note['bbox'])
                main = [g for owner in owners for g in observed(owner['bbox'])]
                if (not small or not main
                        or note['hi']-note['lo'] < 3 and len(small) < 4):
                    continue
                size = median(g['size'] for g in main)
                colors = {g['color'] for g in small}
                color = next(iter(colors)) if len(colors)==1 else None
                rgb = [(color>>k & 255)/255 for k in (16,8,0)] if color is not None else None
                # Some sources use 8pt colored references with 9pt prose.
                # Independent uniform chromatic ink supports this smaller
                # size difference; monochrome or mixed ink keeps the stricter
                # threshold. Disjoint columns and owner geometry still apply.
                limit = .93 if rgb and max(rgb)-min(rgb) > .08 else .85
                if any(g['size'] > limit*size for g in small):
                    continue
                result[note['group']] = dict(method='native_small_margin_glyphs',
                    owner=owners[0]['group'] if len(owners)==1 else None,
                    owners=[o['group'] for o in owners], page=number+1, bbox=note['bbox'],
                    color=rgb,
                    source_text=''.join(g['c'] for g in small),
                    baseline_band=[min(g['origin'][1] for g in small)/page.rect.height,
                                   max(g['origin'][1] for g in small)/page.rect.height],
                    normalized_font_size=max(g['size'] for g in small)/page.rect.height,
                    max_font_size=max(g['size'] for g in small), body_font_size=size)
    return result
