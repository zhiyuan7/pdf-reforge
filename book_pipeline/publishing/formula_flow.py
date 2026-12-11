"""Keep reviewed formula introductions together across top-of-page figures."""
from pathlib import Path
import re

from .native_lateral import native_groups


def captured_continued_formula_rows(index, continuations, owners, registry=(),
                                    exclusions=(), occupied=(), changed=(), *, pages=()):
    """Keep an owned margin note with a split paragraph and its next display.

    The continuation has independently passed native column/sentence checks.
    Move its existing captured owner behind the figures; never recapture the
    intervening figure, another note owner, or a page-footnote insertion.
    """
    result = []
    for row in continuations:
        bounds = row.get('side_note_owner_range')
        if (not bounds or not row['figures'] or not set(row['source_pages']) <= set(pages)
                or row.get('continuation_note_owner_range') or row.get('moved_footnote_ids')
                or not row.get('continuation_last_line', '').endswith(':')):
            continue
        matches = [o for o in owners if o.get('main_range') == bounds
                   and o.get('method') in {'explicit_geometric_side_note', 'native_small_font_side_note'}]
        if len(matches) != 1:
            continue
        owner = matches[0]
        if (any(owner.get(k) for k in ('following_range', 'following_rows', 'table',
                                       'prose_prefix_range', 'prose_continuation_range'))
                or len(owner.get('main_ranges', [bounds])) != 1 or not owner.get('note_ranges')):
            continue
        lo, hi = bounds;start, end = row['moved_range']
        following = index.ids[index.address(end-1)['atom']]+1
        if following >= len(index.atoms):
            continue
        display = index.atoms[following]
        prefix = list(index.fragments(lo, hi));tail = list(index.fragments(start, end))
        if (hi != row['insert_after'] or hi-lo+end-start > 1200
                or len({a['group'] for a,_,_ in tail}) != 1
                or row['source_boxes'][0][3]-row['source_boxes'][0][1] > .18
                or row['source_boxes'][1][3]-row['source_boxes'][1][1] > .08
                or not index.text(start,end).rstrip().endswith((':', '：'))
                or display['kind'] != 'display_math' or display['role'] != 'equation'
                or display['page'] != tail[-1][0]['page'] or index.prefix[following] != end
                or display['length'] > 2400 or not display.get('bbox')
                or display['bbox'][3]-display['bbox'][1] > .15):
            continue
        pieces = [*prefix, *tail, (display, 0, display['length']),
                  *(part for span in owner['note_ranges'] for part in index.fragments(*span))]
        if (any(a['id'] in changed or a.get('source_panel') or a.get('recovery_issue')
                or a['kind'] not in {'text','math','display_math'} for a,_,_ in pieces)
                or any(key in changed for key in row['figures'])
                or any(r['lo'] < z and x < r['hi'] for x,z in [(lo,hi),(start,index.prefix[following+1])]
                       for r in [*registry,*exclusions,*occupied]
                       if (r['lo'],r['hi']) != (owner['lo'],owner['hi']))):
            continue
        result.append(dict(method='reviewed_captured_continuation_with_display_after_figures',
            owner_range=list(bounds), moved_range=[start,end],
            following_range=index.prefix[following:following+2], render_at=start,
            continuation_join=[row['left'],row['right']], figures=row['figures'],
            source_pages=row['source_pages'], source_boxes=row['source_boxes']))
    return result


def continued_formula_flow_rows(index, continuations, registry=(), exclusions=(),
                                occupied=(), changed=(), *, pages=()):
    """Keep a source-proven split introduction after its intervening figures.

    The continuation detector supplies live column and unfinished-sentence
    evidence. Only its bounded, colon-ended continuation followed immediately
    by a bounded display or independently proven bullet list qualifies.
    Notes, edits and structural owners abstain.
    """
    result = []
    for row in continuations:
        if (not row['figures'] or not set(row['source_pages']) <= set(pages)
                or any(a in changed for a in row['figures'])
                or any(row.get(k) for k in ('side_note_owner_range',
                    'continuation_note_owner_range', 'moved_footnote_ids'))
                # The first native line can end mid-sentence. A short
                # multi-line continuation introduces its display on the last
                # line, independently of translated punctuation.
                or not row.get('continuation_last_line', row['source_boundary'][1]).endswith(':')):
            continue
        left = index.atoms[index.ids[row['left']]]
        members = index.groups[left['group']]
        lo, hi = index.prefix[min(members)], index.prefix[max(members)+1]
        start, end = row['moved_range']
        following = index.ids[index.address(end-1)['atom']]+1
        if following >= len(index.atoms):
            continue
        display = index.atoms[following]
        list_range = row.get('following_list_range')
        if list_range:
            if (list_range[0] != end or not 0 < list_range[1]-end <= 1600
                    or not 2 <= len(row.get('following_list_groups', [])) <= 6):
                continue
            following_parts = list(index.fragments(*list_range))
            if (list(dict.fromkeys(a['group'] for a,_,_ in following_parts)) != row['following_list_groups']
                    or any(a['kind'] not in {'text','math'} or a['role'] not in {'text','paragraph'}
                           or a['page'] != display['page'] for a,_,_ in following_parts)):
                continue
            keep_end = list_range[1]
        else:
            following_parts = [(display, 0, display['length'])]
            keep_end = index.prefix[following+1]
        prefix = list(index.fragments(lo, hi))
        tail = list(index.fragments(start, end))
        tail_groups = list(dict.fromkeys(a['group'] for a,_,_ in tail))
        # A reviewed same-baseline split may form a single longer native
        # paragraph. Require the exact complete group boundary supplied by the
        # native continuation proof, not a translated colon or box union alone.
        joined_tail = (len(tail_groups) == 2
            and row.get('continuation_prose_groups') == tail_groups
            and row.get('continuation_prose_join') == [
                next(a['id'] for a,_,_ in reversed(tail) if a['group'] == tail_groups[0]),
                next(a['id'] for a,_,_ in tail if a['group'] == tail_groups[1])]
            and all(s == 0 and e == a['length'] for a,s,e in tail))
        if (hi != row['insert_after'] or hi-lo > 1200
                or row['source_boxes'][0][3]-row['source_boxes'][0][1] > .18
                or not (len(tail_groups) == 1 or joined_tail)
                # A complete short paragraph can span more than two source
                # lines. Its native continuation proof must count those lines
                # before widening the geometry bound; a translated colon or
                # a larger OCR box alone cannot move it behind the figure.
                or (row['source_boxes'][1][3]-row['source_boxes'][1][1] > .04
                    and not (3 <= row.get('continuation_line_count', 0) <= (8 if joined_tail else 6)
                             and row['source_boxes'][1][3]-row['source_boxes'][1][1] <= (.12 if joined_tail else .08)
                             and hi-lo+end-start <= 1200))
                or not ''.join(a['content'][s:e] for a,s,e in tail).rstrip().endswith((':', '：'))
                or not list_range and (display['kind'] != 'display_math' or display['role'] != 'equation')
                or display['page'] != tail[-1][0]['page']
                or index.prefix[following] != end
                or display['length'] > 2400 or not display.get('bbox')
                or display['bbox'][3]-display['bbox'][1] > .15):
            continue
        bounds = [(lo, hi), (start, keep_end)]
        if (any(a['id'] in changed or a.get('source_panel') or a.get('recovery_issue')
                for a,_,_ in [*prefix, *tail, *following_parts])
                or any(r['lo'] < z and x < r['hi'] for x,z in bounds
                       for r in [*registry, *exclusions, *occupied])):
            continue
        result.append(dict(method=('reviewed_list_unit_after_figure' if list_range else
                                  'reviewed_formula_unit_after_figure'), lo=lo, hi=hi,
            insert_before=start, keep_end=keep_end,
            prefix_atoms=[a['id'] for a,_,_ in prefix], figures=row['figures'],
            following=tail[0][0]['id'], source_pages=row['source_pages'],
            source_boundary=row['source_boundary'],
            **({'continuation_prose_groups':tail_groups} if joined_tail else {}),
            continuation_join=[row['left'], row['right']]))
    return result


def formula_flow_rows(index, registry=(), exclusions=(), occupied=(), changed=(), *, pages=(), owned_notes=(), page_notes=(), image_rows=()):
    """Move a short, source-proven formula prefix behind an intervening figure.

    Accept a colon-ended bottom-page paragraph, at most one display, and a
    following page whose complete figure/caption precedes either its display
    or a literal native 'and/or' plus display. The connector may instead end
    the preceding page after its first display. A bounded native relative
    clause ending in a colon can also introduce a rearrangement of that
    display. Reviewed scope is mandatory.
    All source atoms stay unchanged; ambiguous notes, edits and structure stop
    the move. The renderer emits the bounded complete unit exactly once.
    """
    source=index.source.get('source_pdf')
    if not pages or not source or not Path(source).is_file():return []
    groups=[]
    lateral_members = [set(r['members']) for r in image_rows if r.get('lateral_caption')]
    for group in native_groups(index,allow_ocr=True):
        atoms=group['atoms']
        # A reviewed multi-panel row already proves its complete lateral
        # caption and raster ownership. Inspect its serialized runs separately
        # so the mixed image/caption group cannot hide a following display.
        if any({a['id'] for a in atoms} <= owned for owned in lateral_members):
            from itertools import groupby
            for _, run in groupby(atoms, key=lambda a:(a['kind']=='image', a['role'], tuple(a['bbox']))):
                part=list(run); boxes=[a['bbox'] for a in part]
                start=index.ids[part[0]['id']];end=index.ids[part[-1]['id']]+1
                groups.append(dict(group,atoms=part,lo=index.prefix[start],hi=index.prefix[end],
                    bbox=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                          max(b[2] for b in boxes),max(b[3] for b in boxes)]))
            continue
        leading=[]
        if (len(atoms)>=2 and atoms[0]['kind']=='text'
                and atoms[0]['role'] in {'image_caption','chart_caption'}
                and re.fullmatch(r'[a-zA-Z][)）]?',atoms[0]['content'].strip())
                and atoms[1]['kind']=='image'):
            label,body=atoms[0]['bbox'],atoms[1]['bbox']
            if (body[0]-.07<=label[0]<body[0] and label[2]<=body[0]+.02
                    and abs(label[1]-body[1])<=.025 and label[3]-label[1]<=.035):
                leading=atoms[:1];atoms=atoms[1:]
        body=atoms[0]['bbox']
        caption_boxes=[a['bbox'] for a in atoms[1:]]
        # The common extraction schema also stores a body and its following
        # caption in one block. Split only this complete, ordered form for
        # inspection; source groups, atoms and output anchors remain intact.
        if (len(atoms)>1 and atoms[0]['kind']=='image'
                and all(a['kind'] in {'text','math'}
                        and a['role'] in {'image_caption','chart_caption'} for a in atoms[1:])
                and all(b[1]>=body[3]-.01 for b in caption_boxes)
                and min(b[1] for b in caption_boxes)-body[3]<=.08
                and min(max(b[2] for b in caption_boxes),body[2])
                    -max(min(b[0] for b in caption_boxes),body[0])>=.6*(body[2]-body[0])):
            for part in ([leading] if leading else [])+[atoms[:1],atoms[1:]]:
                boxes=[a['bbox'] for a in part]
                start=index.ids[part[0]['id']];end=index.ids[part[-1]['id']]+1
                groups.append(dict(group,atoms=part,lo=index.prefix[start],hi=index.prefix[end],
                    formula_panel_label=bool(leading and part is leading),
                    bbox=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                          max(b[2] for b in boxes),max(b[3] for b in boxes)]))
        elif leading and len(atoms)==1:
            # A multi-panel chart can store each label before its image and
            # put the sole complete caption after the last panel. Inspect
            # these parts separately without changing their source groups.
            for part in (leading,atoms):
                boxes=[a['bbox'] for a in part]
                start=index.ids[part[0]['id']];end=index.ids[part[-1]['id']]+1
                groups.append(dict(group,atoms=part,lo=index.prefix[start],hi=index.prefix[end],
                    formula_panel_label=part is leading,
                    bbox=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                          max(b[2] for b in boxes),max(b[3] for b in boxes)]))
        else:groups.append(group)
    furniture={'header','footer','page_number'}
    def decorative(g):
        return all(a['role'] in furniture for a in g['atoms']) or any(
            r.get('method') == 'native_repeated_ruled_running_header'
            and r.get('reason') == 'source_marginal'
            and r['lo'] <= g['lo'] and g['hi'] <= r['hi'] for r in exclusions)
    def prose(g):return all(a['kind'] in {'text','math'} and a['role'] in {'text','paragraph'}
                           and a['block_type'] in {'text','paragraph'} for a in g['atoms'])
    def display(g):return len(g['atoms'])==1 and g['atoms'][0]['kind']=='display_math'
    def intersects(g, rows):return any(r['lo']<g['hi'] and g['lo']<r['hi'] for r in rows)
    def independent_note(g):
        # A margin note may be serialized at the start/end of the page rather
        # than beside its owner. Bypass only its complete, live-proved range;
        # its owner must later be verified outside the entire moved unit.
        if not all(a['kind'] in {'text','math'} and a['role']=='aside_text'
                   for a in g['atoms']):return None
        bounds=[g['lo'],g['hi']]
        owners=[r for r in owned_notes if r.get('method')=='explicit_geometric_side_note'
                and bounds in r.get('note_ranges',[])
                and any(e.get('method')=='native_owned_note_ink'
                        and e.get('range')==bounds
                        and 0<e.get('max_font_size',0)<.9*e.get('body_font_size',0)
                        and max(e.get('color',[0]))-min(e.get('color',[0]))>.05
                        for e in r.get('note_ink_evidence',[]))]
        return owners[0] if len(owners)==1 else None
    import pymupdf
    result=[]
    with pymupdf.open(source) as pdf:
        drawings={}
        def native_text(g):
            page=pdf[g['page']];b=g['bbox']
            clip=pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                                for k,v in enumerate(b)))+(-.6,-.6,.6,.6)
            return page.get_text(clip=clip,sort=True).strip()
        def panel_label_proved(g):
            text=native_text(g).replace(' ','')
            if text:
                label=g['atoms'][0]['content'].strip().replace('）',')')
                return text==label or re.fullmatch(r'[a-zA-Z]',label) and text==label+')'
            # Some modern figures outline their letters instead of storing
            # text. In this explicitly reviewed scope, require two bounded
            # filled glyph paths; a frame, rule or empty OCR box is no proof.
            page=pdf[g['page']];b=g['bbox']
            box=pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                                  for k,v in enumerate(b)))+(-1,-1,1,1)
            if g['page'] not in drawings:drawings[g['page']]=page.get_drawings()
            glyphs=[v for v in drawings[g['page']] if v.get('fill') is not None
                    and max(v['fill'])<.3 and box.contains(v['rect'])
                    and v['rect'].width>1 and v['rect'].height>3]
            return len(glyphs)>=2
        def connector(g):
            return (prose(g) and g['bbox'][2]-g['bbox'][0]<.12
                    and g['bbox'][3]-g['bbox'][1]<.035
                    and native_text(g).lower() in {'and','or'})
        def bottom_connector(g, intro, preceding):
            if connector(g):
                return True
            # A relative clause belongs to the preceding displayed relation;
            # an arbitrary new colon-ended paragraph does not. Require live
            # single-line ink, the same body left edge and a small display
            # gap, as well as the translated colon. Never infer this from
            # translated wording or an OCR rectangle alone.
            text = native_text(g)
            return (prose(g) and g['bbox'][2]-g['bbox'][0] <= .5
                    and g['bbox'][3]-g['bbox'][1] <= .025
                    and abs(g['bbox'][0]-intro['bbox'][0]) <= .015
                    and 0 <= g['bbox'][1]-preceding['bbox'][3] <= .035
                    and 0 < len(text) <= 100
                    and re.fullmatch(r'which [^\n.!?;:]+:', text) is not None
                    and index.text(g['lo'], g['hi']).rstrip().endswith((':','：')))
        for n,g in enumerate(groups):
            if (g['page']+1 not in pages or g['page']+2 not in pages or not prose(g)
                    # A trailing colon clause can itself look like a short
                    # introduction. Its accepted complete derivation already
                    # owns this prefix; do not emit a second overlapping move.
                    or any(row['lo'] <= g['lo'] < row['hi'] for row in result)
                    or g['bbox'][1]<.65 or g['bbox'][3]-g['bbox'][1]>.08
                    or not ''.join(a['content'] for a in g['atoms'] if a['kind']=='text').rstrip().endswith((':','：'))
                    or not 0<=g['page']<len(pdf)-1 or not native_text(g).endswith(':')):continue
            prefix=[g];j=n+1
            carried = [o for o in owned_notes
                       if o.get('method') == 'explicit_geometric_side_note'
                       and o.get('main_range') == [g['lo'], g['hi']]
                       and o.get('main_ranges', [o['main_range']]) == [o['main_range']]
                       and not any(o.get(k) for k in ('following_range', 'following_rows',
                           'table', 'prose_prefix_range', 'prose_continuation_range', 'render_at'))]
            carried_owner = carried[0] if len(carried) == 1 else None
            if j<len(groups) and groups[j]['page']==g['page'] and display(groups[j]):
                prefix.append(groups[j]);j+=1
            preceding_connector = (len(prefix)==2 and j<len(groups)
                and groups[j]['page']==g['page']
                and bottom_connector(groups[j], g, prefix[-1]))
            if preceding_connector:
                prefix.append(groups[j]);j+=1
                # A longer definition can start higher on the page, but the
                # first display and its native connector must reach its foot.
                if prefix[-1]['bbox'][1]<.8:continue
            elif g['bbox'][1]<.75:continue
            middle=[];figures=[];captions=[];notes=[]
            while j<len(groups):
                z=groups[j]
                if decorative(z):middle.append(z);j+=1;continue
                owner=independent_note(z)
                if owner and z['page'] in {g['page'],g['page']+1}:
                    notes.append((z,owner));middle.append(z);j+=1;continue
                if z['page']!=g['page']+1:break
                if z.get('formula_panel_label') and not panel_label_proved(z):break
                if all(a['kind']=='image' for a in z['atoms']):figures.append(z)
                elif all(a['role'] in {'image_caption','chart_caption'} for a in z['atoms']):captions.append(z)
                else:break
                middle.append(z);j+=1
            if not figures or not captions or j>=len(groups):continue
            target=groups[j];tail=[target]
            if target['page']!=g['page']+1:continue
            if (len(prefix)==1 or preceding_connector) and display(target):pass
            elif (len(prefix)==2 and connector(target) and j+1<len(groups)
                  and groups[j+1]['page']==target['page'] and display(groups[j+1])):
                tail.append(groups[j+1])
            else:continue
            all_groups=prefix+middle+tail
            atoms=[a for z in all_groups for a in z['atoms']]
            carried_notes = [(z,o) for z,o in notes if o is carried_owner]
            # OCR may serialize the page's margin column before its body.
            # Reuse only the same complete, independently proved container;
            # these earlier notes are already skipped by its normal renderer.
            leading_notes = [] if carried_owner is None else [
                             (z,carried_owner) for z in groups[:n]
                             if z['hi'] <= g['lo'] and z['page'] == g['page']
                             and [z['lo'],z['hi']] in carried_owner['note_ranges']
                             and independent_note(z) is carried_owner]
            carried_notes += leading_notes
            carrying = carried_owner is not None and len(prefix)==len(tail)==1
            # Carry only a complete source-proved marginal container. The
            # introduction, note and display will reuse its existing renderer.
            carrying = (carrying and bool(carried_notes)
                        and sorted([z['lo'],z['hi']] for z,_ in carried_notes)
                            == sorted(carried_owner['note_ranges'])
                        and all(z['page']==g['page'] for z,_ in carried_notes))
            obstacles = [r for r in occupied if not (carrying and
                (r['lo'],r['hi']) == (carried_owner['lo'],carried_owner['hi']))]
            # A group omitted by native_groups is an unknown obstacle, even
            # when its rectangle looks like ordinary page furniture.
            ids=[a['id'] for a,_,_ in index.fragments(prefix[0]['lo'],tail[-1]['hi'])]
            if (ids!=[a['id'] for a in atoms]
                    or any(a['page']+1 not in pages or a['id'] in changed
                           or a.get('source_panel') or a.get('recovery_issue')
                           for a in atoms+[a for z,_ in leading_notes for a in z['atoms']])
                    or any(intersects(z,[*registry,*exclusions]) for z,_ in leading_notes)
                    or any(intersects(z,[*registry,*exclusions,*obstacles]) for z in prefix+tail)
                    or any(r['lo']<tail[-1]['hi'] and g['lo']<r['hi'] and r.get('kind')!='figure' for r in registry)
                    or any(not (owner['hi']<=g['lo'] or tail[-1]['hi']<=owner['lo'])
                           for _,owner in notes if not (carrying and owner is carried_owner))
                    or any(not decorative(z) and intersects(z,exclusions) for z in middle)
                    or min(z['bbox'][1] for z in figures)>.3
                    # A caption may extend below a bounded top-page figure.
                    # Its lower edge must not make the short introduction
                    # stay above the entire figure/caption and its display.
                    or max(z['bbox'][3] for z in figures)>(.65 if preceding_connector else .5)
                    or max(z['bbox'][3] for z in figures+captions)>.65
                    or not 0<=target['bbox'][1]-max(z['bbox'][3] for z in figures+captions)<=.15
                    or sum(z['bbox'][3]-z['bbox'][1] for z in prefix+tail)>.3
                    or sum(z['hi']-z['lo'] for z in prefix+tail)>1200):continue
            result.append(dict(method='reviewed_formula_unit_after_figure',lo=g['lo'],hi=prefix[-1]['hi'],
                insert_before=target['lo'],keep_end=tail[-1]['hi'],
                prefix_atoms=[a['id'] for z in prefix for a in z['atoms']],
                figures=[a['id'] for z in figures for a in z['atoms']],
                following=target['atoms'][0]['id'],source_pages=[g['page']+1,target['page']+1],
                source_boundary=[native_text(g),native_text(target) if prose(target) else 'display'],
                **(dict(carried_margin_owner=list(carried_owner['main_range'])) if carrying else {}),
                **(dict(independent_margin_notes=[dict(note_range=[z['lo'],z['hi']],
                    owner_range=[owner['lo'],owner['hi']]) for z,owner in notes
                    if not (carrying and owner is carried_owner)]) if notes else {})))
    result.extend(_full_page_figure_flows(index, groups, registry, exclusions,
                                         occupied, changed, pages, page_notes))
    return result


def _full_page_figure_flows(index, groups, registry, exclusions, occupied, changed,
                            pages, page_notes):
    """An entire illustration page can separate a short prefix and display.

    Bypass only complete, matched page notes whose callouts precede the prefix;
    their existing renderer keeps them with those callouts. An unknown note,
    body paragraph, unreviewed page or partial figure remains a barrier.
    """
    import pymupdf
    furniture = {'header', 'footer', 'page_number'}
    result = []
    def intersects(g, rows):
        return any(r['lo'] < g['hi'] and g['lo'] < r['hi'] for r in rows)
    def decorative(g):
        return all(a['role'] in furniture for a in g['atoms']) or any(
            r.get('method') == 'native_repeated_ruled_running_header'
            and r.get('reason') == 'source_marginal'
            and r['lo'] <= g['lo'] and g['hi'] <= r['hi'] for r in exclusions)
    with pymupdf.open(index.source['source_pdf']) as pdf:
        for n, g in enumerate(groups):
            page = g['page']
            if (not {page+1, page+2, page+3} <= set(pages) or page+2 >= len(pdf)
                    or g['bbox'][1] < .75 or g['bbox'][3]-g['bbox'][1] > .06
                    or g['hi']-g['lo'] > 400
                    or not all(a['kind'] in {'text','math'}
                               and a['role'] in {'text','paragraph'}
                               and a['block_type'] in {'text','paragraph'} for a in g['atoms'])
                    or not index.text(g['lo'],g['hi']).rstrip().endswith((':','：'))
                    or intersects(g,[*registry,*exclusions,*occupied])):
                continue
            native = pdf[page]
            box = pymupdf.Rect(*(v*(native.rect.width if k%2==0 else native.rect.height)
                                    for k,v in enumerate(g['bbox'])))+(-.6,-.6,.6,.6)
            boundary = native.get_text(clip=box,sort=True).strip()
            if not boundary.endswith(':'):
                continue
            middle, figures, captions, bypassed = [], [], [], []
            j = n+1
            while j < len(groups):
                z = groups[j]
                if z['page'] <= page+2 and decorative(z):
                    middle.append(z); j += 1; continue
                if z['page'] > page+1:
                    break
                if z['page'] == page and all(a['role']=='page_footnote' for a in z['atoms']):
                    notes = [v for v in page_notes if v.get('status')=='matched'
                             and v['lo'] <= z['lo'] < z['hi'] <= v['hi']
                             and v.get('reference') and v['reference']['hi'] <= g['lo']
                             and v['insert_after'] <= g['lo']]
                    if len(notes) != 1:
                        break
                    bypassed.append((z,notes[0])); middle.append(z); j += 1; continue
                if z['page'] != page+1:
                    break
                if all(a['kind']=='image' for a in z['atoms']):
                    figures.append(z)
                elif all(a['role'] in {'image_caption','chart_caption'} for a in z['atoms']):
                    captions.append(z)
                else:
                    break
                middle.append(z); j += 1
            if j == len(groups) or not figures or len(figures) != len(captions):
                continue
            target = groups[j]
            figure_groups = [z for z in middle if z in figures or z in captions]
            if (target['page'] != page+2 or len(target['atoms']) != 1
                    or target['atoms'][0]['kind'] != 'display_math'
                    or target['bbox'][1] > .25 or target['bbox'][3]-target['bbox'][1] > .15
                    or target['hi']-target['lo'] > 1200
                    or intersects(target,[*registry,*exclusions,*occupied])
                    or figure_groups != [z for pair in zip(figures,captions) for z in pair]
                    or min(z['bbox'][1] for z in figures) > .3
                    or max(z['bbox'][3] for z in figures+captions) > .89):
                continue
            # Every body has one complete following caption, without overlap
            # with another body/caption or an unrelated text column.
            if any(not (0 <= c['bbox'][1]-f['bbox'][3] <= .08
                        and min(c['bbox'][2],f['bbox'][2])-max(c['bbox'][0],f['bbox'][0])
                            >= .6*(f['bbox'][2]-f['bbox'][0])) for f,c in zip(figures,captions)):
                continue
            if any(a['bbox'][3] > b['bbox'][1]+.01 for a,b in zip(figure_groups,figure_groups[1:])):
                continue
            all_groups = [g,*middle,target]
            atoms = [a for z in all_groups for a in z['atoms']]
            if ([a['id'] for a,_,_ in index.fragments(g['lo'],target['hi'])]
                    != [a['id'] for a in atoms]
                    or any(a['id'] in changed or a.get('source_panel') or a.get('recovery_issue') for a in atoms)
                    or any(not decorative(z) and intersects(z,exclusions) for z in middle)
                    or any(r['lo'] < target['hi'] and g['lo'] < r['hi'] for r in registry)
                    or any(sorted({a['id'] for z,note in bypassed if note['id']==note_id for a in z['atoms']})
                           != sorted(a['id'] for a,_,_ in index.fragments(note['lo'],note['hi']))
                           for note_id,note in {v['id']:v for _,v in bypassed}.items())):
                continue
            result.append(dict(method='reviewed_formula_unit_after_figure',lo=g['lo'],hi=g['hi'],
                insert_before=target['lo'],keep_end=target['hi'],
                prefix_atoms=[a['id'] for a in g['atoms']],
                figures=[a['id'] for z in figures for a in z['atoms']],
                following=target['atoms'][0]['id'],source_pages=[page+1,page+2,page+3],
                source_boundary=[boundary,'display'],
                bypassed_page_note_ids=sorted({v['id'] for _,v in bypassed})))
    return result
