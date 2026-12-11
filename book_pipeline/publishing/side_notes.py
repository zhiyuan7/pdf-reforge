"""Bounded lateral notes supported by adjacent, disjoint source geometry."""
from collections import OrderedDict
from pathlib import Path
from unicodedata import east_asian_width


def include_following_display(index, rows, barriers=(), changed=(), *, for_column_evidence=False):
    """Measure a colon-ending lateral paragraph with its bounded next formula.

    Preserve source ownership, never cross structural or page boundaries, and
    leave long derivations in ordinary flow instead of making a tall box.
    Column witnessing may inspect a longer bounded derivation without using
    that inspection as permission to put the derivation inside a lateral box.
    """
    from book_pipeline.structure.headings import valid_box
    result = []
    column_groups = None
    for row in rows:
        if (row['method'] not in {'explicit_geometric_side_note', 'native_small_font_side_note',
                                 'native_marginal_glossary'} or row.get('table')
                or row['hi'] == index.prefix[-1]
                or not index.text(*row['main_range']).rstrip().endswith((':','：'))):
            result.append(row); continue
        cursor = row['hi']
        for lo,hi in sorted(row['note_ranges']):
            if lo == cursor:
                cursor = hi
        if cursor == index.prefix[-1]:
            result.append(row); continue
        first = index.ids[index.address(cursor)['atom']]
        atom = index.atoms[first]
        main = [a for a,_,_ in index.fragments(*row['main_range'])]
        b, c = main[-1].get('block_bbox') or main[-1].get('bbox'), atom.get('bbox')
        if row.get('main_column_evidence'):
            b = row['main_bbox']
        members = index.groups[atom['group']]
        parts = [index.atoms[n] for n in members]
        # Extraction may serialize the equation, whitespace and its tag as
        # separate leaves of one display. Bound the entire contiguous group;
        # ordinary prose, separate groups and partial displays still abstain.
        whole_display = (members == list(range(first, members[-1]+1))
            and all(a['page'] == atom['page'] and a['role'] == 'equation'
                    and (a['kind'] == 'display_math' or a['kind'] == 'text' and not a['content'].strip())
                    and valid_box(a.get('bbox')) for a in parts))
        if whole_display:
            boxes = [a['bbox'] for a in parts]
            c = [min(v[0] for v in boxes), min(v[1] for v in boxes),
                 max(v[2] for v in boxes), max(v[3] for v in boxes)]
        end = index.prefix[members[-1]+1]
        alignment = None
        if whole_display:
            from book_pipeline.publishing.native_math_rows import native_aligned_display_runs
            alignment = next((r for r in native_aligned_display_runs(index,
                dict(corrections=[dict(atom=a) for a in changed]),
                barriers={r[k] for r in barriers for k in ('lo', 'hi')},
                skipped=[(r['lo'],r['hi']) for r in barriers], start=cursor)
                if r['lo'] == cursor), None)
        if alignment:
            end = alignment['hi']
            parts = [a for a, _, _ in index.fragments(cursor, end)]
            boxes = [a['bbox'] for a in parts]
            c = [min(v[0] for v in boxes), min(v[1] for v in boxes),
                 max(v[2] for v in boxes), max(v[3] for v in boxes)]
        column_right = b[2] if valid_box(b) else 0
        if (atom['kind'] == 'display_math' and atom['page'] == main[0]['page']
                and valid_box(b) and valid_box(c) and c[2] > column_right+.03):
            # A short, single-line introduction does not fill its column.
            # Another source paragraph on the same left edge can witness the
            # full width, including the following equation's right-hand tag.
            from book_pipeline.publishing.native_lateral import native_groups
            if column_groups is None:
                column_groups = native_groups(index,allow_ocr=True)
            for g in column_groups:
                box = g['bbox']
                if (g['page'] == atom['page'] and abs(box[0]-b[0]) <= .01
                        and .3 <= box[2]-box[0] <= .8 and box[3]-box[1] >= .025
                        and all(a['kind'] in {'text','math'} and a['role'] in {'text','paragraph'}
                                and a['id'] not in changed and not a.get('recovery_issue')
                                for a in g['atoms'])
                        and not any(r['lo'] < g['hi'] and g['lo'] < r['hi'] for r in barriers)):
                    column_right = max(column_right,box[2])
        height_limit = .18 if alignment else .12
        if (for_column_evidence and row.get('main_column_evidence', {}).get('method')
                == 'native_single_line_introduction_column'):
            height_limit = .24
        if (atom['kind'] != 'display_math' or not whole_display
                or atom['page'] != main[0]['page'] or any(a['page'] != atom['page'] for a in main)
                or any(a['id'] in changed or a.get('source_panel') or a.get('recovery_issue') for a in parts)
                or sum(len(a['content']) for a in parts) > 1400 or not valid_box(b) or not valid_box(c)
                or c[3]-c[1] > height_limit or not -.01 <= c[1]-b[3] <= .06
                or c[0] < b[0]-.03 or c[2] > column_right+.03
                or any(r['lo'] < end and row['lo'] < r['hi']
                       and [r['lo'],r['hi']] not in [row['main_range'], *row['note_ranges']]
                       for r in barriers)
                or any(other is not row and other['lo'] < end and row['hi'] < other['hi'] for other in rows)):
            result.append(row); continue
        result.append(dict(row, hi=end, following_range=[cursor,end],
                           **(dict(following_alignment=alignment) if alignment else {})))
    return result


def explicit_side_note_rows(index, registry=(), exclusions=(), changed=(), *, reviewed_prose_pages=(), reviewed_owners=()):
    """Attach explicitly classified asides to a unique disjoint paragraph.

    OCR often emits all asides after the main column. Source geometry, rather
    than that serialization order or English glyph identity, owns the note;
    this also preserves the relationship after translation.
    """
    from book_pipeline.publishing.native_lateral import native_groups
    from book_pipeline.publishing.native_margin_notes import native_margin_evidence, native_formula_gap_evidence
    from book_pipeline.structure.run_in_titles import mixed_run_in_title_spans
    groups = native_groups(index, allow_ocr=True)
    from book_pipeline.publishing.reviewed_margin_groups import reviewed_margin_groups
    groups = reviewed_margin_groups(index,groups,reviewed_prose_pages,[*registry,*exclusions],changed)
    reviewed_notes = {r.get('note_group') for r in reviewed_owners}
    observed = native_margin_evidence(index, allow_fragmented_owners=True,
        groups=[g for g in groups if all(a.get('extraction_method')=='native' for a in g['atoms'])
                or g['page']+1 in reviewed_prose_pages])
    # Unclassified OCR boxes on a reviewed native-text page can use the same
    # independent glyph proof. Existing explicit OCR asides retain their
    # established geometry unless an explicit reviewed owner selects the live
    # evidence: the lower overlap floor can include a short neighboring
    # paragraph as an additional owner.
    # Require chromatic ink for the extension; a scan without live text or a
    # small black body label cannot establish an aside.
    observed = {g['group']: observed[g['group']] for g in groups if g['group'] in observed
                and (all(a.get('extraction_method')=='native' for a in g['atoms'])
                     or (all(a['role']!='aside_text' for a in g['atoms'])
                         or g['group'] in reviewed_notes)
                     and (color := observed[g['group']]['color']) is not None
                     and max(color)-min(color) > .08)}
    observed.update(native_formula_gap_evidence(index,groups,reviewed_prose_pages,
                                               [*registry,*exclusions],changed))
    mixed_groups = {r['group'] for r in mixed_run_in_title_spans(index)}
    def available(group):
        return (not any(a['id'] in changed or a.get('recovery_issue') for a in group['atoms'])
                and not any(r['lo'] < group['hi'] and group['lo'] < r['hi']
                            for r in [*registry, *exclusions]))
    # Native sources may serialize every centered line of a marginal reference
    # separately. Join only consecutive live small-ink lines with the same
    # owners and normal baseline leading; a blank line keeps references apart.
    note_groups = []
    for group in groups:
        previous = note_groups[-1] if note_groups else None
        a = observed.get(previous['group']) if previous else None
        b = observed.get(group['group'])
        if (a and b and available(previous) and available(group)
                and previous['group'] not in reviewed_notes and group['group'] not in reviewed_notes
                and previous['page'] == group['page'] and previous['hi'] == group['lo']
                and set(a['owners']) == set(b['owners']) and a['color'] is not None
                and a['color'] == b['color']
                and abs(sum(previous['bbox'][::2])-sum(group['bbox'][::2])) <= .02
                and .8*b['normalized_font_size'] <= b['baseline_band'][0]-a['baseline_band'][1]
                    <= 1.6*b['normalized_font_size']
                and group['bbox'][3]-previous['bbox'][1] <= .12):
            boxes = [previous['bbox'], group['bbox']]
            note_groups[-1] = dict(previous, hi=group['hi'], atoms=previous['atoms']+group['atoms'],
                bbox=[min(c[0] for c in boxes),min(c[1] for c in boxes),
                      max(c[2] for c in boxes),max(c[3] for c in boxes)])
            observed[previous['group']] = dict(a, baseline_band=[a['baseline_band'][0],b['baseline_band'][1]],
                source_text=a['source_text']+'\n'+b['source_text'])
        else:
            note_groups.append(group)
    from book_pipeline.publishing.native_prose import fragmented_native_prose
    from book_pipeline.publishing.native_margin_notes import numbered_margin_parts
    partitioned = []
    by_group = {g['group']:g for g in groups}
    for note in note_groups:
        proof = observed.get(note['group'])
        parts = (numbered_margin_parts(index,note,proof)
                 if proof and note['group'] not in reviewed_notes and available(note) else [])
        for part in parts:
            c = part['bbox']
            owners = [key for key in proof['owners'] if key in by_group
                and min(c[3],by_group[key]['bbox'][3])-max(c[1],by_group[key]['bbox'][1])
                    >= .35*min(c[3]-c[1],by_group[key]['bbox'][3]-by_group[key]['bbox'][1])]
            observed[part['group']] = dict(proof, owners=owners)
        partitioned.extend(parts or [note])
    note_groups = partitioned
    joins = fragmented_native_prose(index, registry, exclusions, changed, margin_notes=observed,
                                   reviewed_pages=reviewed_prose_pages)
    pairs = {(r['left'], r['right']) for r in joins}
    merged = []
    for group in groups:
        if group['group'] in observed:
            continue
        if merged and (merged[-1]['atoms'][-1]['id'], group['atoms'][0]['id']) in pairs:
            previous = merged[-1]
            boxes = [previous['bbox'], group['bbox']]
            merged[-1] = dict(previous, hi=group['hi'],
                atoms=previous['atoms']+group['atoms'],
                members=previous['members']+group.get('members',[group['group']]),
                ranges=previous['ranges']+[[group['lo'], group['hi']]],
                bbox=[min(b[0] for b in boxes), min(b[1] for b in boxes),
                      max(b[2] for b in boxes), max(b[3] for b in boxes)])
        else:
            merged.append(dict(group, members=group.get('members',[group['group']]), ranges=[[group['lo'],group['hi']]]))
    # Count full-width text by its reading width: a concise Chinese translation
    # must not lose the aside that belongs to its original paragraph geometry.
    def short_reviewed_introduction(g):
        # A reviewed, translated formula introduction can fall below the usual
        # prose-length floor. Reuse the bounded-display proof instead of
        # lowering that floor for unrelated short labels and prose.
        if g['page']+1 not in reviewed_prose_pages:
            return False
        # A reviewed owner can be a short condition at the page foot, with
        # its equation on the next page. The explicit mapping and live small
        # colored glyphs establish this paragraph independently of the next
        # display; keep the usual length and disjoint-column checks below.
        if (index.text(g['lo'], g['hi']).rstrip().endswith((':', '：'))
                and any(r.get('main_group') == g['group'] and r.get('evidence')
                        and g['group'] in observed.get(r.get('note_group'), {}).get('owners', [])
                        for r in reviewed_owners)):
            return True
        if g.get('main_column_evidence', {}).get('method') == 'native_single_line_introduction_column':
            # This proof already checked the live colon, interleaved colored
            # notes, column witnesses and next display. A long derivation
            # witnesses the owner but must keep its ordinary breakable flow.
            return True
        probe = dict(method='explicit_geometric_side_note',lo=g['lo'],hi=g['hi'],
                     main_range=[g['lo'],g['hi']],note_ranges=[])
        if g.get('main_column_evidence'):
            probe.update(main_bbox=g['bbox'],main_column_evidence=g['main_column_evidence'])
        return bool(include_following_display(index,[probe],[*registry,*exclusions],changed)[0]
                    .get('following_range'))
    mains = [g for g in merged if available(g)
             and all(a['kind'] in {'text', 'math'} and (a['role'] in {'text', 'paragraph'}
                     or (g['group'] in mixed_groups or g.get('run_in_label')) and a['role']=='paragraph_title')
                     for a in g['atoms'])
             and .3 <= g['bbox'][2]-g['bbox'][0] <= .8
             # Normalized decimal coordinates can subtract to just below the
             # exact height floor. Tolerate floating-point noise only.
             and (.015-1e-12 <= g['bbox'][3]-g['bbox'][1] <= .28
                  or g.get('main_column_evidence') and 0 < g['bbox'][3]-g['bbox'][1] < .015)
             and g['hi']-g['lo'] <= 1800
             and ((weight := sum(2 if east_asian_width(c) in {'W','F'} else 1
                                 for a in g['atoms'] for c in a['content'])) >= 40
                  or weight >= 20 and short_reviewed_introduction(g))]
    reviewed = {}
    for row in reviewed_owners:
        note = row.get('note_group')
        if (not isinstance(note,str) or note in reviewed
                or not isinstance(row.get('main_group'),str) or not row.get('evidence')):
            raise ValueError('Invalid or duplicate reviewed margin-note ownership')
        reviewed[note] = row
    owned = OrderedDict()
    for note in note_groups:
        c = note['bbox']
        review = reviewed.get(note['group'])
        if (not available(note) or not (note['group'] in observed or all(
                a['kind'] in {'text', 'math'} and a['role']=='aside_text' for a in note['atoms']))
                or not .035 <= c[2]-c[0] <= .22 or not 0 < c[3]-c[1] <= .15
                or not (1 if note['group'] in observed else 4) <= note['hi']-note['lo'] <= 240):
            if review: raise ValueError('Reviewed margin note is unavailable or has invalid geometry')
            continue
        candidates, tail_candidates = [], []
        for main in mains:
            if review and main['group'] != review['main_group']:
                continue
            if not review and note['group'] in observed and not set(observed[note['group']]['owners']) <= set(main['members']):
                continue
            b = main['bbox']
            overlap = min(b[3],c[3])-max(b[1],c[1])
            # A multiline margin reference can start alongside the paragraph's
            # final line and continue beside the following display. Requiring
            # half its height loses such references after OCR box rounding.
            # Keep real overlap, a bounded tail, and unique ownership below.
            tail_aligned = (overlap >= .003 and b[3]-.012 <= c[1] < b[3]
                            and c[3]-b[3] <= .04 and c[3]-c[1] <= .05)
            if (main['page']==note['page']
                    and (.008 <= c[0]-b[2] <= .12 or .008 <= b[0]-c[2] <= .12)):
                if review and note['group'] in observed and overlap > 0:
                    candidates.append(main)
                elif (not review and observed.get(note['group'],{}).get('method') == 'native_small_margin_formula_gap'
                        and observed[note['group']]['owner'] in main['members']):
                    candidates.append(main)
                elif not review and overlap >= .5*min(b[3]-b[1],c[3]-c[1]):
                    candidates.append(main)
                elif not review and tail_aligned:
                    tail_candidates.append(main)
        # A fully aligned paragraph takes precedence over a tiny overlap with
        # its predecessor. Tail alignment is only a fallback, never a tie-break
        # between two paragraphs with equally strong evidence.
        candidates = candidates or tail_candidates
        if review and len(candidates) != 1:
            raise ValueError('Reviewed margin-note owner lacks unique live disjoint source geometry')
        if len(candidates)==1:
            main=candidates[0]
            owned.setdefault(main['group'], (main, []))[1].append(note)
    rows = []
    for main, notes in owned.values():
        b=main['bbox'];notes.sort(key=lambda n:n['bbox'][1])
        # Mixed sides or overlapping notes have no unambiguous column layout.
        if (len({n['bbox'][0]>b[2] for n in notes})!=1
                or any(a['bbox'][3]>z['bbox'][1] for a,z in zip(notes,notes[1:]))):
            continue
        c=[min(n['bbox'][0] for n in notes),min(n['bbox'][1] for n in notes),
           max(n['bbox'][2] for n in notes),max(n['bbox'][3] for n in notes)]
        extent=max(b[2],c[2])-min(b[0],c[0])
        widths=[(b[2]-b[0])/extent,(c[2]-c[0])/extent]
        if not .07 <= widths[1] <= .3:continue
        rows.append(dict(method='explicit_geometric_side_note',lo=main['lo'],hi=main['hi'],
            main_range=[main['lo'],main['hi']],note_ranges=[[n['lo'],n['hi']] for n in notes],
            main_ranges=main['ranges'],
            prose_joins=[r for r in joins if r['left'] in {a['id'] for a in main['atoms']}
                         and r['right'] in {a['id'] for a in main['atoms']}],
            note_colors=[observed.get(n['group'],{}).get('color') for n in notes],
            note_fragment_groups=[list(dict.fromkeys(a['group'] for a in n['atoms'])) for n in notes],
            **({'note_partitions':[n.get('reference_partition') for n in notes]}
               if any(n.get('reference_partition') for n in notes) else {}),
            inferred_note_groups=[n['group'] for n in notes if n['group'] in observed],
            **({'note_geometry_evidence':[n['note_geometry_evidence'] for n in notes
                                         if n.get('note_geometry_evidence')]}
               if any(n.get('note_geometry_evidence') for n in notes) else {}),
            note_top_fractions=[1.0 if observed.get(n['group'],{}).get('method') == 'native_small_margin_formula_gap'
                               else max(0,min(.8,(n['bbox'][1]-b[1])/max(.001,b[3]-b[1])))
                                for n in notes],
            widths=widths,main_left=b[0]<c[0],
            page=main['page']+1,main_bbox=b,note_bbox=c,targets=[],
            **({'main_column_evidence':main['main_column_evidence']}
               if main.get('main_column_evidence') else {}),
            **({'run_in_labels':[main['run_in_label']]} if main.get('run_in_label') else {}),
            **({'reviewed_note_owners':[reviewed[n['group']] for n in notes if n['group'] in reviewed]}
               if any(n['group'] in reviewed for n in notes) else {})))
    from book_pipeline.publishing.native_margin_notes import referenced_display_notes
    return referenced_display_notes(index, rows, groups, reviewed_prose_pages,
                                    [*registry, *exclusions], changed)


def side_note_rows(index, panels, registry, exclusions=(), changed=()):
    groups = OrderedDict()
    for n, atom in enumerate(index.atoms):
        groups.setdefault(atom['group'], []).append(n)
    rows, occupied = [], []
    group_list = list(groups.values())
    for panel in panels:
        if panel.get('body_start'):
            continue
        members = [n for n, a in enumerate(index.atoms)
                   if (a.get('source_panel') or {}).get('id') == panel['anchor'][7:]]
        if not members:
            continue
        frame = index.atoms[members[0]]['source_panel']['bbox']
        # Full-width declarations and tall notes retain their breakable flow.
        if not .15 <= frame[2]-frame[0] <= .52 or frame[3]-frame[1] > .36:
            continue
        for positions in group_list:
            lo, hi = index.prefix[positions[0]], index.prefix[positions[-1]+1]
            if hi != panel['lo'] and lo != panel['hi']:
                continue
            atoms = [index.atoms[n] for n in positions]
            if (any(a['page'] != index.atoms[members[0]]['page'] or a.get('source_panel')
                    or a['kind'] not in {'text', 'math'} or a['role'] not in {'text', 'paragraph', 'equation_inline'}
                    or a.get('block_type') not in {'text', 'paragraph'} for a in atoms)):
                continue
            boxes = [a.get('block_bbox') or a.get('bbox') for a in atoms]
            if not all(b and len(b) == 4 for b in boxes):
                continue
            box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                   max(b[2] for b in boxes), max(b[3] for b in boxes)]
            wrapping = wrapped_geometry(index, atoms, box, frame, changed)
            original_box = box
            if wrapping:
                box = wrapping['narrow_bbox']
            overlap = min(frame[3], box[3])-max(frame[1], box[1])
            if (min(frame[3]-frame[1], box[3]-box[1]) <= 0
                    or overlap < .65*min(frame[3]-frame[1], box[3]-box[1])
                    or abs(frame[1]-box[1]) > .05 or box[3]-box[1] > .36):
                continue
            left, right = sorted([box, frame], key=lambda b:b[0])
            gap = right[0]-left[2]
            if not .008 <= gap <= .12 or left[2]-left[0] < .15:
                continue
            start, stop = min(lo, panel['lo']), max(hi, panel['hi'])
            if stop-start > 1400 or any(start < z and a < stop for a, z in occupied):
                continue
            # Boxes cannot straddle another environment, footnote, or exclusion.
            if any(o['lo'] < stop and start < o['hi'] for o in [*registry, *exclusions]):
                continue
            extent = right[2]-left[0]
            widths = [(b[2]-b[0])/extent for b in (box, frame)]
            if min(widths) < .28:
                continue
            main_first = lo < panel['lo']
            first_left = (box if main_first else frame)[0] == left[0]
            rows.append(dict(method='bounded_adjacent_source_side_note', panel=panel['anchor'],
                             lo=start, mid=hi if main_first else panel['hi'], hi=stop,
                             widths=widths if main_first else widths[::-1], first_left=first_left,
                             main_bbox=box, note_bbox=frame, page=atoms[0]['page']+1))
            if wrapping:
                rows[-1].update(wrapping, method='native_wrapped_source_side_note',
                                main_first=main_first, main_bbox=original_box)
            occupied.append((start, stop))
            panel['lateral_note'] = True
            break
    return rows


def wrapped_geometry(index, atoms, box, frame, changed=()):
    """Accept a narrowing only when live source lines prove the wrap.

    A paragraph's union bbox overlaps the note even though its first lines do
    not. Read those lines from the original PDF without changing extraction or
    text. Raster/edited/ambiguous groups keep their ordinary flow.
    """
    if (box[2] <= frame[0] or frame[2] <= box[0]
            or any(a.get('extraction_method') != 'native' or a['id'] in changed for a in atoms)
            or abs(box[1]-frame[1]) > .015 or frame[3] >= box[3]
            or box[3]-box[1] > .36):
        return None
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return None
    import pymupdf
    with pymupdf.open(source) as pdf:
        if not 0 <= atoms[0]['page'] < len(pdf):
            return None
        page = pdf[atoms[0]['page']]
        dimensions = [page.rect.width, page.rect.height]*2
        clip = pymupdf.Rect([v*d for v,d in zip(box,dimensions)]) + (-.2,-.2,.2,.2)
        lines = []
        for block in page.get_text('dict', clip=clip)['blocks']:
            for line in block.get('lines', []):
                if not ''.join(s['text'] for s in line['spans']).strip():
                    continue
                b = [v/d for v,d in zip(line['bbox'],dimensions)]
                # Other content in the block's union can only be the note.
                if (frame[0]-.001 <= b[0] < b[2] <= frame[2]+.001
                        and frame[1]-.001 <= b[1] < b[3] <= frame[3]+.001):
                    continue
                lines.append(b)
    early = [b for b in lines if b[1] < frame[3] and frame[1] < b[3]]
    later = [b for b in lines if b[1] >= frame[3]]
    if not early or not later or abs(min(b[1] for b in early)-box[1]) > .003:
        return None
    left = all(b[2]+.008 <= frame[0] for b in early)
    right = all(frame[2]+.008 <= b[0] for b in early)
    if not (left or right):
        return None
    narrow = [box[0] if left else min(b[0] for b in early), min(b[1] for b in early),
              max(b[2] for b in early) if left else box[2], max(b[3] for b in early)]
    # At least one following line must actually return across the note column.
    if not any(b[0] < frame[2]-.03 and frame[0]+.03 < b[2] for b in later):
        return None
    extent = max(box[2], frame[2])-min(box[0], frame[0])
    gap = frame[0]-narrow[2] if left else narrow[0]-frame[2]
    if not .008 <= gap <= .12 or not .15 <= narrow[2]-narrow[0] <= .52:
        return None
    return dict(narrow_bbox=narrow, note_left=right,
                note_width=(frame[2]-frame[0])/extent, gutter=gap/extent,
                source_narrow_lines=len(early), source_full_lines=len(later))
