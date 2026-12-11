"""Recover reviewed native sentences interrupted by physical page boundaries.

Move only the proven continuation to the preceding prose paragraph. Figures,
captions and matched footnotes keep their own rendering and source intervals.
"""
from pathlib import Path
import re
from collections import Counter
from statistics import median

from book_pipeline.publishing.native_lateral import native_groups


def _covered(lo, hi, ranges):
    """Several already-owned note fragments may partition one source atom."""
    for start, end in sorted(ranges):
        if end <= lo:
            continue
        if start > lo:
            return False
        lo = max(lo, end)
        if lo >= hi:
            return True
    return False


def cross_figure_prose(index, registry=(), exclusions=(), occupied=(), notes=(), changed=(), *, pages=None, ocr_pages=(), owned_notes=(), image_rows=(), prose_joins=()):
    if pages is not None and not pages:
        return []
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    reviewed_ocr = set(ocr_pages)
    # Independently recovered image rows can own standalone OCR panel letters.
    # Those letters are part of the intervening figure, not prose candidates.
    figure_members = {a for row in image_rows for a in row['members']}
    groups = [g for g in native_groups(index, allow_ocr=bool(reviewed_ocr))
              if all(a.get('extraction_method') == 'native' or a['page']+1 in reviewed_ocr
                     for a in g['atoms'])]
    # Some source figures are searchable HTML tables with an attached
    # caption. On reviewed pages they are independent intervening objects
    # just like images; move prose around them, never their cells/caption.
    table_figures, table_members = set(), set()
    if pages is not None:
        for g in groups:
            atoms = g['atoms']
            if (g['page']+1 in pages and len(atoms) >= 2 and atoms[0]['kind'] == 'table'
                    and '<table' in atoms[0]['content'].lower()
                    and all(a['kind'] in {'text','math'} and a['role'] in
                            {'table_caption','image_caption','chart_caption'} for a in atoms[1:])
                    and all(a['id'] not in changed and not a.get('source_panel')
                            and not a.get('recovery_issue') for a in atoms)
                    and atoms[0].get('bbox') and all(a.get('bbox') and
                        0 <= a['bbox'][1]-atoms[0]['bbox'][3] <= .08 for a in atoms[1:])):
                table_figures.add(atoms[0]['id'])
                table_members.update(a['id'] for a in atoms)
    # Only complete, independently owned prose paragraphs can receive a moved
    # continuation. A reviewed continuation may already own its immediately
    # following display; preserve that complete container when adding a prefix.
    known_note_rows = [r for r in owned_notes if r.get('method') in
                       {'explicit_geometric_side_note', 'native_small_font_side_note'}]
    def captured_display(r):
        bounds, main = r.get('following_range'), r.get('main_range')
        if (pages is None or not bounds or not main or bounds[0] != main[1]
                or r.get('hi') != bounds[1] or bounds[0] >= bounds[1]):
            return False
        fragments = list(index.fragments(*bounds))
        if len(fragments) != 1:
            return False
        atom, start, end = fragments[0]
        box, body = atom.get('bbox'), r.get('main_bbox')
        return (atom['kind'] == 'display_math' and atom['role'] == 'equation'
                and start == 0 and end == atom['length'] and atom['length'] <= 1800
                and atom['page']+1 in pages and atom['page']+1 == r.get('page')
                and atom['id'] not in changed and not atom.get('source_panel')
                and not atom.get('recovery_issue') and box and body
                and 0 <= box[1]-body[3] <= .08 and box[3]-box[1] <= .13
                and min(box[2],body[2])-max(box[0],body[0]) >= .6*(box[2]-box[0])
                and not any(e['lo'] < bounds[1] and bounds[0] < e['hi']
                            for e in [*registry, *exclusions]))
    owners = [r for r in known_note_rows if not r.get('table')
              and (not r.get('following_range') or captured_display(r))
              and len(r.get('main_ranges', [r.get('main_range')])) == 1
              and r.get('main_range') and r.get('note_ranges')]
    def owner(g):
        matches = [r for r in owners if r['main_range'] == [g['lo'], g['hi']]]
        return matches[0] if len(matches) == 1 else None
    def occupied_by_other(g):
        own = owner(g)
        return any(r['lo'] < g['hi'] and g['lo'] < r['hi']
                   and not (own and ((r['lo'], r['hi']) == (own['lo'], own['hi'])
                       # The renderer also retains the paragraph's original
                       # reservation after extending its box to the display.
                       or own.get('following_range')
                       and [r['lo'], r['hi']] == own['main_range']))
                   for r in occupied)
    def references(g):
        return [n for n in notes if n.get('reference')
                and n['reference']['lo'] < g['hi'] and g['lo'] < n['reference']['hi']]
    def movable_note(n, g):
        # Carry a complete, already matched page note with its callout. A
        # partial reference, unknown body or boxed owner still abstains.
        ref = n['reference']
        if (n.get('status') != 'matched' or not n.get('id') or not n.get('marker')
                or n.get('page') != g['page']+1 or owner(g)
                or not g['lo'] <= ref['lo'] < ref['hi'] <= g['hi']
                or (ref.get('edited_lo'), ref.get('edited_hi')) != (ref['lo'], ref['hi'])
                or not n.get('lo', -1) < n.get('hi', -1)
                or not ref['hi'] <= n.get('insert_after', -1) <= g['hi']):
            return False
        body = list(index.fragments(n['lo'], n['hi']))
        return (bool(body) and all(a['kind'] in {'text', 'math'} and a['page'] == g['page']
                    and a['id'] not in changed and not a.get('recovery_issue')
                    and not a.get('source_panel') and a.get('bbox')
                    and a['bbox'][1] >= max(.75, g['bbox'][3])
                    for a, _, _ in body)
                and not any(r['lo'] < n['hi'] and n['lo'] < r['hi']
                            for r in [*registry, *exclusions]))
    def prose(g):
        return (all(a['kind'] in {'text', 'math'} and a['role'] in {'text', 'paragraph'}
                    and a['block_type'] in {'text', 'paragraph'} and a['id'] not in changed
                    and a['id'] not in figure_members
                    and not a.get('recovery_issue') for a in g['atoms'])
                and not any(r['lo'] < g['hi'] and g['lo'] < r['hi']
                            for r in [*registry, *exclusions])
                and not occupied_by_other(g)
                and all(movable_note(n, g) for n in references(g)))
    mains = [g for g in groups if prose(g)]
    # A continuation can itself have been serialized into two overlapping
    # source boxes on one baseline. Use only independently proven native
    # baseline joins on reviewed pages, with complete adjacent prose groups.
    # Inspect their union once so its first/last lines and column belong to
    # the complete paragraph; never move just the first half around a figure.
    baseline_joins = {(r['left'], r['right']) for r in prose_joins
                      if r.get('method') == 'native_fragmented_prose_continuation'
                      and r.get('boundary') == 'same_source_baseline'}
    combined = []
    for g in mains:
        left = combined[-1] if combined else None
        pair = (left['atoms'][-1]['id'], g['atoms'][0]['id']) if left else None
        if (left and pair in baseline_joins and pages is not None
                and g['page']+1 in pages and left['page'] == g['page']
                and left['hi'] == g['lo'] and not left.get('prose_join_groups')
                and not owner(left) and not owner(g)
                and not references(left) and not references(g)):
            boxes = [left['bbox'], g['bbox']]
            combined[-1] = dict(left, atoms=[*left['atoms'], *g['atoms']], hi=g['hi'],
                bbox=[min(b[0] for b in boxes), min(b[1] for b in boxes),
                      max(b[2] for b in boxes), max(b[3] for b in boxes)],
                prose_join_groups=[left['group'], g['group']], prose_join=list(pair))
        else:
            combined.append(g)
    mains = combined
    decorative = {'header', 'footer', 'page_number'}
    note_ranges = [(n['lo'], n['hi']) for n in notes if n['status'] == 'matched']
    header_ranges = [(r['lo'], r['hi']) for r in exclusions
                     if r.get('reason') == 'source_marginal'
                     and r.get('method') == 'native_repeated_ruled_running_header']
    def obstacle(a, lo, hi, rendered_notes):
        return (a['role'] in decorative or a['kind'] == 'image'
                or a['id'] in figure_members
                or a['id'] in table_members
                or a['kind'] in {'text', 'math'} and a['role'] in {'image_caption', 'chart_caption'}
                or any(x <= lo and hi <= z for x, z in header_ranges)
                or any(x <= lo and hi <= z for x, z in note_ranges)
                or _covered(lo, hi, rendered_notes))
    import pymupdf
    from book_pipeline.structure.run_in_titles import run_in_title_rows
    run_in_boxes = {r['right']: r['source_boxes'][0]
                    for r in run_in_title_rows(index, [*registry, *exclusions], changed)
                    if pages is None or r['page'] in pages}
    result = []
    with pymupdf.open(source) as pdf:
        profiles = {}
        def profile(g):
            if g['group'] in profiles:
                return profiles[g['group']]
            page = pdf[g['page']]
            b = g['bbox']
            clip = pymupdf.Rect(b[0]*page.rect.width, b[1]*page.rect.height,
                                b[2]*page.rect.width, b[3]*page.rect.height) + (-.6, -.6, .6, .6)
            label = run_in_boxes.get(g['atoms'][0]['id'])
            label_box = None
            if label:
                label_box = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                          for n,v in enumerate(label)))
                clip.x0 = min(clip.x0, label_box.x0-.6)
            chars = [dict(c, size=s['size']) for block in page.get_text('rawdict')['blocks']
                     for line in block.get('lines', []) if line.get('dir') == (1., 0.)
                     for s in line['spans'] for c in s['chars'] if c['c'].strip()
                     and clip.contains(pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                                     (c['bbox'][1]+c['bbox'][3])/2))
                     and not (label_box and (label_box+(-.6,-.6,.6,.6)).contains(
                         pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                       (c['bbox'][1]+c['bbox'][3])/2)))]
            if not chars:
                profiles[g['group']] = None
                return None
            size = Counter(round(c['size'], 1) for c in chars).most_common(1)[0][0]
            lines = []
            for c in sorted((c for c in chars if c['size'] >= .85*size),
                            key=lambda c: (c['origin'][1], c['bbox'][0])):
                if not lines or abs(median(x['origin'][1] for x in lines[-1])-c['origin'][1]) > .3*size:
                    lines.append([])
                lines[-1].append(c)
            def row(cs):
                return dict(text=''.join(c['c'] for c in sorted(cs, key=lambda c: c['bbox'][0])),
                            x0=min(c['bbox'][0] for c in cs), x1=max(c['bbox'][2] for c in cs))
            x0, x1 = b[0]*page.rect.width, b[2]*page.rect.width
            if (label_box and len(lines) >= 2
                    and all(abs(row(cs)['x0']-label_box.x0) <= .25*size for cs in lines[1:])):
                x0 = label_box.x0
            if g['page']+1 in reviewed_ocr and len(lines) >= 2:
                # OCR boxes can have a few points of padding. Tighten each
                # edge only within a small font-relative tolerance. The first
                # line still has to align with the observed column; a true
                # paragraph indent remains visible against subsequent lines.
                observed = [row(cs) for cs in lines]
                live_left = min(r['x0'] for r in observed)
                live_right = max(r['x1'] for r in observed)
                if abs(live_left-x0) <= .6*size:
                    x0 = live_left
                if abs(live_right-x1) <= .6*size:
                    x1 = live_right
            hanging_bullet = None
            if (pages is not None and g['page']+1 in pages and len(lines) >= 2
                    and re.match(r'^[•·]\s+', g['atoms'][0]['content'])
                    and lines[0][0]['c'] in {'•', '·'} and len(lines[0]) > 1):
                # The marker is outside a hanging list's text column. Live
                # continuation lines must independently prove that column;
                # translated bullets or a single indented line cannot do so.
                marker, first = lines[0][0], lines[0][1]
                content_left = first['bbox'][0]
                if (abs(marker['bbox'][0]-x0) <= .6*size
                        and 0 <= content_left-marker['bbox'][2] <= 1.5*size
                        and .5*size <= content_left-marker['bbox'][0] <= 2.5*size
                        and all(cs[0]['c'] not in {'•', '·'}
                                and abs(row(cs)['x0']-content_left) <= .3*size
                                for cs in lines[1:])):
                    hanging_bullet = dict(marker=marker['c'], marker_left=marker['bbox'][0],
                                          text_left=content_left)
                    x0 = content_left
            value = dict(first=row(lines[0]), last=row(lines[-1]), size=size,
                         text=' '.join(row(cs)['text'] for cs in lines),
                         x0=x0, x1=x1, width=page.rect.width, line_count=len(lines))
            if hanging_bullet:
                value['hanging_bullet'] = hanging_bullet
            # A numbered item can begin at the physical page bottom with no
            # same-page peer. Its marker is outside the text column too. Keep
            # this provisional until the next consecutive live item proves
            # the list on the continuation page below.
            number = re.match(r'^\s*(\d{1,3})([.)])\s+', g['atoms'][0]['content'])
            native = re.match(r'^(\d{1,3}[.)])', value['first']['text'])
            if (pages is not None and number and native and len(lines) >= 2
                    and native[1] == number[1]+number[2]):
                first_line = sorted(lines[0], key=lambda c:c['bbox'][0])
                marker = first_line[:len(native[1])]
                body = first_line[len(native[1]):]
                if (body and abs(marker[0]['bbox'][0]-x0) <= .6*size
                        and 0 <= body[0]['bbox'][0]-marker[-1]['bbox'][2] <= 1.5*size
                        and .5*size <= body[0]['bbox'][0]-marker[0]['bbox'][0] <= 3*size
                        and all(abs(row(cs)['x0']-body[0]['bbox'][0]) <= .3*size
                                for cs in lines[1:])):
                    value['hanging_number'] = dict(label=native[1], number=int(number[1]),
                        marker_left=marker[0]['bbox'][0], text_left=body[0]['bbox'][0])
                    value['x0'] = body[0]['bbox'][0]
            # Retain word boundaries for the narrowly reviewed capitalized
            # name case below. Compact glyph text cannot distinguish an
            # article from the suffix of an ordinary word.
            words = page.get_text('words', clip=clip, sort=True)
            for key, line in [('first_words', lines[0]), ('last_words', lines[-1])]:
                top = min(c['bbox'][1] for c in line)
                value[key] = ' '.join(w[4] for w in words if abs(w[1]-top) <= .5*size)
            profiles[g['group']] = value
            return value
        group_order = {g['group']: n for n, g in enumerate(groups)}
        list_proofs = {}
        def following_bullets(right, b):
            """Prove a short list using native bullets, spacing and ownership."""
            if pages is None or not b['last']['text'].endswith(':'):
                return None
            items = []
            previous = right
            for item in groups[group_order[right['group']]+1:]:
                if (item['page'] != right['page'] or item['lo'] != previous['hi']
                        or not prose(item)):
                    break
                ink = profile(item)
                if not ink or not re.match(r'^[•·]', ink['first']['text']):
                    break
                if (len(items) >= 6 or not .9 <= ink['size']/b['size'] <= 1.1
                        or not .5*b['size'] <= ink['first']['x0']-b['x0'] <= 3*b['size']
                        or items and abs(ink['first']['x0']-items[0][1]['first']['x0']) > .3*b['size']
                        or not 0 <= item['bbox'][1]-previous['bbox'][3] <= .08
                        or item['bbox'][3]-right['bbox'][3] > .22):
                    return None
                items.append((item, ink))
                previous = item
            if len(items) < 2:
                return None
            return dict(range=[items[0][0]['lo'], items[-1][0]['hi']],
                        groups=[g['group'] for g, _ in items])

        def matching_column(a, b, left, right):
            bullets = following_bullets(right, b)
            if bullets:
                list_proofs[right['group']] = bullets
            width = a['x1']-a['x0']
            if .97 <= (b['x1']-b['x0'])/width <= 1.03:
                return True
            # A paragraph may begin with just one indented line at the page
            # bottom. Its box measures that line, not the full body column.
            # Require independent multiline prose on the same page to prove
            # both the missing indent and the continuation's column width.
            if a['line_count'] == 1:
                for other in mains:
                    if other['page'] != left['page'] or other['group'] == left['group']:
                        continue
                    c = profile(other)
                    if (c and c['line_count'] >= 2 and .9 <= c['size']/a['size'] <= 1.1
                            and .5*a['size'] <= a['first']['x0']-c['x0'] <= 2.5*a['size']
                            and abs(a['x1']-c['x1']) <= .4*a['size']
                            and .97 <= (b['x1']-b['x0'])/(c['x1']-c['x0']) <= 1.03):
                        return True
            # A one-line continuation has no filled line from which to
            # measure its column. A reviewed terminal sentence can be short
            # too, after a page of figures. Require another multiline native
            # paragraph on that page to prove the column. A display or a
            # short sentence alone is insufficient evidence.
            next_n = index.ids[right['atoms'][-1]['id']]+1
            terminal = pages is not None and bool(re.search(r'[.!?][\"\u201d\u2019)]*$', b['last']['text']))
            display_intro = (b['last']['text'].endswith((':', '：'))
                and next_n < len(index.atoms)
                and index.atoms[next_n]['page'] == right['page']
                and index.atoms[next_n]['kind'] == 'display_math'
                and index.atoms[next_n]['role'] == 'equation')
            if (b['line_count'] != 1 or not (terminal or display_intro or bullets)
                    or b['x1']-b['x0'] > 1.03*width):
                return False
            for other in mains:
                if other['page'] != right['page'] or other['group'] == right['group']:
                    continue
                c = profile(other)
                if (c and c['line_count'] >= 2 and .9 <= c['size']/b['size'] <= 1.1
                        and abs(c['x0']-b['first']['x0']) <= .4*b['size']
                        and .97 <= (c['x1']-c['x0'])/width <= 1.03
                        and abs(c['last']['x1']-c['x1']) <= 1.2*c['size']):
                    return True
            return False
        for left, right in zip(mains, mains[1:]):
            left_owner, right_owner = owner(left), owner(right)
            if left_owner and left_owner.get('following_range'):
                continue  # A display after the prefix still interrupts prose.
            carried_notes = references(right)
            if carried_notes and left_owner:
                continue  # Page insertions must stay outside captured note boxes.
            # A later paragraph's already-owned margin note can be serialized
            # before the page's first body line. Its renderer keeps it with
            # that later owner; it must not block an unrelated page join.
            rendered_notes = [bounds for r in known_note_rows
                              if r['lo'] <= left['lo'] or (
                                  r.get('main_range') and r['main_range'][0] >= right['hi']
                                  and r.get('page') == right['page']+1)
                              for bounds in r.get('note_ranges', [])]
            if right_owner:
                # Carry an independently owned margin note with its paragraph.
                # Two different owner boxes, displays and ambiguous ownership
                # still abstain. Never move assets or page footnotes as notes.
                if left_owner or any(
                        a['kind'] not in {'text', 'math'} or a['page'] != right['page']
                        or a['id'] in changed or a.get('source_panel') or a.get('recovery_issue')
                        or any(r['lo'] < z and x < r['hi'] for r in [*registry, *exclusions])
                        for x,z in right_owner['note_ranges'] for a,_,_ in index.fragments(x,z)):
                    continue
                rendered_notes.extend(right_owner['note_ranges'])
            if (pages is not None and not set(range(left['page']+1, right['page']+2)) <= set(pages)):
                continue
            # Reviewed figure pages can leave their first body line below
            # the usual upper-page cutoff. The obstacle and native-line
            # checks below still require figures/captions only before it;
            # ordinary page joins keep their independent .3 cutoff.
            right_top_limit = .85 if pages is not None else .65
            distance = right['page']-left['page']
            if (distance < 1 or (pages is None and distance > 2)
                    or left['bbox'][3] < .75 or right['bbox'][1] > right_top_limit
                    or right['hi']-right['lo'] > 2400):
                continue
            between = [(a, index.prefix[n], index.prefix[n+1])
                       for n in range(index.ids[left['atoms'][-1]['id']]+1,
                                      index.ids[right['atoms'][0]['id']])
                       for a in [index.atoms[n]]]
            figures = [a['id'] for a, _, _ in between
                       if a['kind'] == 'image' or a['id'] in table_figures]
            # A reviewed sentence may resume after several full illustration
            # pages. Every intervening page must independently contain a
            # figure; the obstacle checks still reject prose, headings and
            # unknown notes. An empty or missing page cannot prove continuity.
            if distance > 2 and not set(range(left['page']+1, right['page'])) <= {
                    a['page'] for a, _, _ in between
                    if a['kind'] == 'image' or a['id'] in table_figures}:
                continue
            # With no figure to bypass, only an ordinary consecutive page
            # boundary is eligible. Body text, headings and unmatched notes
            # still block the join, and live glyphs below prove continuity.
            if ((not figures and (right['page'] != left['page']+1 or right['bbox'][1] > .3))
                    # Captions keep their own source position and renderer.
                    # An editorial text correction there does not change the
                    # live paragraph boundary or move any corrected content.
                    # Edits to prose, assets and other obstacles still abstain.
                    or any(not obstacle(a, lo, hi, rendered_notes)
                           or (a['id'] in changed and not (a['kind'] in {'text', 'math'}
                               and a['role'] in {'image_caption', 'chart_caption'}))
                           or a.get('source_panel') or a.get('recovery_issue') for a, lo, hi in between)
                    or not set(range(left['page'], right['page']+1)) <= {a['page'] for a in index.atoms}
                    or any(r['lo'] < right['hi'] and left['lo'] < r['hi']
                           and r.get('kind') != 'figure' for r in registry)
                    or any(r['lo'] < right['hi'] and left['lo'] < r['hi']
                           and r.get('reason') != 'source_marginal' for r in exclusions)):
                continue
            a, b = profile(left), profile(right)
            if a and a.get('hanging_number'):
                # Require the immediately following prose item to be the next
                # number, on the continuation page, in the same live column.
                pos = mains.index(right)+1
                peer = mains[pos] if pos < len(mains) else None
                c = profile(peer) if peer else None
                if (not b or not peer or peer['page'] != right['page']
                        or not c or not c.get('hanging_number')
                        or c['hanging_number']['number'] != a['hanging_number']['number']+1
                        or not .9 <= c['size']/b['size'] <= 1.1
                        or abs(c['x0']-b['x0']) > .4*b['size']
                        or abs(c['x1']-b['x1']) > .5*b['size']
                        or any(atom['role'] not in decorative
                               for atom, _, _ in index.fragments(right['hi'], peer['lo']))
                        or c['hanging_number']['label'][-1] != a['hanging_number']['label'][-1]):
                    continue
            # A bibliography year can begin a physical page inside an open
            # author/date citation. Require reviewed scope and live source
            # parentheses; a leading number or translated punctuation alone
            # must never turn a list into continuation prose.
            citation_year = (pages is not None and a and b
                and re.search(r'\([^()]*$', a['text'])
                and re.match(r'^\d{4}[a-z]?[);]', b['first']['text']))
            # An unfinished article can be followed by a named method, then
            # a relative clause. A live unindented continuation and the same
            # column/font/filled-line tests remain mandatory. Never use the
            # translated wording to authorize an uppercase paragraph join.
            named_relative = (pages is not None and a and b
                and re.search(r'\b(?:a|an|the)\s*$', a['last_words'])
                and re.match(r'^[A-Z][a-z]+(?:\s+[A-Za-z][A-Za-z0-9-]*){0,3},\s+which\b',
                             b['first_words']))
            # An author/date list may cross the physical page after its final
            # conjunction. Require citations on both sides in the live PDF;
            # a capitalized sentence after an ordinary "and" is insufficient.
            author_list = (pages is not None and a and b
                and re.search(r'\(\d{4}[a-z]?\)\s+and\s*$', a['last_words'])
                and re.match(r"^[A-Z][A-Za-z’'-]+\s+et\s+al\.\s*\(\d{4}[a-z]?\)",
                             b['first_words']))
            if (not a or not b or not .9 <= b['size']/a['size'] <= 1.1
                    or (right_owner and right_owner.get('following_range')
                        and not b['last']['text'].endswith(':'))
                    or a['x1']-a['x0'] < .3*a['width']
                    or not matching_column(a, b, left, right)
                    or ((right['page']-left['page']) % 2 == 0
                        and abs(b['x0']/b['width']-a['x0']/a['width'])*b['width'] > .5*b['size'])
                    or abs(a['last']['x1']-a['x1']) > 1.2*a['size']
                    or abs(b['first']['x0']-b['x0']) > .4*b['size']
                    or re.search(r'[.!?。！？:：;；][\"\'”’）)]*$', a['last']['text'])
                    # A source word split is safe only for a translated
                    # paragraph whose text was reviewed together. Retain the
                    # source spelling in English rather than joining dif- ference.
                    or (re.search(r'[-\u00ad]$', a['last']['text'])
                        and (index.source.get('translation', {}).get('target_language') != 'zh'
                             or not re.search(r'[A-Za-z]{2,}[-\u00ad]$', a['last']['text'])))
                    # A source sentence can resume with a parenthesized
                    # reference after a figure-only page. Require a lowercase
                    # word inside it; numbered/lettered lists and math stay out.
                    or not (citation_year or named_relative or author_list
                            or re.match(r'(?:[a-z]|\([a-z]{2,})', b['first']['text']))
                    or re.match(r'[a-z][.)]', b['first']['text'])):
                continue
            result.append(dict(method=('native_sentence_across_figures' if figures else
                                       'native_sentence_across_pages'),
                left=left['atoms'][-1]['id'], right=right['atoms'][0]['id'],
                insert_after=left['hi'], moved_range=[right['lo'], right['hi']],
                source_pages=[left['page']+1, right['page']+1],
                source_boxes=[left['bbox'], right['bbox']],
                source_boundary=[a['last']['text'], b['first']['text']],
                continuation_last_line=b['last']['text'],
                continuation_line_count=b['line_count'],
                **({'continuation_prose_groups':right['prose_join_groups'],
                    'continuation_prose_join':right['prose_join']}
                   if right.get('prose_join_groups') else {}),
                figures=figures,
                **({'source_hanging_bullet':a['hanging_bullet']}
                   if a.get('hanging_bullet') else {}),
                **({'source_hanging_number':dict(a['hanging_number'],
                       next_atom=peer['atoms'][-1]['id'], next_label=c['hanging_number']['label'])}
                   if a.get('hanging_number') else {}),
                **({'following_list_range':list_proofs[right['group']]['range'],
                    'following_list_groups':list_proofs[right['group']]['groups']}
                   if right['group'] in list_proofs else {}),
                **({'side_note_owner_range':left_owner['main_range']}
                                  if left_owner else {}),
                **({'moved_footnote_ids':[n['id'] for n in carried_notes]}
                   if carried_notes else {}),
                **({'continuation_note_owner_range':right_owner['main_range'],
                    'prefix_range':[left['lo'],left['hi']]}
                   if right_owner else {})))
    return result
