"""Identify split run-in labels using live PDF glyphs, independent of translation."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from unicodedata import east_asian_width
import re

from .headings import group_blocks, parse_number, span_for, valid_box


_MATH_STAR = r'(?:\{\})?\^(?:\{\s*(?:\\(?:ast|star)|[*∗])\s*\}|\\(?:ast|star)|[*∗])'


def _numbered_label(text):
    """A named item number, rather than a section number or a prose sentence."""
    text = re.sub(_MATH_STAR+r'\s*$', '*', text)
    match = re.fullmatch(r'\s*[^\W\d_][^\d:：.!?。！？]{0,35}?\s*(\d+(?:[.．]\d+)+)\s*([*∗])?\s*', text)
    return (match[1].replace('．', '.'), bool(match[2])) if match else None


def _split_math_number_label(atoms):
    """Read a pure item number serialized as math after its prose name.

    This only locates an emphasis boundary. Live bold source glyphs must
    still prove the complete number and difficulty star below.
    """
    if (len(atoms) < 3 or atoms[1]['kind'] != 'math'
            or not re.fullmatch(r'\s*[^\W\d_][^\d:：.!?。！？]{0,35}?\s*', atoms[0]['content'])):
        return None
    number = re.sub(r'\s+', '', atoms[1]['content'])
    # Accept a single whole-number font wrapper, optionally including the
    # star. Do not flatten arbitrary TeX or a genuine mathematical expression.
    item = r'\d+(?:[.．]\d+)+'
    wrapped = re.fullmatch(r'\\(?:mathbf|mathrm|textbf|text)\{('+item+
                          '('+_MATH_STAR+r')?)\}('+_MATH_STAR+r')?', number)
    if wrapped:
        number = wrapped[1]+(wrapped[3] or '')
    if not re.fullmatch(item+'('+_MATH_STAR+r')?', number):
        return None
    return _numbered_label(atoms[0]['content']+number)


def numbered_prose_label_spans(index, reviewed_pages=(), barriers=(), changed=()):
    """Recover label emphasis in reviewed prose, with matching live bold ink.

    The label may share an atom with its body or end in a separate math star.
    This changes emphasis only; it never creates headings or joins paragraphs.
    """
    return _numbered_label_spans(index, reviewed_pages, barriers, changed)


def _numbered_label_spans(index, reviewed_pages=(), barriers=(), changed=(), *, titles=False):
    source = index.source.get('source_pdf')
    if not (reviewed_pages or titles) or not source or not Path(source).is_file():
        return []
    candidates = defaultdict(list)
    blocks = group_blocks(index)
    following_blocks = {b['group']:z for b,z in zip(blocks,blocks[1:])} if titles else {}
    for block in blocks:
        b = block['bbox']
        eligible = (block['type']=='paragraph_title' if titles else
                    block['page'] in reviewed_pages and block['type'] in {'text', 'paragraph'})
        if (not eligible
                or not valid_box(b) or not .2 <= b[2]-b[0] <= .85 or b[3]-b[1] > .18):
            continue
        lo, hi = index.span(span_for(index, block))
        atoms = [index.atoms[n] for n in block['indices']]
        if (any(a['id'] in changed or a.get('source_panel') or a.get('recovery_issue')
                or a['kind'] not in {'text', 'math'} for a in atoms)
                or any(r['lo'] < hi and lo < r['hi'] for r in barriers)
                or atoms[0]['kind'] != 'text'):
            continue
        match = re.match(r'\s*[^\W\d_][^\d:：.!?。！？]{0,35}?\s*\d+(?:[.．]\d+)+(?!\d)\s*[*∗]?', atoms[0]['content'])
        split_label = _split_math_number_label(atoms) if not match else None
        if not match and not split_label:
            continue
        mid = lo+match.end() if match else index.prefix[block['indices'][1]+1]
        if (mid == index.prefix[block['indices'][0]+1] and len(atoms)>1
                and atoms[1]['kind']=='math'
                and re.fullmatch('(?:'+_MATH_STAR+r'|[*∗])',atoms[1]['content'].strip())):
            mid += atoms[1]['length']
        label = split_label or _numbered_label(index.text(lo,mid))
        # A translated introduction can be only a few characters long. Live
        # regular source ink below proves a body, independently of its length.
        if not label or not index.text(mid,hi).strip():
            continue
        candidates[block['page']-1].append((block,lo,mid,hi,label))
    if not candidates:
        return []
    import pymupdf
    rows=[]
    with pymupdf.open(source) as pdf:
        for number, blocks in candidates.items():
            if not 0 <= number < len(pdf):
                continue
            page=pdf[number]
            glyphs=[dict(c,size=s['size'],bold=bool(s['flags']&16))
                for b in page.get_text('rawdict')['blocks'] for line in b.get('lines',[])
                if line.get('dir')==(1.,0.) for s in line['spans']
                for c in s['chars'] if c['c'].strip()]
            for block,lo,mid,hi,label in blocks:
                box=pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                    for k,v in enumerate(block['bbox'])))+(-.6,-.6,.6,.6)
                owned=[g for g in glyphs if box.contains(pymupdf.Point(
                    (g['bbox'][0]+g['bbox'][2])/2,(g['bbox'][1]+g['bbox'][3])/2))]
                normal=[g for g in owned if g['c'] not in '*∗']
                if not normal:
                    continue
                # Inline operators can have raised origins even at full body
                # size. Anchor the baseline in the leftmost full-size bold
                # label ink; neither later operators nor their limits own it.
                body_size=Counter(round(g['size'],1) for g in normal).most_common(1)[0][0]
                base_bold=[g for g in normal if g['bold'] and g['size']>=.85*body_size]
                if not base_bold:
                    continue
                left=min(g['bbox'][0] for g in base_bold)
                baseline=min(g['origin'][1] for g in base_bold
                    if g['bbox'][0]<=left+.2*body_size)
                first=sorted((g for g in owned if abs(g['origin'][1]-baseline)<2),key=lambda g:g['bbox'][0])
                prefix=[]
                for g in first:
                    if not g['bold']:
                        break
                    prefix.append(g)
                if not prefix:
                    continue
                size=median(g['size'] for g in prefix)
                # Superscript stars have their own baseline and often a math
                # font; require their ink directly after the numbered label.
                stars=[g for g in owned if g['c'] in '*∗'
                    and -.2*size <= g['bbox'][0]-prefix[-1]['bbox'][2] <= .8*size
                    and 0 <= baseline-g['origin'][1] <= .7*size]
                source_label=''.join(g['c'] for g in prefix)
                if stars and not source_label.endswith(('*','∗')):
                    source_label+='*'
                if _numbered_label(source_label)!=label:
                    continue
                edge=max(g['bbox'][2] for g in [*prefix,*stars])
                tail=[g for g in first if g['bbox'][0]>=edge-.1]
                if (sum(not g['bold'] and .85<=g['size']/size<=1.15 for g in tail)<4
                        or min((g['bbox'][0] for g in tail),default=box.x1)-edge>2.5*size):
                    continue
                row = dict(method='native_numbered_prose_label',group=block['group'],
                    page=number+1,lo=lo,mid=mid,hi=hi,source_label=source_label)
                # Translation can flatten a difficulty superscript into the
                # label's text atom. Restore it only from one reduced, raised
                # native glyph immediately after the matching item number.
                if (len(stars) == 1 and .2*size <= baseline-stars[0]['origin'][1] <= .7*size
                        and stars[0]['size'] <= .85*size):
                    parts = list(index.fragments(lo, mid))
                    atom, start, end = parts[-1]
                    match = re.search(r'[*∗]\s*$', atom['content'][start:end])
                    if atom['kind'] == 'text' and match:
                        row['raised_text_star'] = dict(atom=atom['id'],
                            start=start+match.start(), end=start+match.start()+1)
                    elif atom['kind'] == 'math' and atom['content'].strip() in {'*','∗'}:
                        row['raised_math_star'] = atom['id']
                # A bare math asterisk is not a superscript without reduced,
                # raised source ink. Never change baseline multiplication.
                parts = list(index.fragments(lo, mid))
                last = parts[-1][0]
                if (last['kind'] == 'math' and last['content'].strip() in {'*','∗'}
                        and 'raised_math_star' not in row):
                    continue
                row.update(_native_run_in_continuation(index,block,following_blocks.get(block['group']),
                    owned,glyphs,page,size,barriers,changed))
                rows.append(row)
    return rows


def _native_run_in_continuation(index, block, following, owned, glyphs, page, size, barriers, changed):
    """Join an OCR first-line title to its native, unindented continuation."""
    b, c = block['bbox'], following['bbox'] if following else None
    if not (following and following['type'] in {'text','paragraph'}
            and following['page']==block['page'] and valid_box(c)
            and 0 <= c[1]-b[3] <= .015
            and abs(c[0]-b[0]) <= .005 and c[2] <= b[2]+.015
            and not re.search(r'[.!?。！？:：;；]["\'”’）)]*$',block['text'].rstrip())
            and index.prefix[block['indices'][-1]+1] == index.prefix[following['indices'][0]]):
        return {}
    normal = [g for g in owned if g['size'] >= .85*size]
    last_y = max((g['origin'][1] for g in normal),default=0)
    last_line = [g for g in normal if abs(g['origin'][1]-last_y) <= .2*size]
    box = _source_rect(c,page)+(-.6,-.6,.6,.6)
    next_glyphs = [g for g in glyphs if box.contains(((g['bbox'][0]+g['bbox'][2])/2,
                                                    (g['bbox'][1]+g['bbox'][3])/2))
                   and .85*size <= g['size'] <= 1.15*size]
    first_y = min((g['origin'][1] for g in next_glyphs),default=0)
    first_line = [g for g in next_glyphs if abs(g['origin'][1]-first_y) <= .2*size]
    # A short final line need not reach the preceding full line's right edge.
    # Prove its sentence continuation from ordinary lowercase ink and terminal
    # punctuation, rather than joining an independent short paragraph.
    if c[2] < b[2]-.015:
        ordered = sorted(first_line, key=lambda g:g['bbox'][0])
        if (len(ordered) != len(next_glyphs) or not ordered
                or not re.fullmatch('[a-z]', ordered[0]['c'])
                or ordered[-1]['c'] not in '.!?。！？'):
            return {}
    if (len(first_line) < 3 or not last_line
            or any(g['bold'] for g in first_line)
            or not .8*size <= first_y-last_y <= 1.8*size
            or abs(min(g['bbox'][0] for g in first_line)-b[0]*page.rect.width) > .5*size
            or max(g['bbox'][2] for g in last_line) < b[2]*page.rect.width-2*size
            or any(index.atoms[n]['kind'] not in {'text','math'}
                   or index.atoms[n]['id'] in changed or index.atoms[n].get('source_panel')
                   or index.atoms[n].get('recovery_issue') for n in following['indices'])
            or any(r['lo'] < index.prefix[following['indices'][-1]+1]
                   and index.prefix[block['indices'][0]] < r['hi'] for r in barriers)):
        return {}
    return dict(left=index.atoms[block['indices'][-1]]['id'],
                right=index.atoms[following['indices'][0]]['id'])


def _source_rect(box, page):
    import pymupdf
    return pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                          for k,v in enumerate(box)))


def run_in_title_rows(index, barriers=(), changed=(), *, reviewed_prose_pages=()):
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    candidates = defaultdict(list)
    blocks = group_blocks(index)
    for title, body in zip(blocks, blocks[1:]):
        b, c = title['bbox'], body['bbox']
        numbered = _numbered_label(title['text'])
        reviewed_prefix = (title['type'] in {'text', 'paragraph'}
                           and title['page'] in reviewed_prose_pages)
        if (not (title['type'] == 'paragraph_title' or reviewed_prefix)
                or body['type'] not in {'text', 'paragraph'}
                or title['page'] != body['page']
                or not (numbered or title['text'].rstrip().endswith((':', '：')))
                or (not numbered and parse_number(title['text'])['kind'])
                or re.match(r'\s*(?:Chapter\s+\d|Appendix\s+[A-Z]|\d+(?:[.．]\d+)*)\b', title['text'], re.I)
                or not 2 <= len(title['text'].strip()) <= 80
                or not valid_box(b) or not valid_box(c)
                or b[2]-b[0] > (.85 if numbered else .55) or b[3]-b[1] > .04
                or (abs(b[1]-c[1]) > .015 and not
                    (numbered and b[2]-b[0] > .35 and -.005 <= c[1]-b[3] <= .015))):
            continue
        lo, mid = index.span(span_for(index, title))
        body_lo, hi = index.span(span_for(index, body))
        atoms = [index.atoms[n] for n in title['indices']+body['indices']]
        if (mid != body_lo or any(a['id'] in changed or a.get('source_panel')
                or a.get('recovery_issue') or a['kind'] not in {'text', 'math'} for a in atoms)
                or any(r['lo'] < hi and lo < r['hi'] for r in barriers)):
            continue
        candidates[title['page']-1].append((title, body, lo, mid, hi, numbered))
    if not candidates:
        return []
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, pairs in candidates.items():
            if not 0 <= number < len(pdf):
                continue
            page = pdf[number]
            glyphs = [dict(c, size=s['size'], bold=bool(s['flags'] & 16), font=s['font'])
                for b in page.get_text('rawdict')['blocks'] for line in b.get('lines', [])
                if line.get('dir') == (1., 0.) for s in line['spans']
                for c in s['chars'] if c['c'].strip()]
            def rect(box):
                return pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                                      for n,v in enumerate(box)))
            def center(char):
                return pymupdf.Point((char['bbox'][0]+char['bbox'][2])/2,
                                     (char['bbox'][1]+char['bbox'][3])/2)
            for title, body, lo, mid, hi, numbered in pairs:
                b, c = rect(title['bbox']), rect(body['bbox'])
                title_box, body_box = b+(-.6,-.6,.6,.6), c+(-.6,-.6,.6,.6)
                owned = [g for g in glyphs if title_box.contains(center(g))]
                label = owned
                # A reviewed label may retain the OCR rectangle of the first
                # two prose lines. Recover only its leading bold glyphs, then
                # independently require ordinary prose on that same baseline.
                if owned:
                    size = median(g['size'] for g in owned)
                    baseline = min(g['origin'][1] for g in owned if g['size'] >= .85*size)
                    first = sorted((g for g in owned if abs(g['origin'][1]-baseline) <= .2*size),
                                   key=lambda g:g['bbox'][0])
                    label = []
                    for g in first:
                        if not g['bold']:
                            break
                        label.append(g)
                        if not numbered and g['c'] in ':：':
                            break
                    if numbered and label:
                        right = label[-1]['bbox'][2]
                        label += [g for g in owned if g['c'] in '*∗'
                                  and right-.2 <= g['bbox'][0] <= right+.8*size
                                  and baseline-.8*size <= g['origin'][1] <= baseline+.2*size]
                base = [g for g in label if not (numbered and g['c'] in '*∗')]
                if not base or not all(g['bold'] for g in base):
                    continue
                size = median(g['size'] for g in base)
                baseline = median(g['origin'][1] for g in base)
                label = sorted(label, key=lambda g:g['bbox'][0])
                source_label = ''.join(g['c'] for g in label)
                if (max(abs(g['origin'][1]-baseline) for g in base) > .2*size
                        or (numbered and _numbered_label(source_label) != numbered)
                        or (not numbered and not source_label.endswith((':','：')))
                        or any(not (.45 <= g['size']/size <= 1.05
                                    and baseline-.8*size <= g['origin'][1] <= baseline+.2*size)
                               for g in label if g not in base)):
                    continue
                # OCR may serialize the body's whole paragraph rectangle,
                # including the separately owned label on its first line.
                normal = [g for g in glyphs if (body_box.contains(center(g))
                                              or title_box.contains(center(g)))
                    and g not in label
                    and abs(g['origin'][1]-baseline) <= .2*size
                    and g['bbox'][0] >= max(x['bbox'][2] for x in label)-.2]
                # A numbered exercise may start with inline mathematics. Its
                # sub/superscripts do not turn ordinary prose into a heading;
                # still require several full-sized, unbold body glyphs.
                has_math = any(index.atoms[n]['kind']=='math' for n in body['indices'])
                def math_bold(g):
                    return numbered and has_math and re.fullmatch(
                        r'(?:[A-Z]{6}\+)?CM(?:BX|MIB)\d+', g['font'])
                if (sum(g['size'] >= .85*size and not g['bold'] for g in normal) < 3
                        or any((g['bold'] and not math_bold(g))
                               or not (.45 if numbered else .85) <= g['size']/size <= 1.15 for g in normal)
                        or not 0 <= min(g['bbox'][0] for g in normal)-max(g['bbox'][2] for g in label) <= 2*size):
                    continue
                rows.append(dict(method='source_glyph_run_in_title', page=number+1,
                    group=title['group'], lo=lo, mid=mid, hi=hi,
                    left=index.atoms[title['indices'][-1]]['id'],
                    right=index.atoms[body['indices'][0]]['id'],
                    source_boxes=[title['bbox'], body['bbox']]))
    return rows


def mixed_run_in_title_spans(index, barriers=(), changed=(), *, reviewed_prose_pages=()):
    """Keep prose out of headings when native glyphs prove a bold run-in label.

    Translation may share a text atom between label and body. Split at its
    first colon or a number-bound label proven by the original bold glyphs,
    never inside inline mathematics or across source groups.
    Reviewed prose can retain the same native prefix emphasis without being
    promoted to a heading; ordinary unreviewed prose remains untouched.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    numbered = [dict(r, method='native_mixed_run_in_label') for r in
                _numbered_label_spans(index, barriers=barriers, changed=changed, titles=True)]
    candidates = defaultdict(list)
    blocks = group_blocks(index)
    following_blocks = {b['group']:z for b,z in zip(blocks,blocks[1:])}
    for block in blocks:
        box = block['bbox']
        if (not (block['type'] == 'paragraph_title' or block['type'] in {'text','paragraph'}
                 and block['page'] in reviewed_prose_pages) or parse_number(block['text'])['kind']
                or not valid_box(box) or not .2 <= box[2]-box[0] <= .85
                or box[3]-box[1] > .18):
            continue
        lo, hi = index.span(span_for(index, block))
        if any(r['lo'] < hi and lo < r['hi'] for r in barriers):
            continue
        first_atom = index.atoms[block['indices'][0]]
        bullet = (re.match(r'^[ \t]*([•◦▪‣])[ \t]+', first_atom['content'])
                  if first_atom['kind'] == 'text' else None)
        # A list marker is ordinary ink before the bold label. Recover only
        # reviewed, explicit bullets, and leave their marker to list layout.
        if bullet and block['page'] not in reviewed_prose_pages:
            continue
        mid = None
        for n in block['indices']:
            atom = index.atoms[n]
            if (atom['id'] in changed or atom.get('source_panel') or atom.get('recovery_issue')
                    or atom['kind'] not in {'text', 'math'}):
                mid = None; break
            if mid is None:
                if atom['kind'] != 'text':
                    break
                match = re.search('[:：]', atom['content'])
                if match:
                    mid = index.prefix[n]+match.end()
        # A translated CJK sentence can occupy the same line with far fewer
        # characters. Use its display width for this preliminary guard; the
        # live source must still prove a bold label and ordinary body glyphs.
        body_width = sum(2 if east_asian_width(c) in {'W', 'F'} else 1
                         for c in index.text(mid, hi)) if mid is not None else 0
        if mid is None or not 3 <= mid-lo <= 110 or body_width < 12:
            continue
        candidates[block['page']-1].append((block, lo, mid, hi, bullet))
    if not candidates:
        return numbered
    import pymupdf
    rows = numbered
    with pymupdf.open(source) as pdf:
        for number, blocks in candidates.items():
            if not 0 <= number < len(pdf):
                continue
            page = pdf[number]
            glyphs = [dict(c, size=s['size'], bold=bool(s['flags'] & 16))
                for b in page.get_text('rawdict')['blocks'] for line in b.get('lines', [])
                if line.get('dir') == (1., 0.) for s in line['spans']
                for c in s['chars'] if c['c'].strip()]
            for block, lo, mid, hi, bullet in blocks:
                box = pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                                     for k,v in enumerate(block['bbox'])))+(-.6,-.6,.6,.6)
                owned = [g for g in glyphs if box.contains(pymupdf.Point(
                    (g['bbox'][0]+g['bbox'][2])/2, (g['bbox'][1]+g['bbox'][3])/2))]
                if not owned:
                    continue
                baseline = min(g['origin'][1] for g in owned)
                first = sorted((g for g in owned if abs(g['origin'][1]-baseline) < 2),
                               key=lambda g:g['bbox'][0])
                label_lo = lo
                if bullet:
                    if (len(first) < 2 or first[0]['c'] != bullet[1]
                            or first[1]['bbox'][0]-first[0]['bbox'][2] > 2.5*first[1]['size']):
                        continue
                    first = first[1:]
                    label_lo += bullet.end()
                prefix = []
                for g in first:
                    if not g['bold']:
                        break
                    prefix.append(g)
                    if g['c'] in ':：':
                        break
                if not prefix or prefix[-1]['c'] not in ':：' or len(prefix) < 3:
                    continue
                size = median(g['size'] for g in prefix)
                tail = [g for g in first if g['bbox'][0] >= prefix[-1]['bbox'][2]-.1
                        and abs(g['origin'][1]-prefix[0]['origin'][1]) <= .2*size]
                if (len(tail) < 4 or sum(not g['bold'] for g in tail) < 4
                        or min(g['bbox'][0] for g in tail)-prefix[-1]['bbox'][2] > 2.5*size):
                    continue
                row = dict(method='native_mixed_run_in_label', group=block['group'],
                    page=number+1, lo=label_lo, mid=mid, hi=hi,
                    source_label=''.join(g['c'] for g in prefix), source_bbox=block['bbox'])
                following = following_blocks.get(block['group'])
                b, c = block['bbox'], following['bbox'] if following else None
                next_glyphs = []
                if valid_box(c):
                    next_box = pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                                             for k,v in enumerate(c)))+(-.6,-.6,.6,.6)
                    next_glyphs = [g for g in glyphs if next_box.contains(pymupdf.Point(
                        (g['bbox'][0]+g['bbox'][2])/2,(g['bbox'][1]+g['bbox'][3])/2))]
                normal = [g for g in owned if g['size'] >= .85*size]
                last_y = max((g['origin'][1] for g in normal),default=0)
                last_line = [g for g in normal if abs(g['origin'][1]-last_y) <= .2*size]
                if (not bullet and following and following['type'] in {'text','paragraph'}
                        and following['page']==block['page'] and valid_box(c)
                        and len(next_glyphs)>=3 and last_line
                        and max(g['bbox'][2] for g in last_line) >= b[2]*page.rect.width-2*size
                        and not re.search(r'[.!?。！？:：;；]["\'”’）)]*$',block['text'].rstrip())
                        and -.01 <= c[1]-b[3] <= .015
                        and abs(c[0]-b[0]) <= .005 and abs(c[2]-b[2]) <= .015
                        and all(index.atoms[n]['kind'] in {'text','math'}
                                and index.atoms[n]['id'] not in changed
                                and not index.atoms[n].get('source_panel')
                                and not index.atoms[n].get('recovery_issue') for n in following['indices'])
                        and not any(r['lo'] < index.prefix[following['indices'][-1]+1]
                                    and lo < r['hi'] for r in barriers)):
                    # Rounded OCR boxes can overlap despite disjoint native
                    # lines. Prove the continuation from the live baselines;
                    # a new paragraph, repeated first line or indented body
                    # must not be joined merely because its boxes are close.
                    next_normal = [g for g in next_glyphs if g['size'] >= .85*size]
                    first_y = min((g['origin'][1] for g in next_normal), default=0)
                    first_line = [g for g in next_normal
                                  if abs(g['origin'][1]-first_y) <= .2*size]
                    if (c[1] >= b[3] or
                            len(first_line) >= 3 and not any(g['bold'] for g in first_line)
                            and .8*size <= first_y-last_y <= 1.8*size
                            and abs(min(g['bbox'][0] for g in first_line)
                                    -b[0]*page.rect.width) <= .5*size):
                        row.update(left=index.atoms[block['indices'][-1]]['id'],
                                   right=index.atoms[following['indices'][0]]['id'])
                rows.append(row)
    return rows
