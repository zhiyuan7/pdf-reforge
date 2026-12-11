"""Recover text-only marginal crops from independent live PDF evidence."""
from copy import deepcopy
from statistics import median
import re


def recover_native_margin_images(page, blocks):
    """Return new blocks; preserve crops as evidence, never transcribe figures.

    Only uniformly colored, small, horizontal prose in a disjoint outer
    column qualifies. Raster ink, vector artwork, scripts, clipped text and
    text already owned by another block all require ordinary image handling.
    """
    import pymupdf
    from book_pipeline.structure.headings import valid_box
    result = deepcopy(blocks)
    if len({b['index'] for b in blocks}) != len(blocks):
        return result
    lines = [line for b in page.get_text('dict')['blocks'] for line in b.get('lines', [])]
    def rect(b):
        return pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                              for n,v in enumerate(b)))
    def overlaps(a, b):
        return (a & b).get_area() > .1
    def contained_spans(box):
        return [s for line in lines if line.get('dir') == (1., 0.)
                for s in line['spans'] if s['text'].strip()
                and box.contains(pymupdf.Rect(s['bbox']))]
    artwork = [pymupdf.Rect(i['bbox']) for i in page.get_image_info()]
    artwork += [d['rect']+(-.3,-.3,.3,.3) for d in page.get_drawings()]
    for block in result:
        b = block.get('bbox')
        if (block['type'] != 'image' or not valid_box(b)
                or not .035 <= b[2]-b[0] <= .22 or not 0 < b[3]-b[1] <= .08):
            continue
        box = rect(b)
        if any(overlaps(box, r) for r in artwork):
            continue
        # Slight source rounding is allowed, but a truncated native line is
        # never reconstructed from its visible prefix alone.
        expanded = box+(-.6,-.6,.6,.6)
        intersecting = [(line,s) for line in lines for s in line['spans']
                        if s['text'].strip() and overlaps(expanded,pymupdf.Rect(s['bbox']))]
        if (not intersecting or any(line.get('dir') != (1.,0.)
                or not expanded.contains(pymupdf.Rect(s['bbox']))
                for line,s in intersecting)):
            continue
        spans = [s for _,s in intersecting]
        baselines = sorted({round(line['bbox'][1],2) for line,_ in intersecting})
        if (len({s['color'] for s in spans}) != 1
                or max(s['size'] for s in spans)-min(s['size'] for s in spans) > .2
                or any(re.search(r'CM(?:MI|SY|EX)|Math|Symbol',s['font'],re.I) for s in spans)
                or any(not .85*spans[0]['size'] <= q-p <= 1.6*spans[0]['size']
                       for p,q in zip(baselines,baselines[1:]))):
            continue
        color = spans[0]['color']
        rgb = [(color >> k & 255)/255 for k in (16,8,0)]
        if max(rgb)-min(rgb) < .15:
            continue
        # An illustration label can use exactly this typography. Require an
        # adjacent full-width prose column, and reject all competing owners.
        witnesses = []
        for other in blocks:
            c = other.get('bbox')
            if other['index'] == block['index'] or not valid_box(c):
                continue
            r = rect(c)
            if overlaps(box,r):
                break
            if (other['type'] in {'text','paragraph'} and .3 <= c[2]-c[0] <= .8
                    and (.008 <= b[0]-c[2] <= .12 or .008 <= c[0]-b[2] <= .12)
                    and min(b[3],c[3])-max(b[1],c[1]) >= -.04):
                body = contained_spans(r+(-.6,-.6,.6,.6))
                if body and max(s['size'] for s in spans) <= .93*median(s['size'] for s in body):
                    witnesses.append(other['index'])
        else:
            if witnesses:
                ordered = sorted(intersecting, key=lambda p:(p[0]['bbox'][1],p[1]['bbox'][0]))
                text, previous = '', None
                for line, s in ordered:
                    if previous is not None:
                        text += '\n' if previous[0]['bbox'] != line['bbox'] else ' '
                    text += s['text'].strip()
                    previous = (line,s)
                if (not 4 <= len(text) <= 240 or not re.fullmatch(r'[\w\s.,:;()–—−/-]+',text)
                        or not re.match(r'(?i)^(?:Notebook|Appendix|Problems?|Exercises?|Section|Chapter)\b|'
                                        r'^(?:附录|习题|练习|笔记本|章节)',text)):
                    continue
                block['native_margin_image'] = dict(method='native_chromatic_text_crop_v1',
                    original_content=deepcopy(block['content']), source_text=text,
                    column_witnesses=witnesses, color=rgb)
                block['type'] = 'aside_text'
                block['content'] = [dict(type='text',content=text,bbox=b)]
    return result
