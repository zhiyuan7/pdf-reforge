"""Recover omitted numbered margin references from independent PDF ink."""
from copy import deepcopy
from statistics import median
import re


METHOD = 'native_missing_numbered_margin_reference_v1'
_LABEL = re.compile(r'(?:Problems?|Exercises?|Notebook)\s+\d+(?:\.\d+)+'
                    r'|Appendix\s+[A-Z](?:\.\d+)*')
_SAVED = re.compile(r'(?P<problem>Problems?|Exercises?|习题|练习)\s*(?P<p>\d+(?:\.\d+)+)'
                    r'|(?P<notebook>Notebook|笔记本)\s*(?P<n>\d+(?:\.\d+)+)'
                    r'|(?P<appendix>Appendix|附录)\s*(?P<a>[A-Z](?:\.\d+)*)')


def _content_text(node):
    # OCR may already have appended a reference to its owner's prose without
    # extending the box. Geometry alone would then add a duplicate. Compare
    # numbered identities in saved content too, including translated labels.
    if isinstance(node, dict):
        return _content_text(node.get('content', ''))
    if isinstance(node, list):
        text = ''.join(_content_text(v) for v in node)
        return text
    return node if isinstance(node,str) else ''


def _identity(match):
    return next((kind,match[key]) for kind,key in [('problem','p'),('notebook','n'),('appendix','a')]
                if match[kind])


def recover_missing_margin_references(page, blocks):
    """Add only complete, unowned, small colored labels with one prose owner.

    This also works on OCR output when the PDF has an independent text layer.
    Existing blocks/indices and OCR exports are immutable. Illustration labels,
    unknown prose, mixed ink, partial lines and ambiguous columns abstain.
    """
    import pymupdf
    from book_pipeline.structure.headings import valid_box

    result = deepcopy(blocks)
    if not blocks or len({b['index'] for b in blocks}) != len(blocks):
        return result
    saved = {_identity(m) for b in blocks for m in _SAVED.finditer(_content_text(b))}
    width, height = page.rect.width, page.rect.height
    def rect(b):
        return pymupdf.Rect(*(v*(width if k % 2 == 0 else height) for k,v in enumerate(b)))
    def overlap(a, b):
        return (a & b).get_area() > .1
    live = [line for b in page.get_text('dict')['blocks'] for line in b.get('lines', [])]
    artwork = [pymupdf.Rect(v['bbox']) for v in page.get_image_info()]
    artwork += [d['rect']+(-.3,-.3,.3,.3) for d in page.get_drawings()]
    additions = {}
    next_index = max(b['index'] for b in blocks)+1
    for line in live:
        spans = [s for s in line['spans'] if s['text'].strip()]
        text = ''.join(s['text'] for s in line['spans']).strip()
        if (line.get('dir') != (1.,0.) or not spans or not _LABEL.fullmatch(text)
                or len({s['color'] for s in spans}) != 1
                or max(s['size'] for s in spans)-min(s['size'] for s in spans) > .2
                or any(re.search(r'CM(?:MI|SY|EX)|Math|Symbol',s['font'],re.I) for s in spans)):
            continue
        if _identity(_SAVED.fullmatch(text)) in saved:
            continue
        box = pymupdf.Rect(line['bbox'])
        b = [v/(width if k % 2 == 0 else height) for k,v in enumerate(box)]
        if (not valid_box(b) or not .035 <= b[2]-b[0] <= .22
                or not .15 <= b[1] < b[3] <= .89 or not 0 < b[3]-b[1] <= .025
                or any(overlap(box,r) for r in artwork)
                or any(valid_box(g.get('bbox')) and overlap(box,rect(g['bbox'])) for g in blocks)):
            continue
        color = spans[0]['color']
        rgb = [(color >> k & 255)/255 for k in (16,8,0)]
        if max(rgb)-min(rgb) < .15:
            continue
        owners = []
        for g in blocks:
            c = g.get('bbox')
            if (g['type'] not in {'text','paragraph'} or not valid_box(c)
                    or not .3 <= c[2]-c[0] <= .8
                    or not (.008 <= b[0]-c[2] <= .12 or .008 <= c[0]-b[2] <= .12)
                    or min(b[3],c[3])-max(b[1],c[1]) < .35*(b[3]-b[1])):
                continue
            column = rect(c)+(-.6,-.6,.6,.6)
            body = [s for row in live if row.get('dir') == (1.,0.)
                    for s in row['spans'] if s['text'].strip()
                    and column.contains(pymupdf.Rect(s['bbox']))]
            if (len(''.join(s['text'] for s in body)) >= 30
                    and max(s['size'] for s in spans) <= .93*median(s['size'] for s in body)):
                owners.append(g)
        if len(owners) != 1:
            continue
        owner = owners[0]
        additions.setdefault(owner['index'],[]).append(dict(index=next_index,
            type='aside_text', bbox=b, content=[dict(type='text',content=text,bbox=b)],
            native_missing_margin_reference=dict(method=METHOD,source_text=text,
                owner_index=owner['index'],color=rgb,
                max_font_size=max(s['size'] for s in spans))))
        next_index += 1
    return [v for g in result for v in [*additions.get(g['index'],[]),g]]
