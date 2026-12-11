"""Conservative ordering for reviewed native pages with one prose column."""
import re
from .source import flatten
from book_pipeline.structure.headings import valid_box


def order_native_single_column_blocks(blocks, page, *, allow_outdented_titles=False):
    """Return original blocks in geometric order, or abstain on ambiguity.

    The caller must review the page and materialize a new source revision.
    This neither merges text nor repairs overlapping OCR fragments. Native
    horizontal ink, a shared prose left edge and disjoint vertical regions
    must independently support the order. IDs and block contents are retained.
    """
    import pymupdf
    marginal = {'header', 'footer', 'page_number'}
    prose = {'text', 'paragraph', 'paragraph_title', 'doc_title'}
    live = [b for b in blocks if flatten(b).strip() and b['type'] not in marginal]
    if (not live or any(b['type'] not in prose | marginal | {'equation'} for b in blocks)
            or len({b['index'] for b in blocks}) != len(blocks)
            or any(b['type'] not in prose | {'equation'} or not valid_box(b.get('bbox'))
                   for b in live)):
        return None
    column_types = {'text', 'paragraph'} if allow_outdented_titles else prose
    text = [b for b in live if b['type'] in column_types]
    if not text or max(b['bbox'][0] for b in text)-min(b['bbox'][0] for b in text) > .04:
        return None
    left = min(b['bbox'][0] for b in text)
    if allow_outdented_titles and any(not left-.1 <= b['bbox'][0] <= left+.04
           for b in live if b['type'] in {'paragraph_title', 'doc_title'}):
        return None
    ordered = sorted(live, key=lambda b: (b['bbox'][1], b['bbox'][0]))
    if any(left['bbox'][3]-right['bbox'][1] > .002
           for left, right in zip(ordered, ordered[1:])):
        return None
    glyphs = [c for b in page.get_text('rawdict')['blocks'] for line in b.get('lines', [])
              if line.get('dir') == (1., 0.) for span in line['spans']
              for c in span['chars'] if c['c'].strip()]
    for block in live:
        rect = pymupdf.Rect(*(v*(page.rect.width if k % 2 == 0 else page.rect.height)
                              for k, v in enumerate(block['bbox']))) + (-.6, -.6, .6, .6)
        if sum(rect.contains(((c['bbox'][0]+c['bbox'][2])/2,
                              (c['bbox'][1]+c['bbox'][3])/2)) for c in glyphs) < 2:
            return None
    # Keep ignored/empty blocks and their identifiers; they cannot establish
    # the reading order of visible prose or absorb any of its content.
    if any(not valid_box(b.get('bbox')) for b in blocks):
        return None
    return sorted(blocks, key=lambda b: (b['bbox'][1], b['bbox'][0]))


def order_native_body_after_leading_figure(blocks, page):
    """Order a reviewed, disjoint body below one unchanged leading figure.

    A figure and its caption must already precede the whole body, including
    any displaced continuation. Interleaved figures, marginal notes, multiple
    columns and unproved body ink abstain. This returns original objects only;
    callers materialize a new source and keep the prior version.
    """
    marginal = {'header', 'footer', 'page_number'}
    if (any(not valid_box(b.get('bbox')) for b in blocks)
            or len({b['index'] for b in blocks}) != len(blocks)):
        return None
    live = [b for b in blocks if b['type'] not in marginal]
    if (len(live) < 4 or live[0]['type'] != 'image'
            or live[1]['type'] != 'image_caption'
            or not flatten(live[1]).strip()
            or any(b['type'] in {'image', 'image_caption'} for b in live[2:])):
        return None
    image, caption = live[:2]
    if (image['bbox'][3] > caption['bbox'][1]+.002
            or any(caption['bbox'][3] > b['bbox'][1]+.002 for b in live[2:])):
        return None
    # A numbered section can be outdented relative to its body column.
    # Prove its number in the live PDF rather than trusting translated text.
    import pymupdf
    for b in live[2:]:
        if b['type'] in {'paragraph_title', 'doc_title'}:
            r = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                for n,v in enumerate(b['bbox'])))+(-.6,-.6,.6,.6)
            if not re.match(r'^\s*\d+(?:\.\d+)+\s', page.get_text(clip=r)):
                return None
    body = order_native_single_column_blocks(live[2:], page, allow_outdented_titles=True)
    if body is None:
        return None
    caption_box = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                for n,v in enumerate(caption['bbox'])))+(-.6,-.6,.6,.6)
    if not page.get_text(clip=caption_box).strip():
        return None
    # Page furniture must lie outside all semantic content. Its old order
    # cannot authorize moving a footer through a paragraph.
    furniture = [b for b in blocks if b['type'] in marginal]
    if any(not (b['bbox'][3] <= image['bbox'][1]+.002
                or b['bbox'][1] >= max(x['bbox'][3] for x in body)-.002)
           for b in furniture):
        return None
    return sorted(blocks, key=lambda b:(b['bbox'][1],b['bbox'][0]))
