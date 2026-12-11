"""Recover adjacent caption rows that OCR classified as separate headings."""
import re

from book_pipeline.structure.headings import valid_box


def split_caption_rows(index, registry, exclusions=(), changed=()):
    rows = []
    for n, image in enumerate(index.atoms[:-1]):
        if (image['kind'] != 'image' or not valid_box(image.get('bbox'))
                or image.get('recovery_issue') or image['id'] in changed
                or len(index.groups[image['group']]) != 1):
            continue
        label = index.atoms[n+1]
        if not re.fullmatch(r'\s*(?:Fig(?:ure)?\.?|图)\s*\d+(?:[.\-]\d+)*\s*[.:：]?\s*',
                            label['content'], flags=re.I):
            continue
        caption = []
        for atom in index.atoms[n+1:n+4]:
            b = atom.get('block_bbox') or atom.get('bbox')
            if (atom['kind'] != 'text' or atom.get('block_type') != 'paragraph_title'
                    or atom['page'] != image['page'] or atom['id'] in changed
                    or not valid_box(b) or len(index.groups[atom['group']]) != 1
                    or atom.get('source_panel') or len(atom['content']) > 180):
                break
            if caption:
                prev = caption[-1].get('block_bbox') or caption[-1]['bbox']
                if abs(b[1]-prev[1]) > .005 or not .005 <= b[0]-prev[2] <= .06:
                    break
            elif not 0 <= b[1]-image['bbox'][3] <= .035:
                break
            caption.append(atom)
        if len(caption) != 2: continue
        lo, hi = index.prefix[n+1], index.prefix[n+3]
        if any(r['lo'] < hi and lo < r['hi'] for r in [*registry,*exclusions]): continue
        if any(r.get('caption_span') and r['lo'] == index.prefix[n] for r in registry): continue
        rows.append(dict(method='same_line_source_caption_row', image=image['id'],
                         lo=lo, hi=hi, page=image['page']+1))
    return rows


def preceding_native_caption_rows(index, registry=(), exclusions=(), changed=(), *, pages=(),
                                  allow_reviewed_ocr=False):
    """Attach a reviewed, misordered caption below its native source image.

    Source serialization can put the complete caption before the image even
    though live glyphs place it below. Require an independent bold figure
    label and matching translated number; a nearby paragraph is insufficient.
    """
    from pathlib import Path
    from book_pipeline.publishing.native_lateral import native_groups
    source = index.source.get('source_pdf')
    if not pages or not source or not Path(source).is_file():
        return []
    import pymupdf
    label = re.compile(r'^\s*(?:Figure|Fig\.?|图)\s*(\d+(?:[.\-]\d+)*)(?![\d.])', re.I)
    groups = native_groups(index, allow_ocr=allow_reviewed_ocr)
    rows = []
    with pymupdf.open(source) as pdf:
        for caption, image in zip(groups, groups[1:]):
            atoms, images = caption['atoms'], image['atoms']
            b, c = image['bbox'], caption['bbox']
            if (caption['hi'] != image['lo'] or caption['page'] != image['page']
                    or image['page']+1 not in pages or len(images) != 1
                    or images[0]['kind'] != 'image'
                    or any(a['kind'] not in {'text', 'math'} or a['role'] not in
                           {'text', 'paragraph', 'image_caption', 'chart_caption'} for a in atoms)
                    or any(a['id'] in changed or a.get('recovery_issue') for a in atoms+images)
                    or not 0 <= c[1]-b[3] <= .04
                    or not b[0]-.01 <= c[0] < c[2] <= b[2]+.01
                    or c[2]-c[0] < .7*(b[2]-b[0])
                    or any(r['lo'] < image['hi'] and caption['lo'] < r['hi']
                           for r in [*registry, *exclusions])):
                continue
            translated = label.match(''.join(a['content'] for a in atoms))
            if not translated:
                continue
            page = pdf[caption['page']]
            clip = pymupdf.Rect(*(v*(page.rect.width if n%2==0 else page.rect.height)
                                  for n,v in enumerate(c)))+(-.6,-.6,.6,.6)
            lines = [line for block in page.get_text('dict', clip=clip)['blocks']
                     for line in block.get('lines', [])]
            if not lines or any(line.get('dir') != (1., 0.) for line in lines):
                continue
            # Separate PDF spans on one baseline need not share a line object
            # or identical ascenders. Order by baselines, then horizontal ink.
            spans = [s for line in lines for s in line['spans']]
            first_y = min(s['origin'][1] for s in spans)
            spans = sorted((s for s in spans if abs(s['origin'][1]-first_y) <= .3*s['size']),
                           key=lambda s:s['bbox'][0])
            text = ''.join(s['text'] for s in spans)
            original = label.match(text)
            if not original or original[1] != translated[1]:
                continue
            offset, bold = 0, True
            for span in spans:
                end = offset+len(span['text'])
                if offset < original.end() and span['text'][:original.end()-offset].strip():
                    bold = bold and bool(span['flags'] & 16)
                offset = end
            if not bold:
                continue
            rows.append(dict(method='reviewed_native_caption_before_image',
                image=images[0]['id'], lo=caption['lo'], hi=caption['hi'],
                page=image['page']+1, source_boxes=[b, c], source_label=original[0].strip()))
    return rows


def following_native_caption_rows(index, registry=(), exclusions=(), changed=(), *, pages=()):
    """Keep a complete native caption misclassified as prose with its image.

    Embedded panel footnotes do not replace the figure's complete caption.
    Reuse the same live bold-label/number and geometry proof as the preceding
    case, on a temporary reordered view; source atoms and offsets stay intact.
    """
    from book_pipeline.ingestion.source import SourceIndex
    from book_pipeline.publishing.native_lateral import native_groups
    rows = []
    groups = native_groups(index, allow_ocr=True)
    changed = set(changed)
    for image, caption in zip(groups, groups[1:]):
        bodies = [a for a in image['atoms'] if a['kind'] == 'image']
        labels = [a for a in image['atoms'] if a['kind'] != 'image']
        if (image['hi'] != caption['lo'] or len(bodies) != 1
                or any(a['role'] not in {'text', 'paragraph'} for a in caption['atoms'])
                or any(a['kind'] != 'text' or a['role'] != 'image_footnote' for a in labels)
                or any(a['id'] in changed or a.get('recovery_issue') for a in image['atoms'])):
            continue
        b = bodies[0]['bbox']
        if any(not (b[0] <= a['bbox'][0] < a['bbox'][2] <= b[2]
                    and b[1] <= a['bbox'][1] < a['bbox'][3] <= b[3]) for a in labels):
            continue
        lo, hi = image['lo'], caption['hi']
        if any(r['lo'] < hi and lo < r['hi'] for r in [*registry, *exclusions]):
            continue
        temporary = SourceIndex({**index.source, 'atoms': [*caption['atoms'], bodies[0]]})
        proof = preceding_native_caption_rows(temporary, changed=changed, pages=pages,
                                              allow_reviewed_ocr=True)
        if proof:
            rows.append(dict(proof[0], method='reviewed_native_caption_after_image',
                lo=caption['lo'], hi=caption['hi']))
    return rows


def reviewed_mixed_figure_prefix(index, atoms, *, pages=(), changed=()):
    """Keep a reviewed figure/caption prefix together before independent prose.

    A saved image group may also carry a following prose node whose role has
    been corrected during source review. Its group ID is not a caption owner.
    Require a complete, contiguous image/caption prefix and a separate body
    below both; do not change any atom, role, source offset or reading order.
    """
    from book_pipeline.structure.headings import valid_box
    if (len(atoms) < 3 or atoms[0]['kind'] != 'image'
            or atoms[0]['page']+1 not in pages
            or len({a['group'] for a in atoms}) != 1
            or len({a['page'] for a in atoms}) != 1
            or any(a['id'] in changed or a.get('recovery_issue') or a.get('source_panel')
                   or a.get('extraction_method') not in {'native', 'ocr'}
                   or not valid_box(a.get('bbox')) for a in atoms)):
        return None
    stop = 1
    while (stop < len(atoms) and atoms[stop]['kind'] in {'text', 'math'}
           and atoms[stop]['role'] in {'image_caption', 'chart_caption'}):
        stop += 1
    if stop == 1 or stop == len(atoms) or any(
            a['kind'] not in {'text', 'math'} or a['role'] not in {'text', 'paragraph'}
            for a in atoms[stop:]):
        return None
    image = atoms[0]['bbox']
    captions = [a['bbox'] for a in atoms[1:stop]]
    body = [a['bbox'] for a in atoms[stop:]]
    # Captions may be beside or below the image, but the body must start
    # below every owned figure component in the ordinary prose column.
    if any(not (image[1]-.02 <= c[1] <= image[3]+.08
                    and c[3] <= image[3]+.18) for c in captions):
        return None
    bottom = max(b[3] for b in [image, *captions])
    if (not .008 <= min(b[1] for b in body)-bottom <= .08
            or any(b[0] > image[0]+.02 or not .12 <= b[2]-b[0] <= .85 for b in body)):
        return None
    positions = [index.ids[a['id']] for a in atoms]
    if positions != list(range(positions[0], positions[-1]+1)):
        return None
    return dict(method='reviewed_mixed_figure_prefix', group=atoms[0]['group'],
                image=atoms[0]['id'], page=atoms[0]['page']+1,
                lo=index.prefix[positions[0]], hi=index.prefix[positions[stop]],
                body_range=[index.prefix[positions[stop]], index.prefix[positions[-1]+1]],
                source_boxes=[image, *captions, *body])
