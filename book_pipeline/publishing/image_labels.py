"""Place source-bound translations in reviewed blank label bands of an image."""
from pathlib import Path
import math
import re

from book_pipeline.config import digest, fingerprint, read
from book_pipeline.structure.headings import valid_box


METHOD = 'reviewed_embedded_image_label_translations_v1'


def balanced_label(text, font, size, width):
    """Use at most two balanced lines, retaining whole Latin words."""
    if '\n' in text or font.text_length(text, fontsize=size) <= width:
        return text
    choices = []
    for n in range(1, len(text)):
        if (re.match(r'[A-Za-z0-9]', text[n-1]) and re.match(r'[A-Za-z0-9]', text[n])):
            continue
        left, right = text[:n].rstrip(), text[n:].lstrip()
        if not left or not right or right[0] in '，。；：！？、）》】”’':
            continue
        a, b = (font.text_length(t, fontsize=size) for t in (left, right))
        if max(a, b) <= width:
            choices.append((abs(a-b), left+'\n'+right))
    return min(choices)[1] if choices else None


def reviewed_image_label_assets(index, directory, config, registry=(), exclusions=(), changed=()):
    source = index.source.get('mineru_dir')
    review_path = Path(source)/'image_label_layout.json' if source else None
    if not review_path or not review_path.is_file():
        return {}
    review = read(review_path)
    if (review.get('source_sha256') != fingerprint(index.source)
            or not isinstance(review.get('evidence'), str) or not review['evidence'].strip()
            or not isinstance(review.get('images'), list)):
        raise ValueError('Image label layout requires current source and visual evidence')
    import pymupdf
    font = pymupdf.Font(fontfile=str(Path(config['caption_font_file']).resolve()))
    result, claimed = {}, set()
    contains = lambda b, c: all(b[n] <= c[n] for n in (0, 1)) and all(c[n] <= b[n] for n in (2, 3))
    overlaps = lambda b, c: min(b[2], c[2]) > max(b[0], c[0]) and min(b[3], c[3]) > max(b[1], c[1])
    for row in review['images']:
        identifier = row.get('image')
        if identifier not in index.ids or identifier in claimed:
            raise ValueError('Image labels require a unique existing image')
        image = index.atoms[index.ids[identifier]]
        atoms = [index.atoms[n] for n in index.groups[image['group']]]
        labels = [a for a in atoms if a['role'] == 'image_footnote']
        b = image.get('bbox')
        indices = index.groups[image['group']]
        lo, hi = index.prefix[min(indices)], index.prefix[max(indices)+1]
        if (image['kind'] != 'image' or not valid_box(b) or not labels
                or any(a['id'] in changed or a.get('recovery_issue') or a.get('source_panel')
                       or a['page'] != image['page'] for a in atoms)
                or any(a['kind'] != 'image' and a['role'] not in {'image_footnote', 'image_caption'} for a in atoms)
                or sum(a['kind'] == 'image' for a in atoms) != 1
                or any(r['lo'] < hi and lo < r['hi'] for r in [*registry, *exclusions])
                or digest(image['asset']) != row.get('image_sha256')
                or row.get('image_bbox') != b
                or not isinstance(row.get('labels'), list)
                or {r.get('atom') for r in row['labels']} != {a['id'] for a in labels}
                or len(row['labels']) != len(labels)):
            raise ValueError('Image label layout conflicts with source ownership')
        masks, prepared = [], []
        for label in row['labels']:
            atom = index.atoms[index.ids[label['atom']]]
            mask = label.get('mask_bbox')
            c = atom.get('bbox')
            if (atom['id'] in claimed or atom['kind'] != 'text'
                    or atom['content'] != label.get('quote') or not atom['content'].strip()
                    or len(atom['content']) > 240
                    or not valid_box(c) or not valid_box(mask) or not contains(b, mask)
                    or not contains(mask, c) or any(overlaps(mask, other) for other in masks)
                    or any(a['page'] == image['page'] and a['group'] != image['group']
                           and valid_box(a.get('bbox')) and overlaps(mask, a['bbox']) for a in index.atoms)):
                raise ValueError('Image label mask must own one complete reviewed text band')
            masks.append(mask)
            prepared.append((atom, mask))
            claimed.add(atom['id'])
        pix = pymupdf.Pixmap(image['asset'])
        # Keep the original raster stream. Only explicitly reviewed label
        # rectangles acquire white backgrounds and real, searchable glyphs.
        # Pixel dimensions give one uniform scale, preserving the photograph.
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=pix.width, height=pix.height)
            page.insert_image(page.rect, filename=image['asset'])
            placements = []
            for atom, mask in prepared:
                box = pymupdf.Rect((mask[0]-b[0])/(b[2]-b[0])*pix.width,
                    (mask[1]-b[1])/(b[3]-b[1])*pix.height,
                    (mask[2]-b[0])/(b[2]-b[0])*pix.width,
                    (mask[3]-b[1])/(b[3]-b[1])*pix.height)
                fitted = None
                # Fit by measured glyph advances, never by stretching Chinese
                # text or silently clipping a long translation. Reject a band
                # too small for readable text, so its review must be repaired.
                size = box.height / 2.4
                minimum = box.height / 3.8
                while size >= minimum:
                    text = balanced_label(atom['content'], font, size, box.width)
                    if text is None:
                        size *= .95
                        continue
                    writer = pymupdf.TextWriter(page.rect)
                    remaining = writer.fill_textbox(box, text, font=font,
                        fontsize=size, align=1, lineheight=1.15, warn=False)
                    if not remaining:
                        fitted = writer
                        break
                    size *= .95
                if fitted is None or not math.isfinite(size):
                    raise ValueError('Translated image label does not fit its reviewed band')
                page.draw_rect(box, color=None, fill=(1, 1, 1), overlay=True)
                fitted.write_text(page)
                placements.append(dict(atom=atom['id'], quote=atom['content'], mask_bbox=mask,
                                       asset_bbox=list(box), font_size=size))
            pdf.subset_fonts()
            target = Path(directory)/'images'/('translated-labels-'+identifier+'.pdf')
            target.parent.mkdir(parents=True, exist_ok=True)
            pdf.save(target, garbage=4, deflate=True)
        claimed.add(identifier)
        result[identifier] = dict(asset=str(target.resolve()), bbox=b, page=image['page']+1,
            labels=[a['id'] for a in labels], method=METHOD, original_asset=image['asset'],
            original_asset_sha256=row['image_sha256'], placements=placements, evidence=review['evidence'])
    return result
