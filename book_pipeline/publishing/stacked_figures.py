"""Keep a tightly stacked source figure and its shared caption in one float."""
from book_pipeline.structure.headings import valid_box
from book_pipeline.structure.numbered import CAPTION_ROLES


def preceding_row_captions(index, floats, image_rows, barriers=(), skipped=()):
    """Detach a preceding figure's caption from the next image's OCR group.

    Require an independently recovered complete row, adjacent source intervals,
    and caption geometry below that row and above the next image. Source atoms
    and groups remain intact; only the float intervals change.
    """
    result, rows = dict(floats), []
    ordered = sorted(floats, key=lambda g: floats[g][0])
    for previous, current in zip(ordered, ordered[1:]):
        lo, hi, kind = result[previous]
        start, end, next_kind = result[current]
        if kind != 'figure' or next_kind != 'figure' or hi > start:
            continue
        before = [a for a, _, _ in index.fragments(lo, hi)]
        after = [a for a, _, _ in index.fragments(hi, end)]
        images = [a for a in before if a['kind'] == 'image']
        proof = next((r for r in image_rows.values()
                      if set(r['members']) == {a['id'] for a in before}), None)
        if (not images or not proof
                or any(a['kind'] not in {'image', 'display_math'}
                       and a['role'] not in CAPTION_ROLES for a in before)
                or not after or after[0]['role'] not in CAPTION_ROLES):
            continue
        next_images = [a for a in after if a['kind'] == 'image' and valid_box(a.get('bbox'))]
        if not next_images:
            continue
        ceiling = min(a['bbox'][1] for a in next_images)
        prefix = []
        for atom in after:
            if (atom['role'] not in {'image_caption', 'chart_caption'}
                    or atom['kind'] not in {'text', 'math'}
                    or not valid_box(atom.get('bbox')) or atom['bbox'][3] > ceiling-.005):
                break
            prefix.append(atom)
        rest = after[len(prefix):]
        if not prefix or not rest:
            continue
        next_proof = next((r for r in image_rows.values()
                           if rest[0]['id'] in r['members']
                           and set(r['members']) <= {a['id'] for a in rest}), None)
        if rest[0]['kind'] != 'image' and not next_proof:
            continue
        all_atoms = [*before, *prefix, *next_images]
        if (len({a['page'] for a in all_atoms}) != 1
                or any(not valid_box(a.get('bbox')) or a.get('recovery_issue')
                       or a.get('source_panel') for a in all_atoms)):
            continue
        b = proof['bbox']; next_box = next_images[0]['bbox']
        box = [min(a['bbox'][0] for a in prefix), min(a['bbox'][1] for a in prefix),
               max(a['bbox'][2] for a in prefix), max(a['bbox'][3] for a in prefix)]
        split = index.prefix[index.ids[rest[0]['id']]]
        if (not -.005 <= box[1]-b[3] <= .08
                or not .005 <= next_box[1]-box[3] <= .12
                or box[1]-b[3] > next_box[1]-box[3]+.005
                or min(b[2], box[2])-max(b[0], box[0]) < .5*min(b[2]-b[0], box[2]-box[0])
                or any(lo < p < split for p in barriers)
                or any(x < split and lo < z for x, z, *_ in skipped)):
            continue
        result[previous] = (lo, split, kind)
        result[current] = (split, end, next_kind)
        rows.append(dict(method='preceding_image_row_caption', group=previous,
            original_caption_group=current, lo=lo, hi=split, page=images[0]['page']+1,
            captions=[a['id'] for a in prefix], source_boxes=[b, box, next_box]))
    return result, rows


def stacked_figure_floats(index, floats, barriers=(), skipped=(), *, image_rows=None):
    candidates = []
    for group, (lo, hi, kind) in sorted(floats.items(), key=lambda r: r[1][0]):
        atoms = [a for a, _, _ in index.fragments(lo, hi)]
        images = [a for a in atoms if a['kind'] == 'image']
        captions = [a for a in atoms if a['role'] in CAPTION_ROLES]
        row = next((r for r in (image_rows or {}).values()
                    if set(r['members']) == {a['id'] for a in images}), None)
        if (kind != 'figure' or not images or len(images) != 1 and not row
                or any(a['kind'] != 'image' and a['role'] not in CAPTION_ROLES for a in atoms)
                or any(a.get('recovery_issue') or a.get('source_panel')
                       or not row and a.get('extraction_method') != 'native' for a in atoms)
                or len({a['page'] for a in atoms}) != 1
                or not all(valid_box(a.get('bbox')) for a in atoms)):
            continue
        box = [min(a['bbox'][0] for a in images), min(a['bbox'][1] for a in images),
               max(a['bbox'][2] for a in images), max(a['bbox'][3] for a in images)]
        if captions and any(not -.01 <= a['bbox'][1]-box[3] <= .08
                            or min(a['bbox'][2], box[2]) <= max(a['bbox'][0], box[0])
                            for a in captions):
            continue
        candidates.append(dict(group=group, lo=lo, hi=hi, image=dict(images[0], bbox=box),
                               images=images, captions=captions))
    rows, pending = [], []

    def flush():
        if len(pending) >= 2 and pending[-1]['captions']:
            first, last = pending[0], pending[-1]
            bottom = max(a['bbox'][3] for a in last['captions'])
            lo, hi = first['lo'], last['hi']
            if (bottom-first['image']['bbox'][1] <= .74
                    and not any(lo < p < hi for p in barriers)
                    and not any(a < hi and lo < b for a, b, *_ in skipped)):
                rows.append(dict(method='stacked_source_figure_float', lo=lo, hi=hi,
                    page=first['image']['page']+1, groups=[r['group'] for r in pending],
                    images=[a['id'] for r in pending for a in r['images']]))
        pending.clear()

    for row in candidates:
        if pending:
            previous = pending[-1]
            a, b = previous['image']['bbox'], row['image']['bbox']
            overlap = min(a[2], b[2])-max(a[0], b[0])
            if (previous['captions'] or previous['hi'] != row['lo']
                    or previous['image']['page'] != row['image']['page']
                    or not 0 <= b[1]-a[3] <= .018
                    or overlap < .9*min(a[2]-a[0], b[2]-b[0])):
                flush()
        pending.append(row)
        if row['captions']:
            flush()
    flush()
    return rows
