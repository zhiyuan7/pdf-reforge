"""Expose complete bundled captions to math diagnostics without editing atoms."""
from itertools import groupby
import re

from book_pipeline.structure.headings import valid_box


def inline_review_groups(index):
    """Keep ordinary groups intact; isolate explicitly boxed figure captions.

    A serialized chart can contain a panel label, image and full caption. Its
    outer block box describes the image, so it cannot bound caption glyphs.
    Only complete, contiguous, common-box captions outside the image qualify.
    The diagnostic view preserves IDs and never changes the saved source.
    """
    captions = {'image_caption', 'chart_caption'}
    for positions in index.groups.values():
        atoms = [index.atoms[n] for n in positions]
        yield atoms
        pictures = [a for a in atoms if a['kind'] == 'image']
        if (len(pictures) != 1 or len({a['page'] for a in atoms}) != 1
                or positions != list(range(positions[0], positions[-1]+1))
                or any(not valid_box(a.get('bbox')) or a.get('source_panel')
                       or a.get('recovery_issue') for a in atoms)
                or any(a['kind'] != 'image' and
                       (a['kind'] not in {'text', 'math'} or a['role'] not in captions)
                       for a in atoms)):
            continue
        box = pictures[0]['bbox']
        runs = [list(run) for _, run in groupby(atoms,
                key=lambda a: (a['role'], tuple(a['bbox'])))]
        for run in runs:
            if any(a['role'] not in captions or a['kind'] not in {'text', 'math'} for a in run):
                continue
            text = ''.join(a['content'] for a in run)
            if not re.match(r'^\s*(?:Figure|Fig\.?|图)\s*'
                            r'(?:[A-Z][.\-])?\d+(?:[.\-]\d+)*(?![\d.])', text, re.I):
                continue
            caption_box = run[0]['bbox']
            # Do not let a caption borrow image lettering or another caption's
            # glyphs, even if coincidental symbol counts would otherwise agree.
            def overlaps(other):
                return (min(caption_box[2], other[2]) > max(caption_box[0], other[0])
                        and min(caption_box[3], other[3]) > max(caption_box[1], other[1]))
            owned = {a['id'] for a in run}
            if overlaps(box) or any(overlaps(a['bbox']) for a in atoms if a['id'] not in owned):
                continue
            yield [dict(a, block_bbox=list(caption_box)) for a in run]
