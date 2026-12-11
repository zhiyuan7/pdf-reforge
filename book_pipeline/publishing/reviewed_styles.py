"""Source-bound typography additions backed by a recorded visual review."""
import re
from book_pipeline.config import fingerprint
from book_pipeline.publishing.raster_styles import style_ranges, METHOD as STYLE_METHOD


def validate_reviewed_styles(index, review, corrections=()):
    if not isinstance(review, dict) or review.get('source_sha256') != fingerprint(index.source):
        raise ValueError('Reviewed styles do not match the edited source')
    if not isinstance(review.get('evidence'), str) or not review['evidence'].strip():
        raise ValueError('Reviewed styles require visual evidence')
    items = [dict(atom=a['id'], text=a['content']) for a in index.atoms if a['kind'] == 'text']
    answer = dict(runs=review.get('runs'), uncertain_atoms=[])
    # Explicit, source-bound review may choose a Chinese emphasis family.
    # Model-produced scan observations keep their narrower Latin style schema.
    ranges = style_ranges(answer, items, allow_cjk_families=True)
    # Exact reviewed text can retain colored terminology without inventing
    # bold, italics or a different Chinese font just to carry its ink.
    # Keep this separate from model-produced observations and raw TeX.
    colors = {}
    texts = {a['atom']: a['text'] for a in items}
    for row in review['runs']:
        if 'color' not in row:
            continue
        if not isinstance(row['color'], str) or not re.fullmatch(r'[0-9A-Fa-f]{6}', row['color']):
            raise ValueError('Reviewed color requires six hexadecimal digits')
        match = list(re.finditer(re.escape(row['quote']), texts[row['atom']]))[row['occurrence']]
        if not (row['bold'] or row['italic'] or row.get('cjk_family')):
            if any(run['start'] < match.end() and match.start() < run['end']
                   for run in ranges.get(row['atom'], [])):
                raise ValueError('Reviewed color must own unambiguous font choices')
            ranges.setdefault(row['atom'], []).append(dict(method=STYLE_METHOD,
                start=match.start(), end=match.end(), quote=match[0], bold=False, italic=False))
        colors.setdefault(row['atom'], []).append((*match.span(), row['color'].upper()))
    for atom, rows in colors.items():
        cuts = sorted({v for run in ranges.get(atom, []) for v in (run['start'], run['end'])}
                      | {v for a, z, _ in rows for v in (a, z)})
        split = []
        for a, z in zip(cuts, cuts[1:]):
            active = [run for run in ranges.get(atom, []) if run['start'] <= a < z <= run['end']]
            ink = {c for lo, hi, c in rows if lo <= a < z <= hi}
            if len(ink) > 1 or (ink and not active):
                raise ValueError('Reviewed color must own unambiguous emphasis')
            if active:
                run = dict(active[0], start=a, end=z, quote=texts[atom][a:z])
                if ink: run['color'] = next(iter(ink))
                split.append(run)
        ranges[atom] = split
    for atom, runs in ranges.items():
        for run in runs:
            if any(c['atom'] == atom and c['start_offset'] < run['end']
                   and run['start'] < c['end_offset'] for c in corrections):
                raise ValueError('Reviewed style overlaps a text correction')
            run['evidence'] = review['evidence']
    return ranges


def apply_reviewed_styles(text, automatic, reviewed):
    """A source-bound visual review takes precedence on exactly its bytes."""
    cuts = sorted({n for r in [*automatic, *reviewed] for n in (r['start'], r['end'])})
    result = []
    for a, z in zip(cuts, cuts[1:]):
        active = [r for r in reviewed if r['start'] <= a < z <= r['end']]
        if not active:
            active = [r for r in automatic if r['start'] <= a < z <= r['end']]
        if active:
            result.append(dict(active[0], start=a, end=z, quote=text[a:z]))
    return result
