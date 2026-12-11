"""Split a bold run-in title from prose using unchanged native span ownership."""
from copy import deepcopy
import re
from statistics import median


METHOD = 'native_bold_run_in_heading_boundary_v1'


def _owned_spans(row, lookup):
    return [lookup[span_id] for part in row['parts'] for span_id in part['spans']]


def _bold(span):
    return bool(re.search(r'Bold|CMBX|CMBXS', span['font'], re.I))


def _caption_adjacent(left, right, lookup):
    gap = right['bbox'][1]-left['bbox'][3]
    if -.003 <= gap <= .02:
        return True
    left_spans, right_spans = _owned_spans(left, lookup), _owned_spans(right, lookup)
    if not left_spans or not right_spans:
        return False
    last, first = left_spans[-1]['bbox'], right_spans[0]['bbox']
    return (-1.1*(last[3]-last[1]) <= gap < 0
            and abs(first[1]-last[1]) < .003 and abs(first[3]-last[3]) < .003
            and first[0] >= last[2]-.002)


def _numbered_sentence_continuation(row, following, lookup):
    """A bold numbered prefix does not turn its unfinished prose into a title."""
    if (not following or following.get('type') not in {'text', 'paragraph'}
            or following.get('native_paragraph_start')
            or any(p['kind'] != 'text' for r in (row, following) for p in r['parts'])):
        return False
    left, right = _owned_spans(row, lookup), _owned_spans(following, lookup)
    if (not left or not right or any(len(s.get('origin', [])) != 2
            or s.get('size', 0) <= 0 or 'color' not in s for s in left+right)):
        return False
    boundary = 0
    for span in left:
        if span['text'].strip() and not _bold(span):
            break
        boundary += 1
    label = ''.join(s['text'] for s in left[:boundary]).strip()
    body = left[boundary:]
    if (not re.fullmatch(r'[^\W\d_][^\d:：.!?]{0,35}?\s*\d+(?:\.\d+)+', label)
            or re.match(r'^(?:Chapter|Section|Part|Appendix|Figure|Fig|Table)\b', label, re.I)
            or sum(len(s['text'].strip()) for s in body) < 12
            or any(_bold(s) for s in body+right)
            or len({s['line'] for s in left}) != 1
            or len({s['line'] for s in right}) != 1
            or left[-1]['line'] == right[0]['line']
            or not re.search(r'[a-z]$', ''.join(s['text'] for s in body).strip())
            or not re.match(r'\s*[a-z]', ''.join(s['text'] for s in right))
            or not re.search(r'[.!?]["”’)]*$', ''.join(s['text'] for s in right).strip())):
        return False
    size = median(s['size'] for s in left+right)
    height = median(s['bbox'][3]-s['bbox'][1] for s in left+right)
    a, b = row['bbox'], following['bbox']
    return (height > 0 and a[2]-a[0] > .25
            and len({s['color'] for s in left+right}) == 1
            and all(.95*size <= s['size'] <= 1.05*size for s in left+right)
            and max(abs(s['origin'][1]-left[0]['origin'][1]) for s in left) < .2*height
            and max(abs(s['origin'][1]-right[0]['origin'][1]) for s in right) < .2*height
            and .8*height <= right[0]['origin'][1]-left[0]['origin'][1] <= 1.8*height
            and 0 <= b[1]-a[3] <= .015 and abs(b[0]-a[0]) <= .005
            and b[2] <= a[2]+.005
            and abs(left[-1]['bbox'][2]-a[2]) < .005
            and abs(right[0]['bbox'][0]-a[0]) < .005)


def restore_fragmented_title_roles(rows, lookup):
    """Recover native prose and lateral captions mistaken for title fragments."""
    result = []
    position = 0
    while position < len(rows):
        row = deepcopy(rows[position])
        spans = _owned_spans(row, lookup)
        following = rows[position+1] if position+1 < len(rows) else None
        if row['type'] != 'paragraph_title' or not spans or not following:
            result.append(row)
            position += 1
            continue
        text = ''.join(span['text'] for span in spans).strip()
        next_spans = _owned_spans(following, lookup)
        sizes = [span.get('size', 0) for span in spans if span['text'].strip()]
        size = median(sizes) if sizes else 0
        preceding = rows[position-1] if position else None
        if _numbered_sentence_continuation(row, following, lookup):
            row['parts'].extend(deepcopy(following['parts']))
            a, b = row['bbox'], following['bbox']
            row['bbox'] = [min(a[0], b[0]), a[1], max(a[2], b[2]), b[3]]
            result.append(row)
            position += 2
            continue
        if (preceding and preceding['type'] == 'image' and size > 0
                and re.fullmatch(r'\s*(?:Figure|Fig\.)\s*\d+(?:[.\-]\d+)*\s*[.:]?\s*', text, re.I)
                and following['type'] in {'text', 'paragraph'} and next_spans
                and all(_bold(span) for span in spans if span['text'].strip())
                and not _bold(next_spans[0])
                and abs(next_spans[0].get('size', 0)-size) <= .05*size
                and next_spans[0]['line'] == spans[-1]['line']
                and abs(row['bbox'][1]-following['bbox'][1]) < .005
                and -.005 <= following['bbox'][0]-row['bbox'][2] <= .04
                and 0 <= row['bbox'][1]-preceding['bbox'][3] <= .05
                and preceding['bbox'][0] <= row['bbox'][0]
                and following['bbox'][2] <= preceding['bbox'][2]+.015):
            row.update(type='image_caption', bbox=[row['bbox'][0], min(row['bbox'][1], following['bbox'][1]),
                       following['bbox'][2], max(row['bbox'][3], following['bbox'][3])],
                       parts=row['parts']+deepcopy(following['parts']))
            result.append(row)
            position += 2
            continue
        if (size > 0 and following['type'] in {'text', 'paragraph'} and next_spans
                and len({span['line'] for span in spans}) == 1
                and not any(_bold(span) for span in spans if span['text'].strip())
                and re.search(r'[a-z][-\u00ad\u2010]$', text)
                and re.match(r'\s*[a-z]', next_spans[0]['text'])
                and not re.match(r'\s*(?:\d|Chapter\b|Part\b|Appendix\b)', text, re.I)
                and abs(next_spans[0].get('size', 0)-size) <= .05*size
                and next_spans[0]['line'] != spans[-1]['line']
                and .3*(spans[-1]['bbox'][3]-spans[-1]['bbox'][1])
                    < next_spans[0]['bbox'][1]-spans[-1]['bbox'][1]
                    < 1.8*(spans[-1]['bbox'][3]-spans[-1]['bbox'][1])
                and abs(row['bbox'][2]-following['bbox'][2]) < .015
                and 0 <= row['bbox'][0]-following['bbox'][0] < .04):
            row['type'] = 'text'
            row['parts'].extend(deepcopy(following['parts']))
            row['bbox'] = [min(row['bbox'][0], following['bbox'][0]), row['bbox'][1],
                           max(row['bbox'][2], following['bbox'][2]), following['bbox'][3]]
            result.append(row)
            position += 2
            continue
        if re.match(r'^\s*(?:Figure|Fig\.)\s*\d+(?:[.\-]\d+)*(?![\d.])\s', text, re.I):
            end = position+1
            while end < len(rows) and rows[end]['type'] in {'text', 'paragraph'}:
                end += 1
            image = rows[end] if end < len(rows) and rows[end]['type'] == 'image' else None
            caption_rows = rows[position:end]
            caption_spans = [span for caption in caption_rows for span in _owned_spans(caption, lookup)]
            boxes = [caption['bbox'] for caption in caption_rows]
            box = [min(item[0] for item in boxes), min(item[1] for item in boxes),
                   max(item[2] for item in boxes), max(item[3] for item in boxes)]
            first_line = [span for span in spans if span['line'] == spans[0]['line'] and span['text'].strip()]
            if (image and size > 0 and first_line and _bold(first_line[0])
                    and sum(len(span['text'].strip()) for span in first_line if not _bold(span)) >= 8
                    and all(abs(span.get('size', 0)-size) <= .08*size for span in caption_spans
                            if span['text'].strip())
                    and all(abs(item[2]-box[2]) < .015 and item[0] >= box[0]-.005 for item in boxes)
                    and all(_caption_adjacent(left, right, lookup)
                            for left, right in zip(caption_rows, caption_rows[1:]))
                    and .008 <= image['bbox'][0]-box[2] <= .12
                    and abs(image['bbox'][1]-box[1]) < .03
                    and box[3] <= image['bbox'][3]+.02
                    and box[3]-box[1] >= .6*(image['bbox'][3]-image['bbox'][1])):
                row.update(type='image_caption', bbox=box,
                           parts=[deepcopy(part) for caption in caption_rows for part in caption['parts']])
                result.append(row)
                position = end
                continue
        result.append(row)
        position += 1
    return result


def split_run_in_headings(rows, lookup):
    result = []
    for row in rows:
        parts = row['parts']
        ids = [sid for part in parts for sid in part['spans']]
        boundary = 0
        if row['type'] == 'paragraph_title':
            for sid in ids:
                span = lookup[sid]
                if span['text'].strip() and not re.search(r'Bold|CMBX|CMBXS', span['font'], re.I):
                    break
                boundary += 1
        title = ''.join(lookup[s]['text'] for s in ids[:boundary]).strip()
        tail = ''.join(lookup[s]['text'] for s in ids[boundary:]).strip()
        # A colon-terminated, observed bold prefix is a bounded run-in title.
        # Whole titles, numbered headings and ambiguous style changes stay put.
        if (not 0 < boundary < len(ids) or not title.endswith((':', '：'))
                or not 4 <= len(title) <= 120 or len(tail) < 12
                or re.match(r'^(?:\d|Chapter\b|Part\b)', title, re.I)):
            result.append(deepcopy(row))
            continue
        head_ids = set(ids[:boundary])
        # A source math part is atomic: never split its TeX at a font change.
        if any(p['kind'] != 'text' and bool(head_ids.intersection(p['spans']))
               for p in parts):
            result.append(deepcopy(row))
            continue
        for kind, owned_ids in [('paragraph_title', head_ids), ('text', set(ids[boundary:]))]:
            selected = []
            for part in parts:
                kept = [sid for sid in part['spans'] if sid in owned_ids]
                if kept or (not part['spans'] and kind == 'text'):
                    selected.append({**deepcopy(part), 'spans': kept})
            boxes = [lookup[s]['bbox'] for s in ids if s in owned_ids]
            result.append({**deepcopy(row), 'type': kind, 'parts': selected,
                '_run_in_body': kind == 'text',
                'bbox': [min(b[0] for b in boxes), min(b[1] for b in boxes),
                         max(b[2] for b in boxes), max(b[3] for b in boxes)]})
    merged = []
    for row in result:
        previous = merged[-1] if merged else None
        # A word split between the new body and the next model block must
        # reach the normal linguistic hyphen reviewer as one paragraph. We
        # only reunite span ownership here; no hyphen is removed locally.
        if previous and previous.get('_run_in_body') and row['type'] in {'text', 'paragraph'}:
            left_ids = [s for p in previous['parts'] for s in p['spans']]
            right_ids = [s for p in row['parts'] for s in p['spans']]
            if left_ids and right_ids:
                left, right = lookup[left_ids[-1]], lookup[right_ids[0]]
                a, b = left['bbox'], right['bbox']
                height = max(a[3]-a[1], b[3]-b[1])
                dy = (b[1]+b[3]-a[1]-a[3])/2
                title_box = merged[-2]['bbox'] if len(merged)>1 else previous['bbox']
                if (re.search(r'[A-Za-z][-\u00ad\u2010]\s*$',left['text'])
                        and re.match(r'\s*[a-z]',right['text'])
                        and left['line'] != right['line'] and .3*height < dy < 1.8*height
                        and abs(b[0]-title_box[0]) < .015 and b[0] < a[2]-.05
                        and abs(row['bbox'][2]-previous['bbox'][2]) < .04):
                    previous['parts'].extend(row['parts'])
                    x, y = previous['bbox'], row['bbox']
                    previous['bbox'] = [min(x[0],y[0]),min(x[1],y[1]),max(x[2],y[2]),max(x[3],y[3])]
                    continue
        merged.append(row)
    for row in merged:
        row.pop('_run_in_body',None)
    return merged
