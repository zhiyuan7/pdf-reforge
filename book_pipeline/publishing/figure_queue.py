"""Place a bounded final figure and its explanation after older floats."""
from book_pipeline.structure.headings import valid_box
from book_pipeline.structure.numbered import CAPTION_ROLES


def prose_figure_breaks(index, floats, followers, exclusions=(), barriers=(),
                        changed=(), *, pages=()):
    """Use reviewed source-order proofs to avoid an isolated final float.

    Only a complete lower-page figure followed by a smaller figure on the
    next reviewed page qualifies. The latter must have a short, separate
    native explanation already proven to belong below it. Unknown intervening
    ink, captured units, edits and semantic boundaries keep normal floating.
    """
    result = []
    proofs = {(r['lo'], r['hi']): r for r in followers
              if r.get('method') == 'reviewed_source_figure_before_prose'}
    ordered = sorted(floats.items(), key=lambda row: row[1][0])
    for (previous, (a, b, kind)), (group, (lo, hi, next_kind)) in zip(ordered, ordered[1:]):
        proof = proofs.get((lo, hi))
        if kind != 'figure' or next_kind != 'figure' or not proof:
            continue
        if b > lo or any(not any(r['lo'] <= index.prefix[index.ids[v['id']]]+s
                and index.prefix[index.ids[v['id']]]+e <= r['hi'] for r in exclusions)
                for v, s, e in index.fragments(b, lo)):
            continue
        before = [v for v, _, _ in index.fragments(a, b)]
        current = [v for v, _, _ in index.fragments(lo, hi)]
        if (not before or not current or len({v['page'] for v in before}) != 1
                or len({v['page'] for v in current}) != 1
                or current[0]['page'] != before[0]['page']+1
                or not {before[0]['page']+1, current[0]['page']+1} <= set(pages)
                or any(not valid_box(v.get('bbox')) or v.get('recovery_issue')
                       or v.get('source_panel') or v['id'] in changed
                       or v['kind'] != 'image' and v['role'] not in CAPTION_ROLES
                       for v in before+current)
                or not all(any(v['kind']=='image' for v in part)
                           and any(v['role'] in CAPTION_ROLES for v in part)
                           for part in (before,current))
                or max(v['bbox'][3] for v in before) < .6
                or max(v['bbox'][3] for v in current)-min(v['bbox'][1] for v in current) > .45
                or sum(len(v['content']) for v in current if v['kind']!='image') > 1200):
            continue
        first = index.atoms[index.ids[proof['following']]]
        following = [index.atoms[n] for n in index.groups[first['group']]]
        end = index.prefix[max(index.groups[first['group']])+1]
        if (any(v['page'] != current[0]['page'] or v['kind'] not in {'text','math'}
                or v['role'] not in {'text','paragraph'} or v.get('extraction_method') != 'native'
                or not valid_box(v.get('bbox')) or v['id'] in changed
                or v.get('source_panel') or v.get('recovery_issue') for v in following)
                or sum(len(v['content']) for v in following) > 700
                or max(v['bbox'][3] for v in following)-min(v['bbox'][1] for v in following) > .18
                or any(b <= p < end for p in barriers)):
            continue
        result.append(dict(method='reviewed_figure_queue_before_prose',lo=lo,hi=hi,
            previous_group=previous,group=group,following=first['id'],
            following_range=[index.prefix[index.ids[first['id']]],end],
            source_pages=[before[0]['page']+1,current[0]['page']+1]))
    return result


def captured_formula_figure_breaks(index, floats, wrapped, exclusions=(),
                                   continuations=(), barriers=(), changed=(), *, pages=()):
    """Avoid flushing two queued figures onto separate, mostly empty pages.

    The following measured prose/note/display unit already drains its floats.
    Drain the older figure and start the last one in place, so it can share
    that unit's text page. Only reviewed consecutive pages and complete figure
    intervals qualify. Never skip unknown prose or infer note ownership.
    """
    ignored = [*exclusions, *(dict(zip(('lo', 'hi'), r['moved_range']))
        for r in continuations if r.get('method') in {
            'native_sentence_across_pages', 'native_sentence_across_figures'})]

    def empty(lo, hi):
        return lo <= hi and all(any(r['lo'] <= index.prefix[index.ids[a['id']]]+s
            and index.prefix[index.ids[a['id']]]+e <= r['hi'] for r in ignored)
            for a, s, e in index.fragments(lo, hi))

    result = []
    ordered = sorted(floats.items(), key=lambda row: row[1][0])
    for (previous, (a, b, kind)), (group, (lo, hi, next_kind)) in zip(ordered, ordered[1:]):
        if kind != 'figure' or next_kind != 'figure' or not empty(b, lo):
            continue
        before = [v for v, _, _ in index.fragments(a, b)]
        current = [v for v, _, _ in index.fragments(lo, hi)]
        if (not before or not current or len({v['page'] for v in before}) != 1
                or len({v['page'] for v in current}) != 1
                or current[0]['page'] != before[0]['page']+1
                or not {before[0]['page']+1, current[0]['page']+1} <= set(pages)
                or not all(any(v['kind']=='image' for v in part) for part in (before,current))
                or sum(len(v['content']) for v in current if v['kind']!='image') > 1200
                or max((v['bbox'][3] for v in current if valid_box(v.get('bbox'))),default=1)
                   -min((v['bbox'][1] for v in current if valid_box(v.get('bbox'))),default=0) > .6
                or any(v['kind'] != 'image' and v['role'] not in CAPTION_ROLES
                       or not valid_box(v.get('bbox')) or v.get('recovery_issue')
                       or v.get('source_panel') or v['id'] in changed for v in before+current)):
            continue
        for row in wrapped:
            if (row.get('method') not in {'explicit_geometric_side_note', 'native_small_font_side_note'}
                    or not row.get('following_range') or not row.get('note_ranges')
                    or row.get('page') != current[0]['page']+1
                    or not empty(hi, row['lo'])
                    or any(v['id'] in changed for v,_,_ in index.fragments(row['lo'],row['hi']))
                    or any(b <= p < row['hi'] for p in barriers)):
                continue
            main = [v for v, _, _ in index.fragments(*row['main_range'])]
            display = [v for v, _, _ in index.fragments(*row['following_range'])]
            if (not main or not display
                    or not index.text(*row['main_range']).rstrip().endswith((':', '：'))
                    or any(v['kind'] not in {'text','math'} or v['role'] not in {'text','paragraph'}
                           for v in main)
                    or any(v['kind'] != 'display_math' or v['role'] != 'equation' for v in display)
                    or any(v['page'] != current[0]['page'] or v['id'] in changed
                           or v.get('source_panel') or v.get('recovery_issue')
                           for v in main+display)):
                continue
            result.append(dict(method='reviewed_figure_queue_before_captured_formula',
                lo=lo, hi=hi, previous_group=previous, group=group,
                following_range=row['main_range'], display_range=row['following_range'],
                source_pages=[before[0]['page']+1, current[0]['page']+1]))
            break
    return result
