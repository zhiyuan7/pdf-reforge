"""Page-note decisions for rendering source atoms without an edited-text projection."""
from book_pipeline.structure.section_review import split_source
from book_pipeline.structure.footnotes import classify_footnotes


def source_page_footnotes(index, exclusions=()):
    plan = split_source(index, dict(headings=[]))
    # Excluded source blocks cannot own either a note or a reference. This
    # prevents an original contents page from creating an invisible callout.
    plan['blocks'] = [b for b in plan['blocks']
                      if not any(e['lo'] < b['hi'] and b['lo'] < e['hi'] for e in exclusions)]
    notes = classify_footnotes(index, plan)['footnotes']['items']
    result = []
    for note in notes:
        item = {**note, 'anchor': 'book-'+note['id'],
                'reference_anchor': 'ref-'+note['id'],
                'source_lo': note['lo'], 'source_hi': note['hi'], 'insert_after': note['lo']}
        if note['status'] == 'matched':
            reference = note['reference']
            item['reference'] = {**reference, 'edited_lo': reference['lo'], 'edited_hi': reference['hi']}
            item['insert_after'] = reference['insert_after']
            item['marker_lo'] = note['lo']+note['marker']['start']
            item['marker_hi'] = note['lo']+note['marker']['end']
        result.append(item)
    return result


def footnote_review_items(index, notes, rendered_ids=()):
    """Expose unpaired or unreviewed page notes without guessing callouts.

    A translated ordinary digit cannot prove the position of a superscript.
    Keep those notes in the review queue, alongside detached unlabelled note
    fragments, instead of silently treating their ordinary body output as done.
    """
    rendered = set(rendered_ids)
    items = []
    for note in notes:
        if note['status'] == 'matched' and note['id'] in rendered:
            continue
        atoms = [a['id'] for a, _, _ in index.fragments(note['lo'], note['hi'])]
        items.append(dict(id=note['id'], page=note['page'], atoms=atoms,
            lo=note['lo'], hi=note['hi'], text=note['text'],
            marker=note['marker'], reference=note['reference'],
            reason=(note['reason'] if note['status'] != 'matched'
                    else 'matched_note_outside_reviewed_pages'),
            status='requires_original_page_comparison'))
    return items


def footnote_label_gaps(notes):
    """Flag an internal missing numeric label without inventing its note body."""
    from collections import defaultdict
    by_page = defaultdict(dict)
    for note in notes:
        marker = note.get('marker')
        if marker and marker['style'] == 'number':
            by_page[note['page']].setdefault(int(marker['number']), []).append(note['id'])
    issues = []
    for page, labels in sorted(by_page.items()):
        ordered = sorted(labels)
        for left, right in zip(ordered, ordered[1:]):
            if 1 < right-left <= 20:
                issues.append(dict(page=page, missing_labels=list(range(left+1, right)),
                    adjacent_note_ids=labels[left]+labels[right],
                    reason='gap_between_source_note_labels',
                    status='requires_original_page_comparison'))
    return issues
