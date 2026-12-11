"""Check translated index names and cross references without rewriting them."""
from collections import defaultdict

from book_pipeline.ingestion.source import corrected_content
from book_pipeline.ingestion.native_index import REFERENCE, TRANSLATED_REFERENCE, TRANSLATED_LOCATORS

REVIEW_METHOD = 'index_names_and_cross_references_v1'
_LOCATORS = TRANSLATED_LOCATORS


def index_term(text):
    return _LOCATORS.sub('', text).strip()


def index_review(index, corrections=()):
    """Resolve exact source keys in their hierarchy and report name conflicts.

    Same spelling and locators suggest the same concept, but still require
    review. Never infer a target from a prefix or a different parent context.
    English keys remain case sensitive. Current validated corrections apply.
    """
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    entries = []
    for atom in index.atoms:
        meta = atom.get('source_index')
        if atom['kind'] != 'text' or not meta:
            continue
        entries.append(dict(atom=atom['id'], page=atom['page']+1,
            original=meta['original_text'], text=corrected_content(atom, edits[atom['id']]),
            ancestors=meta['ancestors'], locator=meta['locator']))
    by_original, by_term = defaultdict(list), defaultdict(list)
    for row in entries:
        by_original[row['original']].append(row)
        if not REFERENCE.fullmatch(row['original']):
            by_term[index_term(row['original'])].append(row)
    conflicts = [dict(original=key, entries=rows) for key, rows in by_original.items()
                 if len({r['text'] for r in rows}) > 1]
    references = []
    for row in entries:
        match = REFERENCE.fullmatch(row['original'])
        if not match:
            continue
        target = match[3]
        candidates = by_term.get(target, [])
        scoped = [r for r in candidates if r['ancestors'] == row['ancestors']]
        if not scoped:
            scoped = [r for r in candidates if not r['ancestors']]
        names = {index_term(r['text']) for r in scoped}
        translated = TRANSLATED_REFERENCE.fullmatch(row['text'])
        reasons = []
        if not scoped:
            reasons.append('source_target_missing_in_scope')
        elif len(names) != 1:
            reasons.append('target_translation_ambiguous')
        if not translated:
            reasons.append('translated_reference_boundary_missing')
        else:
            if translated[2] != ('另见' if match[2] else '见'):
                reasons.append('reference_relation_changed')
            if len(names) == 1 and translated[3] not in names:
                reasons.append('target_name_mismatch')
            if translated[1] == translated[3] and match[1] != target:
                reasons.append('translated_alias_collision')
        references.append(dict(**row, target=target, target_entries=scoped,
            target_names=sorted(names), reasons=reasons))
    return dict(entry_count=len(entries), conflicting_translations=conflicts,
                cross_references=references)
