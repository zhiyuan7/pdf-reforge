"""Flag long repeated Chinese continuations for source comparison, never deletion.

A translator can complete an unfinished fragment with its neighbor's text.
Exact repetition is evidence for review only: the source may repeat itself.
"""
from difflib import SequenceMatcher
import re

from book_pipeline.ingestion.source import corrected_content
from book_pipeline.structure.headings import group_blocks

REVIEW_METHOD = 'adjacent_chinese_prose_suffix_overlap_v2_native_glossary_compounds'
REVIEW_LIMITS = dict(minimum_cjk_characters=24, maximum_group_characters=4096,
                     scope='Adjacent plain prose groups on the same or following page; '
                           'whitespace ignored; no automatic edits or quality decisions',
                     native_glossary_compounds='Mixed Latin/Chinese glossary names, matching '
                           'whole native compound counts and complete common boxes only; review candidates')


def translation_prose_issues(index, corrections=()):
    rows = []
    previous = None
    for group in group_blocks(index):
        atoms = [index.atoms[n] for n in group['indices']]
        # Structural, mathematical and image boundaries are opaque. Do not
        # concatenate text on opposite sides of a formula or across a figure.
        if (group['type'] not in {'text', 'paragraph'}
                or any(a['kind'] != 'text' or a.get('role') not in {'text', 'paragraph'}
                       for a in atoms)):
            previous = None
            continue
        text = re.sub(r'\s+', '', ''.join(corrected_content(a, corrections) for a in atoms))
        if not text or len(text) > REVIEW_LIMITS['maximum_group_characters']:
            previous = None
            continue
        if previous and 0 <= group['page']-previous[0]['page'] <= 1:
            left, before = previous
            matches = SequenceMatcher(None, before, text, autojunk=False).get_matching_blocks()
            tails = [m for m in matches if m.size and m.a+m.size == len(before)
                     and len(re.findall(r'[\u3400-\u9fff]', text[m.b:m.b+m.size]))
                     >= REVIEW_LIMITS['minimum_cjk_characters']]
            if tails:
                match = max(tails, key=lambda m: m.size)
                rows.append(dict(reason='possible_repeated_translated_continuation',
                    left_group=left['group'], right_group=group['group'],
                    source_pages=[left['page'], group['page']],
                    repeated_text=text[match.b:match.b+match.size],
                    normalized_left_interval=[match.a, match.a+match.size],
                    normalized_right_interval=[match.b, match.b+match.size],
                    status='requires_whole_original_paragraph_comparison'))
        previous = group, text
    from book_pipeline.publishing.native_glossary_review import native_glossary_compound_issues
    return rows + native_glossary_compound_issues(index, corrections)
