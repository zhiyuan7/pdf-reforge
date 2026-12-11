"""Request review when a glossary head noun intrudes into a native compound."""
from pathlib import Path
import re

from book_pipeline.ingestion.source import corrected_content
from book_pipeline.publishing.native_lateral import native_groups


def native_glossary_compound_issues(index, corrections=()):
    """Use complete native phrases, never infer deletions from Chinese alone.

    A glossary can expand a name into 'Name模型', then translate 'Name layer'
    as 'Name模型层'. Some such compounds are legitimate. Matching counts only
    establish a review candidate, not an editorial change or quality decision.
    Math, disjoint boxes, clipped text and ambiguous competing phrases abstain.
    """
    source = index.source.get('source_pdf')
    glossary = index.source.get('translation', {}).get('glossary', {})
    if not source or not Path(source).is_file() or not isinstance(glossary, dict):
        return []
    heads = {'模型': 'model', '算法': 'algorithm', '网络': 'network',
             '函数': 'function', '方法': 'method', '分类器': 'classifier'}
    compounds = {'层': 'layers?', '架构': 'architectures?',
                 '编码器': 'encoders?', '解码器': 'decoders?'}
    terms = []
    for english, chinese in glossary.items():
        if not isinstance(english, str) or not isinstance(chinese, str):
            continue
        for head, noun in heads.items():
            name = chinese[:-len(head)] if chinese.endswith(head) else ''
            if (re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name)
                    and english.casefold() == name.casefold()):
                terms.append((english, chinese, noun))
    if not terms:
        return []
    groups = [g for g in native_groups(index)
              if all(a['kind'] == 'text' and a['role'] in {
                  'text', 'paragraph', 'paragraph_title', 'doc_title', 'image_caption', 'chart_caption'}
                     and a.get('bbox') == g['atoms'][0].get('bbox') for a in g['atoms'])]
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for group in groups:
            if not 0 <= group['page'] < len(pdf):
                continue
            text = ''.join(corrected_content(a, corrections) for a in group['atoms'])
            candidates = [(english, chinese, noun, zh, en)
                          for english, chinese, noun in terms for zh, en in compounds.items()
                          if chinese+zh in text]
            if not candidates:
                continue
            page = pdf[group['page']]
            box = pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                                    for n, v in enumerate(group['bbox'])))
            lines = [l for b in page.get_text('dict')['blocks'] for l in b.get('lines', [])
                     if box.intersects(pymupdf.Rect(l['bbox']))]
            if not lines or any(tuple(l.get('dir', (1, 0))) != (1, 0)
                                or not (box+(-.8, -.8, .8, .8)).contains(pymupdf.Rect(l['bbox']))
                                for l in lines):
                continue
            original = ' '.join(''.join(s['text'] for s in l['spans']) for l in lines)
            for english, chinese, noun, zh, en in candidates:
                prefix = r'(?<![A-Za-z0-9_-])'+re.escape(english)+r'\s+'
                matches = re.findall(prefix+en+r'\b', original, re.I)
                if (len(matches) != text.count(chinese+zh)
                        or re.search(prefix+noun+r's?\s+'+en+r'\b', original, re.I)):
                    continue
                rows.append(dict(reason='possible_glossary_head_inside_native_compound',
                    group=group['group'], source_page=group['page']+1,
                    glossary_translation=chinese, quote=chinese+zh,
                    original_phrases=matches, original_context=original,
                    status='requires_complete_translation_and_original_paragraph_review'))
    return rows
