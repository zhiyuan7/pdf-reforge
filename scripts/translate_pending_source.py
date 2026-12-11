"""Complete an explicit pending list; the caller must hold its workflow lock.

Use --offline to export a complete verified checkpoint without an API client.
The original PDF SHA remains the budget identity across providers and excerpts.
"""
from pathlib import Path
from collections import defaultdict, deque
from copy import deepcopy
import argparse
import os
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_pipeline.config import read, save, digest, fingerprint, load_config
from book_pipeline.ingestion.translation import (Translator, text_leaves, pack_inline_math,
    unpack_inline_math, author_names_only, is_url_only, PROMPT, METHOD)
from book_pipeline.ingestion.source import safe_asset
from book_pipeline.ai.client import DeepSeekClient


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--pdf', required=True, type=Path)
    parser.add_argument('--offline', action='store_true', help='Require a complete checkpoint; never create an API client')
    args = parser.parse_args(argv)
    for name in ('source', 'output', 'pdf', 'config'):
        setattr(args, name, getattr(args, name).resolve())
    pdf = args.pdf
    if args.source.resolve() == args.output.resolve():
        raise ValueError('The reviewed source must remain immutable')
    manifest = read(args.source/'manifest.json')
    if manifest['input_sha256'] != digest(pdf) or manifest.get('middle_sha256') != digest(args.source/'middle_json.json'):
        raise ValueError('Reviewed source PDF or middle SHA mismatch')
    pending_path = args.source/'translation-pending.json'
    pending = read(pending_path)['items']
    if len({r['id'] for r in pending}) != len(pending):
        raise ValueError('Duplicate pending translation IDs')
    middle = read(args.source/'middle_json.json')
    lookups = defaultdict(deque)
    for row in pending:
        lookups[(row['page'], row['original'])].append(row)
    targets, changed_blocks = {}, {}
    for pi, page in enumerate(middle['pages']):
        for bi, original in enumerate(page['blocks']):
            block = deepcopy(original)
            pack_inline_math(block)
            matched = False
            for node in text_leaves(block):
                queue = lookups.get((page['page_idx']+1, node['content']))
                if queue:
                    row = queue.popleft()
                    targets[row['id']] = node
                    matched = True
            if matched:
                changed_blocks[(pi, bi)] = block
    missing = [r['id'] for q in lookups.values() for r in q]
    if missing:
        raise ValueError('Pending text does not match reviewed source: '+str(missing))
    print(f'Exact pending matches: {len(targets)}/{len(pending)}; '
          f'{sum(len(r["original"]) for r in pending)} source characters', flush=True)
    if args.dry_run:
        raise SystemExit(0)

    cfg = load_config(args.config)
    cfg['_budget_job_id'] = digest(pdf)
    if cfg['translation_service']['provider'] != 'deepseek':
        raise ValueError('Pending completion requires the configured DeepSeek provider')
    legacy_signature = fingerprint(dict(source=digest(args.source/'middle_json.json'),
        pending=digest(pending_path), pdf=cfg['_budget_job_id'], prompt=PROMPT,
        model=cfg['model'], url=cfg['base_url'], glossary=cfg['translation_service']['glossary']))
    signature = fingerprint(dict(source_signature=legacy_signature, translation_method=METHOD,
                                 thinking=cfg['thinking'], max_tokens=cfg['max_tokens']))
    checkpoint_path = args.output/'pending_translation_checkpoint.json'
    client = None
    translator = Translator(client, cfg['translation_service']['glossary'],
                            seen=cfg['translation_service']['glossary'])
    rows = []
    if checkpoint_path.exists():
        record = read(checkpoint_path)
        saved = record['checkpoint']
        # The original launcher saved complete v13 checkpoints without method
        # or generation settings. Accept only that known completed format,
        # under its original settings; it never enters the request loop.
        legacy_complete = (METHOD == 'zh_source_translation_terms_v13'
            and cfg['thinking'] == 'disabled' and cfg['max_tokens'] == 8192
            and len(saved['rows']) == len(pending) and saved['signature'] == legacy_signature)
        if record['sha256'] != fingerprint(saved) or not (saved['signature'] == signature or legacy_complete):
            raise ValueError('Pending checkpoint SHA or source/configuration signature mismatch')
        rows = saved['rows']
        translator.glossary = saved['glossary']
        translator.seen = set(saved['seen'])
        if [r['id'] for r in rows] != [r['id'] for r in pending[:len(rows)]]:
            raise ValueError('Pending checkpoint rows are not an exact ordered prefix')
        for old, saved_row in zip(pending, rows):
            if old['original'] != saved_row['original']:
                raise ValueError('Pending checkpoint original text mismatch')
            targets[old['id']]['content'] = saved_row['translated']
    else:
        if (args.output/'manifest.json').exists():
            raise ValueError('Existing completion has no verified checkpoint')
    remaining = pending[len(rows):]
    if remaining and args.offline:
        raise ValueError('Offline recovery requires a complete checkpoint')
    if remaining:
        client = DeepSeekClient(cfg, args.output/'cache')
        translator.client = client
    while remaining:
        batch, size = [], 0
        for row in remaining:
            if batch and size + len(row['original']) > 4500:
                break
            batch.append(row)
            size += len(row['original'])
        local = {r['id']:r['original'] for r in batch
                 if author_names_only(r['original']) or is_url_only(r['original'])}
        request = [dict(id=r['id'], text=r['original'], role=r['role'], annotate=r['role']!='index')
                   for r in batch if r['id'] not in local]
        translated = {**local, **translator.translate(request)}
        for row in batch:
            text = translated[row['id']]
            targets[row['id']]['content'] = text
            rows.append({**row, 'translated':text,
                         'provider':'local_identity' if row['id'] in local else 'deepseek'})
        saved = dict(signature=signature, rows=rows, glossary=translator.glossary,
                     seen=sorted(translator.seen))
        save(checkpoint_path, dict(checkpoint=saved, sha256=fingerprint(saved)))
        save(args.output/'translation_progress.json', dict(completed=len(rows), total=len(pending),
            provider='deepseek', source=str(args.source), full_book_quality_passed=False))
        print(f'Pending translation: {len(rows)}/{len(pending)}', flush=True)
        remaining = pending[len(rows):]

    for (pi, bi), block in changed_blocks.items():
        unpack_inline_math(block)
        middle['pages'][pi]['blocks'][bi] = block

    def assets(node):
        if isinstance(node, list):
            for child in node:
                assets(child)
        elif isinstance(node, dict):
            if node.get('image_path'):
                original = Path(safe_asset(args.source, node['image_path']))
                target = args.output/'assets'/original.relative_to(args.source)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and digest(target) != digest(original):
                    raise ValueError('Existing completion asset SHA mismatch: '+str(target))
                if not target.exists():
                    try:
                        os.link(original, target)
                    except OSError:
                        shutil.copy2(original, target)
                node['image_path'] = str(target.relative_to(args.output))
            for key, child in node.items():
                if key != 'image_path':
                    assets(child)

    assets(middle)
    manifest = read(args.source/'manifest.json')
    translation = deepcopy(manifest.get('translation', {}))
    providers = list(dict.fromkeys(p for p in
        [*(translation.get('providers') or [translation.get('provider')]), 'deepseek']
        if p and p != 'mixed'))
    translation.update(provider='mixed' if len(providers)>1 else 'deepseek', providers=providers,
        status='text_translation_completed_semantic_review_pending', pending_nodes=0,
        pending_pages=[], held_unicode_nodes=0, pending_completion_checkpoint=str(checkpoint_path),
        pending_completion_checkpoint_sha256=digest(checkpoint_path),
        reviewed_predecessor=str(args.source), glossary=translator.glossary,
        quality_status='not_accepted')
    if client is not None:
        translation['usage_pending_completion'] = client.ledger.summary()
    translation['completion_recovery_api_requests'] = 0 if client is None else 'see_usage_ledger'
    save(args.output/'middle_json.json', middle)
    save(args.output/'translation-pending.json', dict(status='translated_semantic_review_pending', items=[]))
    save(args.output/'translation-review-pending.json', dict(status='semantic_review_pending', items=rows))
    save(args.output/'manifest.json', {**manifest, 'translation':translation,
        'middle_sha256':digest(args.output/'middle_json.json'), 'full_book_quality_passed':False})
    print('Explicit pending text translated; semantic and PDF review remain.', flush=True)


if __name__ == '__main__':
    main()
