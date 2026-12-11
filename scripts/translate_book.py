"""Translate a verified English source to a separate resumable DeepSeek source.

The caller coordinates with any other work on this book using workflow.lock.
Neither the English source nor existing translated/editorial versions change.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_pipeline.config import digest, load_config, read, save
from book_pipeline.ingestion.translation import translate_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pdf', 'source', 'output', 'config'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    config['_budget_job_id'] = digest(args.pdf)
    source = read(args.source/'manifest.json')
    if source.get('translation'):
        raise ValueError('Full retranslation requires the original English source')
    if source.get('middle_sha256') != digest(args.source/'middle_json.json'):
        raise ValueError('English source content differs from its verified manifest')
    def progress(label, done, total):
        save(args.output/'job-progress.json', dict(status='translating', completed=done,
             total=total, provider='deepseek', full_book_quality_passed=False))
        print(f'{label}: {done}/{total}', flush=True)
    try:
        output = translate_source(args.pdf, args.source, args.output, config, progress)
    except Exception as error:
        # API exception text can contain credentials; keep only the error type.
        save(args.output/'job-status.json', dict(status='stopped_checkpoints_preserved',
             error_type=type(error).__name__, full_book_quality_passed=False))
        raise
    if output.resolve() != args.output.resolve():
        raise ValueError('Source did not produce a translated derivative')
    save(args.output/'job-status.json', dict(status='translated_semantic_layout_review_pending',
         provider='deepseek', source=str(output), full_book_quality_passed=False))
    print('DeepSeek full translation completed; semantic and layout review remain.', flush=True)


if __name__ == '__main__':
    main()
