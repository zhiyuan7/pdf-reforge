"""Offline draft from verified source blocks; no model calls or quality promotion."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from book_pipeline.config import load_config,read,save,digest
from book_pipeline.application.pipeline import load_book
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.structure.headings import group_blocks,span_for
from book_pipeline.structure.recognized_headings import recognized_heading_registry
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.environment import doctor
from book_pipeline.publishing.compiler import compile_project

parser=argparse.ArgumentParser()
for key in ('pdf','source','config','output'):parser.add_argument('--'+key,type=Path,required=True)
parser.add_argument('--pages')
parser.add_argument('--title',required=True)
parser.add_argument('--author',default='')
parser.add_argument('--syntax-only',action='store_true')
parser.add_argument('--footnote-pages',help='Physical source pages with reviewed note roles/callouts')
parser.add_argument('--cross-figure-pages',help='Reviewed physical source pages allowing native sentence recovery across page and figure boundaries')
args=parser.parse_args()
cfg=load_config(args.config)
index=load_book(args.pdf,args.source)
# Validate editorial edits against the complete source before narrowing pages.
# Use the same exact-interval rules as saved-book rendering.
from book_pipeline.publishing.text_corrections import validate_corrections
corrections_path=args.source/'text_corrections.json'
corrections=validate_corrections(index,read(corrections_path)) if corrections_path.is_file() else []
review_inputs={str(corrections_path):digest(corrections_path)} if corrections_path.is_file() else {}
# Editorial typography is bound to the complete saved source. Validate before
# selecting pages, then pass only the selected atoms to the renderer.
from book_pipeline.publishing.reviewed_styles import validate_reviewed_styles
styles_path=args.source/'source_style_overrides.json'
source_styles=validate_reviewed_styles(index,read(styles_path),corrections) if styles_path.is_file() else {}
if styles_path.is_file():review_inputs[str(styles_path)]=digest(styles_path)
selected={int(v) for v in args.pages.split(',')} if args.pages else None
if selected:
    index=SourceIndex({**index.source,'atoms':[a for a in index.atoms if a['page']+1 in selected]})
corrections=[c for c in corrections if c['atom'] in index.ids]
exclusions=[]
toc_pages=set(cfg.get('toc_pages',[])) if not selected else set()
cfg['float_assets']=True
cfg.setdefault('start_page_levels',[1])
for block in group_blocks(index):
    lo,hi=index.span(span_for(index,block))
    if block['type'] in {'header','footer','page_number'} or block['page'] in toc_pages:
        exclusions.append(dict(lo=lo,hi=hi,reason='original_toc' if block['page'] in toc_pages else 'source_marginal'))
        continue
from book_pipeline.structure.running_headers import running_header_rows
running_headers=running_header_rows(index)
exclusions.extend(running_headers)
registry=recognized_heading_registry(index,toc_pages,running_headers=running_headers)
print(f'Draft source: {len(index.atoms)} atoms; {len(registry)} recognized headings',flush=True)
output=args.output.resolve()
if output.exists():raise ValueError('Use a new draft directory')
project=output/'latex'
project.mkdir(parents=True)
save(output/'source-headings.json',dict(method='recognized_source_title_blocks',headings=registry,
    excluded_running_headers=running_headers,
    semantic_enrichment='not_run',quality_status='not_reviewed'))
from book_pipeline.publishing.translation_prose_review import (translation_prose_issues,
    REVIEW_METHOD as TRANSLATION_PROSE_REVIEW_METHOD, REVIEW_LIMITS as TRANSLATION_PROSE_REVIEW_LIMITS)
save(output/'translation-prose-review.json', dict(source_middle_sha256=index.source['mineru_sha256'],
    method=TRANSLATION_PROSE_REVIEW_METHOD, status='candidates_require_original_page_comparison',
    limits=TRANSLATION_PROSE_REVIEW_LIMITS, items=translation_prose_issues(index, corrections),
    review_inputs=review_inputs, full_book_quality_passed=False))
from book_pipeline.publishing.formula_prose_review import formula_prose_issues, REVIEW_METHOD
save(output/'formula-prose-review.json',dict(source_middle_sha256=index.source['mineru_sha256'],
    method=REVIEW_METHOD,
    status='candidates_require_original_page_comparison',
    items=formula_prose_issues(index,corrections), applied_text_corrections=len(corrections),
    review_inputs=review_inputs, full_book_quality_passed=False))
from book_pipeline.publishing.native_script_review import native_script_issues, REVIEW_METHOD as SCRIPT_REVIEW_METHOD, REVIEW_LIMITS
save(output/'native-script-review.json',dict(source_middle_sha256=index.source['mineru_sha256'],
    method=SCRIPT_REVIEW_METHOD, status='candidates_require_original_page_comparison',
    items=native_script_issues(index,corrections), limits=REVIEW_LIMITS,
    review_inputs=review_inputs, full_book_quality_passed=False))
from book_pipeline.publishing.native_formula_review import native_formula_issues, REVIEW_METHOD as FORMULA_REVIEW_METHOD, REVIEW_LIMITS as FORMULA_REVIEW_LIMITS
save(output/'native-formula-review.json',dict(source_middle_sha256=index.source['mineru_sha256'],
    method=FORMULA_REVIEW_METHOD, status='candidates_require_original_page_comparison',
    items=native_formula_issues(index,corrections), limits=FORMULA_REVIEW_LIMITS,
    review_inputs=review_inputs, full_book_quality_passed=False))
from book_pipeline.publishing.index_review import index_review, REVIEW_METHOD as INDEX_REVIEW_METHOD
save(output/'index-review.json', dict(source_middle_sha256=index.source['mineru_sha256'],
    method=INDEX_REVIEW_METHOD, status='candidates_require_original_page_comparison',
    **index_review(index, corrections), review_inputs=review_inputs,
    full_book_quality_passed=False))
decisions=dict(corrections=corrections,joins=[],exclusions=exclusions,bold_spans=[],
    source_styles={a:runs for a,runs in source_styles.items() if a in index.ids})
from book_pipeline.publishing.source_footnotes import source_page_footnotes, footnote_review_items, footnote_label_gaps
reviewed=read(args.source/'manifest.json').get('reviewed_layout', {})
decisions['reviewed_equation_tag_atoms']=reviewed.get('equation_tag_atoms', [])
from book_pipeline.publishing.native_ink_review import native_mixed_ink_issues, REVIEW_METHOD as INK_REVIEW_METHOD
save(output/'native-ink-review.json',dict(source_middle_sha256=index.source['mineru_sha256'],
    method=INK_REVIEW_METHOD, status='candidates_require_original_page_comparison',
    items=native_mixed_ink_issues(index,corrections,source_styles,pages=reviewed.get('ink_pages', [])),
    review_inputs=review_inputs, full_book_quality_passed=False))
decisions['reviewed_ink_pages']=reviewed.get('ink_pages', [])
decisions['reviewed_prose_pages']=reviewed.get('prose_pages', [])
decisions['reviewed_numbered_label_pages']=reviewed.get('numbered_label_pages', [])
decisions['reviewed_prose_prefix_pages']=reviewed.get('prose_prefix_pages', [])
decisions['reviewed_figure_order_pages']=reviewed.get('figure_order_pages', [])
decisions['reviewed_vector_label_pages']=reviewed.get('vector_label_pages', [])
decisions['reviewed_prose_figure_queue_pages']=reviewed.get('prose_figure_queue_pages', [])
decisions['reviewed_cross_page_figure_order_pages']=reviewed.get('cross_page_figure_order_pages', [])
decisions['reviewed_formula_flow_pages']=reviewed.get('formula_flow_pages', [])
decisions['reviewed_captured_continuation_display_pages']=reviewed.get('captured_continuation_display_pages', [])
owners=reviewed.get('side_note_owners')
if owners:
    if owners.get('source_middle_sha256') != index.source['mineru_sha256']:
        raise ValueError('Reviewed margin-note ownership belongs to a different source revision')
    groups=set(index.groups)
    decisions['reviewed_side_note_owners']=[r for r in owners['rows'] if r['note_group'] in groups]
note_pages=({int(p) for p in args.footnote_pages.split(',')} if args.footnote_pages is not None
            else set(reviewed.get('footnote_pages', [])))
decisions['reviewed_cross_figure_pages']=([int(p) for p in args.cross_figure_pages.split(',')]
    if args.cross_figure_pages is not None else reviewed.get('cross_figure_pages', []))
decisions['reviewed_cross_figure_ocr_pages']=reviewed.get('cross_figure_ocr_pages', [])
all_notes=source_page_footnotes(index,exclusions)
decisions['page_footnotes']=[n for n in all_notes if n['status']=='matched' and n['page'] in note_pages]
save(output/'footnote-review.json',dict(source_middle_sha256=index.source['mineru_sha256'],
    status='candidates_require_original_page_comparison',
    reviewed_source_pages=sorted(note_pages),
    rendered_note_ids=[n['id'] for n in decisions['page_footnotes']],
    items=footnote_review_items(index,all_notes,[n['id'] for n in decisions['page_footnotes']]),
    missing_label_candidates=footnote_label_gaps(all_notes),
    full_book_quality_passed=False))
audit=write_project(index,decisions,registry,[],dict(title=args.title,author=args.author),cfg,project,
    heading_layout=dict(standalone_levels=[],centered_levels=[1],page_break_after_levels=[]),sample_mode=bool(selected))
save(output/'draft-scope.json',dict(source=str(args.source),source_pages=sorted(selected) if selected else list(range(1,index.source['source_page_count']+1)),
    source_units=audit['source_units'],source_coverage_complete=audit['coverage_complete'],quality_status='not_reviewed',
    translation_status=index.source.get('translation',{}).get('status','not_translated'),
    formula_review='pending',heading_source='recognized source blocks only',semantic_enrichment='not_run',
    review_inputs=review_inputs,applied_text_corrections=len(corrections),api_requests=0))
print('LaTeX written; compiling offline',flush=True)
result=compile_project(project,doctor(cfg,require_key=False),timeout=1800,syntax_only=args.syntax_only)
save(output/'compilation.json',result)
print(f"Compiled: {result['success']}; warnings: {len(result['warnings'])}",flush=True)
raise SystemExit(0 if result['success'] else 1)
