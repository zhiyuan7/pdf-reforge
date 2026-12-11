"""Checkpoint export must preserve reviewed text and never repeat paid work."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from book_pipeline.config import digest, fingerprint, load_config, read, save
from book_pipeline.ingestion.translation import PROMPT, METHOD
from scripts.translate_pending_source import main


class PendingTranslationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdf = self.root/'book.pdf'
        self.pdf.write_bytes(b'original-book-identity')
        self.source, self.output = self.root/'reviewed', self.root/'completed'
        self.source.mkdir()
        (self.source/'figure.png').write_bytes(b'original-figure')
        middle = dict(pages=[dict(page_idx=0, blocks=[
            dict(index=0, type='text', content='人工审校正文。'),
            dict(index=1, type='text', content='If x is positive, then y is positive.'),
            dict(index=2, type='image_body', image_path='figure.png')])])
        save(self.source/'middle_json.json', middle)
        save(self.source/'manifest.json', dict(input_sha256=digest(self.pdf),
            middle_sha256=digest(self.source/'middle_json.json'), full_book_quality_passed=True,
            reviewed_layout=dict(cross_figure_pages=[1]),
            translation=dict(provider='historical_translator', previous_checkpoint='old-checkpoint')))
        self.pending = [dict(id='t1', page=1, role='text',
            original=middle['pages'][0]['blocks'][1]['content'])]
        save(self.source/'translation-pending.json', dict(items=self.pending))
        self.config = load_config()
        self.config.update(thinking='disabled',max_tokens=8192)
        self.config['translation_service'].update(provider='deepseek', glossary={})
        self.config_path = self.root/'config.json'
        save(self.config_path, self.config)
        self.rows = [{**self.pending[0], 'translated':'若 x 为正，则 y 为正。'}]
        self.checkpoint()
        self.before = {p:p.read_bytes() for p in self.source.iterdir()}
        self.client = patch('scripts.translate_pending_source.DeepSeekClient',
                            side_effect=AssertionError('Must never create an API client'))
        self.client.start()
        self.addCleanup(self.client.stop)

    def checkpoint(self):
        signature = fingerprint(dict(source=digest(self.source/'middle_json.json'),
            pending=digest(self.source/'translation-pending.json'), pdf=digest(self.pdf),
            prompt=PROMPT, model=self.config['model'], url=self.config['base_url'],
            glossary=self.config['translation_service']['glossary']))
        signature = fingerprint(dict(source_signature=signature, translation_method=METHOD,
                                     thinking=self.config['thinking'], max_tokens=self.config['max_tokens']))
        saved = dict(signature=signature, rows=self.rows, glossary={}, seen=[])
        save(self.output/'pending_translation_checkpoint.json',
             dict(checkpoint=saved, sha256=fingerprint(saved)))

    def run_export(self):
        with redirect_stdout(io.StringIO()):
            main(['--pdf',str(self.pdf), '--source',str(self.source), '--output',str(self.output),
                  '--config',str(self.config_path), '--offline'])

    def test_complete_checkpoint_exports_repeated_metadata_without_paid_client(self):
        self.run_export()
        manifest = read(self.output/'manifest.json')
        self.assertFalse(manifest['full_book_quality_passed'])
        self.assertEqual(manifest['reviewed_layout'], dict(cross_figure_pages=[1]))
        self.assertEqual(manifest['translation']['previous_checkpoint'], 'old-checkpoint')
        self.assertEqual(manifest['translation']['completion_recovery_api_requests'], 0)
        blocks = read(self.output/'middle_json.json')['pages'][0]['blocks']
        self.assertEqual(blocks[0]['content'], '人工审校正文。')
        self.assertEqual(blocks[1]['content'], self.rows[0]['translated'])
        self.assertEqual((self.output/blocks[2]['image_path']).read_bytes(), b'original-figure')
        self.assertEqual({p:p.read_bytes() for p in self.before}, self.before)
        self.assertEqual(manifest['middle_sha256'], digest(self.output/'middle_json.json'))
        self.assertEqual(read(self.output/'translation-review-pending.json')['items'], self.rows)
        self.assertEqual(read(self.output/'translation-pending.json')['items'], [])
        # Retry after an export failure is deterministic and stays offline.
        prior = (self.output/'middle_json.json').read_bytes()
        self.run_export()
        self.assertEqual((self.output/'middle_json.json').read_bytes(), prior)

    def test_relative_cli_paths_preserve_asset_and_checkpoint_identity(self):
        previous=Path.cwd()
        try:
            os.chdir(self.root)
            with redirect_stdout(io.StringIO()):
                main(['--pdf','book.pdf','--source','reviewed','--output','completed',
                      '--config','config.json','--offline'])
        finally:
            os.chdir(previous)
        result=read(self.output/'manifest.json')
        self.assertEqual(result['input_sha256'],digest(self.pdf))
        self.assertEqual(result['middle_sha256'],digest(self.output/'middle_json.json'))
        self.assertEqual((self.output/'assets/figure.png').read_bytes(),b'original-figure')

    def test_partial_resume_only_requests_remaining_rows_under_original_sha(self):
        middle=read(self.source/'middle_json.json')
        middle['pages'][0]['blocks'].append(dict(index=3,type='text',content='Second unfinished paragraph.'))
        save(self.source/'middle_json.json',middle)
        manifest=read(self.source/'manifest.json')
        manifest['middle_sha256']=digest(self.source/'middle_json.json')
        save(self.source/'manifest.json',manifest)
        self.pending.append(dict(id='t2',page=1,role='text',original='Second unfinished paragraph.'))
        save(self.source/'translation-pending.json',dict(items=self.pending))
        self.checkpoint()  # First row already paid and saved; only t2 remains.
        client=Mock()
        client.ledger.summary.return_value={'calls':1}
        with patch('scripts.translate_pending_source.DeepSeekClient',return_value=client) as factory, \
             patch('scripts.translate_pending_source.Translator.translate',return_value={'t2':'第二个待译段落。'}) as translate, \
             redirect_stdout(io.StringIO()):
            main(['--pdf',str(self.pdf),'--source',str(self.source),'--output',str(self.output),
                  '--config',str(self.config_path)])
        sent=translate.call_args.args[0]
        self.assertEqual([r['id'] for r in sent],['t2'])
        config=factory.call_args.args[0]
        self.assertEqual(config['_budget_job_id'],digest(self.pdf))
        self.assertEqual(config['budget'],self.config['budget'])
        saved=read(self.output/'pending_translation_checkpoint.json')['checkpoint']['rows']
        self.assertEqual(saved[0],self.rows[0])
        self.assertEqual(saved[1]['translated'],'第二个待译段落。')
        self.assertEqual(read(self.output/'manifest.json')['translation']['previous_checkpoint'],'old-checkpoint')

    def test_generation_settings_and_method_changes_invalidate_checkpoint(self):
        for field,value in (('thinking','enabled'),('max_tokens',4096)):
            changed={**self.config,field:value}
            save(self.config_path,changed)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'signature mismatch'):
                self.run_export()
        save(self.config_path,self.config)
        with patch('scripts.translate_pending_source.METHOD','future-incompatible-protection'), \
             self.assertRaisesRegex(ValueError,'signature mismatch'):
            self.run_export()

    def test_changed_context_prompt_rejects_checkpoint_without_export_or_api(self):
        checkpoint = self.output/'pending_translation_checkpoint.json'
        before = checkpoint.read_bytes()
        with patch('scripts.translate_pending_source.PROMPT', PROMPT+'\nResolve pronouns in context.'), \
             self.assertRaisesRegex(ValueError, 'signature mismatch'):
            self.run_export()
        self.assertEqual(checkpoint.read_bytes(), before)
        self.assertFalse((self.output/'manifest.json').exists())
        self.assertTrue(all(path.read_bytes() == content for path, content in self.before.items()))

    def test_only_complete_known_legacy_checkpoint_can_recover_without_requests(self):
        path=self.output/'pending_translation_checkpoint.json'
        record=read(path)
        legacy=fingerprint(dict(source=digest(self.source/'middle_json.json'),
            pending=digest(self.source/'translation-pending.json'),pdf=digest(self.pdf),prompt=PROMPT,
            model=self.config['model'],url=self.config['base_url'],
            glossary=self.config['translation_service']['glossary']))
        saved=record['checkpoint'];saved['signature']=legacy
        save(path,dict(checkpoint=saved,sha256=fingerprint(saved)))
        before=path.read_bytes()
        with self.assertRaisesRegex(ValueError,'signature mismatch'):
            self.run_export()
        # Recovery is deliberately bound to the original protection policy;
        # a newer translator must not adopt an unsigned legacy checkpoint.
        with patch('scripts.translate_pending_source.METHOD','zh_source_translation_terms_v13'):
            self.run_export()
        self.assertEqual(path.read_bytes(),before)
        saved['rows']=[]
        save(path,dict(checkpoint=saved,sha256=fingerprint(saved)))
        with patch('scripts.translate_pending_source.METHOD','zh_source_translation_terms_v13'), \
             self.assertRaisesRegex(ValueError,'signature mismatch'):
            self.run_export()

    def test_changed_output_asset_cannot_be_silently_reused(self):
        self.run_export()
        path=self.output/'assets'/'figure.png'
        path.unlink()  # Leave the predecessor's hard-linked original untouched.
        path.write_bytes(b'corrupt-output-asset')
        with self.assertRaisesRegex(ValueError, 'asset SHA mismatch'):
            self.run_export()
        self.assertEqual((self.source/'figure.png').read_bytes(), b'original-figure')

    def test_incomplete_checkpoint_stops_before_writing_source(self):
        self.rows = []
        self.checkpoint()
        with self.assertRaisesRegex(ValueError, 'complete checkpoint'):
            self.run_export()
        self.assertFalse((self.output/'middle_json.json').exists())

    def test_tampered_checkpoint_is_rejected(self):
        path = self.output/'pending_translation_checkpoint.json'
        value = read(path)
        value['checkpoint']['rows'][0]['translated'] = '篡改'
        save(path,value)
        with self.assertRaises(ValueError):
            self.run_export()
        self.assertFalse((self.output/'manifest.json').exists())

    def test_changed_reviewed_source_invalidates_checkpoint(self):
        path = self.source/'middle_json.json'
        value = read(path)
        value['pages'][0]['blocks'][0]['content'] = '新人工审校正文。'
        save(path,value)
        manifest = read(self.source/'manifest.json')
        manifest['middle_sha256'] = digest(path)
        save(self.source/'manifest.json',manifest)
        with self.assertRaises(ValueError):
            self.run_export()

    def test_changed_pdf_rejects_original_book_identity(self):
        self.pdf.write_bytes(b'other-book')
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            self.run_export()

    def test_pending_must_match_reviewed_text_exactly(self):
        save(self.source/'translation-pending.json', dict(items=[{**self.pending[0], 'original':'Unknown text'}]))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.run_export()


if __name__ == '__main__':
    unittest.main()
