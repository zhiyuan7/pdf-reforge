"""DeepSeek is the only translation backend; stale settings fail explicitly."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from book_pipeline.config import load_config, save
from book_pipeline.ingestion.translation import translation_client


class TranslationProviderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'config.json'

    def config(self, service=None, budget=None):
        config = load_config()
        if service is not None:
            config['translation_service'] = service
        if budget:
            config['budget'].update(budget)
        save(self.path, config)
        return load_config(self.path)

    def test_body_translation_uses_deepseek(self):
        config = self.config(dict(provider='deepseek', glossary={'loss':'损失'}))
        with patch('book_pipeline.ingestion.translation.DeepSeekClient') as factory:
            result = translation_client(config, Path(self.tmp.name)/'cache')
        factory.assert_called_once_with(config, Path(self.tmp.name)/'cache')
        self.assertIs(result, factory.return_value)

    def test_removed_backends_and_quota_options_are_rejected(self):
        for service in [dict(provider='removed-backend'),
                        dict(provider='deepseek', free_quota={'characters':100})]:
            with self.subTest(service=service), self.assertRaises(ValueError):
                self.config(service)

    def test_book_exemptions_are_explicit_exact_task_names(self):
        config = self.config(budget=dict(book_exempt_tasks=['translate-book-zh']))
        self.assertEqual(config['budget']['book_exempt_tasks'], ['translate-book-zh'])
        self.assertNotIn('book_exempt_tasks', load_config()['budget'])
        for names in ['translate-book-zh', [''], [3], ['same','same']]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.config(budget=dict(book_exempt_tasks=names))


if __name__ == '__main__':
    unittest.main()
