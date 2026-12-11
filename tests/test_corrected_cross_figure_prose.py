from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from book_pipeline.config import load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.latex import write_project
from tests import test_cross_figure_prose as fixtures


class CorrectedCrossFigureProseTests(TestCase):
    def test_only_an_exact_reviewed_duplicate_name_deletion_keeps_cross_figure_flow(self):
        for replacement in ['', 'q']:
            with self.subTest(replacement=replacement),TemporaryDirectory() as name:
                root=Path(name);index=fixtures.CrossFigureProseTests().source(root)
                left=index.atoms[0];left.update(content='模型f',length=3)
                formula=dict(left,id='math',kind='math',content='f[x]',length=4)
                tail=dict(left,id='tail',content='可以理解为',length=5)
                index=SourceIndex(dict(index.source,atoms=[left,formula,tail,*index.atoms[1:]]))
                before=deepcopy(index.source)
                correction=dict(atom='left',start_offset=2,end_offset=3,expected='f',replacement=replacement)
                audit=write_project(index,dict(corrections=[correction],joins=[],exclusions=[],bold_spans=[],
                    reviewed_cross_figure_pages=[1,2,3]),[],[],dict(title='Reviewed continuation',author=''),
                    load_config(),root/'latex',sample_mode=True)
                self.assertTrue(audit['coverage_complete'])
                rows=[r for r in audit['source_order_layout'] if r['method']=='native_sentence_across_figures']
                self.assertEqual(len(rows),int(replacement==''))
                self.assertEqual(index.source,before)
                tex='\n'.join(p.read_text() for p in (root/'latex/chapters').glob('*.tex'))
                if rows:
                    self.assertLess(tex.index('source-right'),tex.index('source-figure'))
                    self.assertNotIn('模型f',tex)
                    self.assertIn('f[x]',tex)
                else:
                    self.assertLess(tex.index('source-figure'),tex.index('source-right'))
