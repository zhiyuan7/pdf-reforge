"""An English article protected as mathematics needs native prose evidence."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.formula_prose_review import formula_prose_issues


class NativeArticleReviewTests(unittest.TestCase):
    reason = 'possible_native_prose_article_inside_math'

    @classmethod
    def setUpClass(cls):
        tex = executable('xelatex')
        if not tex:
            raise unittest.SkipTest('XeTeX unavailable')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        (root/'source.tex').write_text(r'''\documentclass{article}
\begin{document}
A sample from a distribution. A sample with mean $\mu$.
\newpage
$A$ sample from a distribution.
\newpage
A sample from $A$.
\newpage
\textsf{A sample from a distribution.}
\newpage
Draw a sample from a distribution.
\newpage
A Sample starts with a capitalized word.
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=root, check=True, capture_output=True, timeout=90)
        cls.pdf = root/'source.pdf'

    def index(self, page=0, token=r'\mathrm { A }', role='paragraph'):
        return SourceIndex(dict(source_pdf=str(self.pdf), atoms=[dict(id=str(n),
            group='g', page=page, kind=kind, role=role, content=text,
            length=len(text), bbox=[.05,.05,.95,.95]) for n,(kind,text) in enumerate([
                ('text','生成一个样本'), ('math',token), ('text','。')])]))

    def candidates(self, index, corrections=()):
        return [r for r in formula_prose_issues(index, corrections)
                if self.reason in r['reasons']]

    def test_native_articles_produce_nonmutating_review_candidates(self):
        index = self.index(); before = deepcopy(index.source)
        row, = self.candidates(index)
        self.assertEqual((row['atom'],row['page']), ('1',1))
        self.assertEqual(len(row['original_articles']), 2)
        self.assertTrue(all('LMRoman' in r['font'] for r in row['original_articles']))
        self.assertNotIn('replacement', row)
        self.assertEqual(index.source, before)
        row, = self.candidates(self.index(page=4,token=r'\text{a}'))
        self.assertEqual(row['formula'], r'\text{a}')

    def test_math_mixed_unknown_fonts_and_non_article_words_abstain(self):
        for page in [1,2,3,5]:
            self.assertEqual(self.candidates(self.index(page=page)), [], page)
        for token in ['A',r'\mathbf{A}',r'\mathrm{A}+x',r'\mathrm{B}',r'\mathrm{An}']:
            self.assertEqual(self.candidates(self.index(token=token)), [])

    def test_complete_source_geometry_and_translated_prose_are_required(self):
        for role in ['paragraph_title','code_body','image_body','header']:
            self.assertEqual(self.candidates(self.index(role=role)), [])
        index = self.index(); index.atoms[0]['content']='A sample'
        self.assertEqual(self.candidates(index), [])
        index = self.index(); index.source['source_pdf']='/missing.pdf'
        self.assertEqual(self.candidates(index), [])
        index = self.index(); index.atoms[-1]['bbox']=[.7,.7,.9,.9]
        self.assertEqual(self.candidates(index), [])
        index = self.index()
        for atom in index.atoms: atom['bbox']=[.7,.7,.9,.9]
        self.assertEqual(self.candidates(index), [])
        index = self.index(); index.atoms[1]['group']='separate'
        self.assertEqual(self.candidates(SourceIndex(index.source)), [])

    def test_validated_corrections_are_inspected(self):
        index = self.index()
        value=index.atoms[1]['content']
        self.assertEqual(self.candidates(index, [dict(atom='1',start_offset=0,
            end_offset=len(value),replacement='x')]), [])


if __name__ == '__main__':
    unittest.main()
