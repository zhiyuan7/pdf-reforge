"""Flattened function calls need both native delimiters and placeholder ink."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
import pymupdf
from book_pipeline.config import executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.native_script_review import native_script_issues
from book_pipeline.publishing.native_operator_review import native_literal_operator_issues


class LiteralNamedOperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex = executable('xelatex')
        if not tex:
            raise unittest.SkipTest('XeTeX unavailable')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        (cls.root/'source.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath}
\begin{document}
The function $\mathbf{Map}[\bullet]$ acts on each column; the function
$\operatorname{Score}[\bullet]$ acts on rows. Ordinary \textbf{Word[.]} is prose.
\end{document}''')
        subprocess.run([tex, '-interaction=batchmode', '-halt-on-error', 'source.tex'],
                       cwd=cls.root, check=True, capture_output=True, timeout=90)
        with pymupdf.open(cls.root/'source.pdf') as doc:
            p = doc[0];b = p.get_text('blocks')[0][:4]
            cls.box = [b[0]/p.rect.width-.002,b[1]/p.rect.height-.002,
                       b[2]/p.rect.width+.002,b[3]/p.rect.height+.002]

    def index(self, text='函数Map[•]与Score[•]逐列运算，普通Word[.]'):
        a = dict(id='a',group='g',page=0,kind='text',role='text',block_type='text',
                 content=text,length=len(text),bbox=self.box)
        return SourceIndex(dict(source_pdf=str(self.root/'source.pdf'),atoms=[a]))

    def test_native_named_calls_are_reviewed_without_replacement_or_mutation(self):
        i = self.index();before = deepcopy(i.source)
        rows = native_literal_operator_issues(i)
        self.assertEqual({r['token'] for r in rows},{'Map[•]','Score[•]'})
        self.assertTrue(all(r['reason']=='possible_literal_named_math_operator' for r in rows))
        self.assertTrue(all('replacement' not in r for r in rows))
        self.assertEqual(native_script_issues(i),rows)
        self.assertEqual(i.source,before)

    def test_protected_math_corrections_and_ordinary_words_abstain(self):
        self.assertEqual(native_literal_operator_issues(self.index('函数Map与Score')),[])
        self.assertEqual(native_literal_operator_issues(self.index('函数Word[•]')),[])
        self.assertEqual(native_literal_operator_issues(self.index('函数NoSuch[•]')),[])
        i=self.index('函数Map[•]')
        i.atoms[0]['kind']='math'
        self.assertEqual(native_literal_operator_issues(i),[])
        i=self.index('函数Map[•]');start=i.atoms[0]['content'].index('Map')
        correction=dict(atom='a',start_offset=start,end_offset=len(i.atoms[0]['content']),replacement='映射')
        self.assertEqual(native_literal_operator_issues(i,[correction]),[])

    def test_roles_clipped_geometry_and_missing_source_abstain(self):
        for defect in ['role','box','panel','recovery','missing','disjoint']:
            with self.subTest(defect=defect):
                i=self.index('函数Map[•]');a=i.atoms[0]
                if defect=='role':a['role']='code'
                if defect=='box':a['bbox']=[.01,.01,.02,.02]
                if defect=='panel':a['source_panel']=True
                if defect=='recovery':a['recovery_issue']='uncertain'
                if defect=='missing':i.source['source_pdf']='/no/such/source.pdf'
                if defect=='disjoint':
                    i=SourceIndex({**i.source,'atoms':[a,dict(a,id='b',bbox=[.01,.01,.02,.02])]})
                self.assertEqual(native_literal_operator_issues(i),[])


if __name__=='__main__':unittest.main()
