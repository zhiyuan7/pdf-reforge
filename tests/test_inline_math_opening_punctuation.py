"""Opening punctuation must stay with its following short inline formula."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import unicodedata
import pymupdf
from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class InlineOpeningPunctuationTests(unittest.TestCase):
    def source(self,opening='（',role='chart_caption',group='g',prefix=None):
        values=[('text',prefix or '甲乙丙丁戊己庚辛壬癸'+opening),('math',r'\delta=0'),('text',{'（':'）','(':')','【':'】'}.get(opening,'）')+'后续文字。')]
        return SourceIndex(dict(source_page_count=1,atoms=[dict(id=str(n),group='g' if n==0 else group,
            page=0,kind=k,role=role,block_type='chart' if role=='chart_caption' else 'text',
            content=s,length=len(s)) for n,(k,s) in enumerate(values)]))

    def write(self,i,root,corrections=()):
        audit=write_project(i,dict(corrections=list(corrections),joins=[],exclusions=[],bold_spans=[]),[],[],
            dict(title='Inline opening boundary',author=''),load_config(),root/'latex',sample_mode=True)
        chapter=next(p for p in (root/'latex/chapters').glob('*.tex') if 'source-0' in p.read_text())
        return audit,chapter

    def test_real_caption_and_prose_wrap_before_opening_not_before_formula(self):
        for role,opening in [('chart_caption','（'),('text','('),('paragraph','【')]:
            with self.subTest(role=role,opening=opening),TemporaryDirectory() as name:
                root=Path(name);i=self.source(opening,role);audit,chapter=self.write(i,root)
                chapter.write_text('\\begin{minipage}{120pt}\n'+chapter.read_text()+'\n\\par\\end{minipage}\n')
                result=compile_project(root/'latex',{k:executable(k) for k in ('xelatex','latexmk')})
                self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
                with pymupdf.open(root/'latex/main.pdf') as pdf:
                    chars=[c for p in pdf for t in p.get_texttrace() if t['type']==0 for c in t['chars']]
                    mark,=[c for c in chars if chr(c[0])==opening]
                    delta,=[c for c in chars if unicodedata.normalize('NFKC',chr(c[0]))=='δ']
                    equals,=[c for c in chars if chr(c[0])=='=']
                    self.assertAlmostEqual(mark[2][1],delta[2][1],delta=.15)
                    self.assertAlmostEqual(equals[2][1],delta[2][1],delta=.15)
                    prefix=[c for c in chars if chr(c[0])=='甲'][0]
                    self.assertGreater(delta[2][1]-prefix[2][1],5)
                    self.assertTrue(set(audit['source_anchors'].values())<=pdf.resolve_names().keys())
                    alltext=''.join(p.get_text() for p in pdf)
                    self.assertIn('甲乙丙丁戊己庚辛壬癸', ''.join(alltext.split()))

    def test_scope_and_current_editorial_punctuation_determine_the_boundary(self):
        for role,group,prefix,corrected,expected in [
                ('text','g','参数（',None,True),('text','other','参数（',None,False),
                ('code','g','参数（',None,False),('text','g','参数，',None,False),
                ('text','g','参数（','，',False),('text','g','参数，','（',True)]:
            with self.subTest(role=role,group=group,prefix=prefix,corrected=corrected),TemporaryDirectory() as name:
                i=self.source(role=role,group=group,prefix=prefix);edits=[]
                if corrected:edits=[dict(atom='0',start_offset=len(prefix)-1,end_offset=len(prefix),expected=prefix[-1],replacement=corrected)]
                _,chapter=self.write(i,Path(name),edits)
                tex=chapter.read_text().split('% source-atom: 1\n',1)[1]
                self.assertTrue(tex.startswith(r'\nobreak{}' if expected else r'\allowbreak{}'),tex[:100])


if __name__=='__main__':unittest.main()
