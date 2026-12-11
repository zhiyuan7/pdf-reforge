from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf

from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class TerminalInlineIdentifierTests(unittest.TestCase):
    def test_actual_pdf_keeps_terminal_identifier_beside_its_cjk_noun(self):
        with TemporaryDirectory() as name:
            root=Path(name);atoms=[]
            for n in range(12,24):
                for k,text in [('text','这里讨论'+('模型'*n)+'的网络层 '),
                               ('math',r'\mathbf{f}_k'),('text','。')]:
                    atoms.append(dict(id=f'a{len(atoms)}',group=f'g{n}',page=0,kind=k,
                        role='text',block_type='text',content=text,length=len(text)))
            audit=write_project(SourceIndex(dict(atoms=atoms,source_page_count=1)),
                dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),[],[],
                dict(title='Inline identifier',author=''),load_config(),root,sample_mode=True)
            chapter=next((root/'chapters').glob('*.tex'))
            chapter.write_text('\\begin{minipage}{150pt}\n'+chapter.read_text()+'\n\\end{minipage}\n')
            result=compile_project(root,{k:executable(k) for k in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'main.pdf') as pdf:
                self.assertTrue(set(audit['source_anchors'].values())<=pdf.resolve_names().keys())
                glyphs=[c for p in pdf for t in p.get_texttrace() if t['type']==0 for c in t['chars']]
                letters=[i for i,c in enumerate(glyphs) if c[0]==ord('f')]
                self.assertEqual(len(letters),12)
                for i in letters:
                    previous=[c for c in glyphs[:i] if 0x3400<=c[0]<=0x9fff][-3:]
                    self.assertEqual(''.join(chr(c[0]) for c in previous),'网络层')
                    for c in previous:self.assertAlmostEqual(c[2][1],glyphs[i][2][1],delta=2)

    def test_long_math_english_and_nonterminal_math_keep_normal_breaks(self):
        cases=[('English prose ',r'\mathbf{f}_k','。'),
               ('网络层',r'x_1+x_2+x_3+x_4','。'),
               ('网络层',r'\mathbf{f}_k','还需要具备其他性质。')]
        for before,math,after in cases:
            with self.subTest(math=math,after=after),TemporaryDirectory() as name:
                atoms=[dict(id=str(i),group='g',page=0,kind=k,role='text',block_type='text',
                            content=s,length=len(s)) for i,(k,s) in enumerate(
                                [('text',before),('math',math),('text',after)])]
                root=Path(name)
                write_project(SourceIndex(dict(atoms=atoms,source_page_count=1)),
                    dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),[],[],
                    dict(title='Ordinary breaks',author=''),load_config(),root,sample_mode=True)
                tex=''.join(p.read_text() for p in (root/'chapters').glob('*.tex'))
                self.assertIn(r'\allowbreak{}$\BookInlineMathSetup',tex)
