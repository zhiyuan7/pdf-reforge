"""Verify real line breaking at inline relations and on long expressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unicodedata import normalize

import pymupdf

from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class CompactInlineMathTests(unittest.TestCase):
    def test_long_inline_math_keeps_cjk_spacing_and_restores_next_paragraph(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            ordinary='这是用于比较正常两端对齐的普通中文段落，包含足够的文字以形成多个完整行，并验证数学段落前后的排版一致。'*2
            parts=[('before','text',ordinary),
                   ('mixed','text','其中函数对输入的每个元素分别施加激活函数，模型参数'),
                   ('mixed','math',r'\phi=\{\beta_0,\Omega_0,\beta_1,\Omega_1,\beta_2,\Omega_2,\beta_3,\Omega_3\}'),
                   ('mixed','text','由每层之间的偏置向量和权重矩阵组成。这些参数共同确定模型的输入与输出关系。'),
                   ('after','text',ordinary)]
            atoms=[dict(id=f'a{i}',group=g,page=0,kind=k,role='text',block_type='text',
                        content=s,length=len(s)) for i,(g,k,s) in enumerate(parts)]
            audit=write_project(SourceIndex(dict(atoms=atoms,source_page_count=1)),
                dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),[],[],
                dict(title='Paragraph spacing',author=''),load_config(),root/'latex',sample_mode=True)
            chapter=next(p for p in (root/'latex/chapters').glob('*.tex') if 'source-a0' in p.read_text())
            # Exercise the same paragraph rules in a narrower main column.
            chapter.write_text('\\begin{minipage}{300pt}\n'+chapter.read_text()+'\n\\par\\end{minipage}\n')
            result=compile_project(root/'latex',{k:executable(k) for k in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                page=pdf[names['source-a0']['page']]
                starts=[(pymupdf.Point(names[f'source-a{i}']['to'])*page.transformation_matrix).y for i in (0,1,4)]
                glyphs=[c for t in page.get_texttrace() if t['type']==0 for c in t['chars']]
                def cjk_between(lo,hi):
                    return sorted([c for c in glyphs if 0x4e00<=c[0]<=0x9fff and lo-1<c[2][1]<hi-1],
                                  key=lambda c:(round(c[2][1],1),c[2][0]))
                mixed=cjk_between(starts[1],starts[2])
                steps=[b[2][0]-a[2][0] for a,b in zip(mixed,mixed[1:])
                       if abs(a[2][1]-b[2][1])<.1 and 0<b[2][0]-a[2][0]<18]
                self.assertTrue(steps)
                self.assertLess(max(steps),11.2)
                before=cjk_between(starts[0],starts[1]);after=cjk_between(starts[2],page.rect.height-40)
                self.assertEqual(''.join(chr(c[0]) for c in before),''.join(chr(c[0]) for c in after))
                def positions(chars):
                    y=chars[0][2][1]
                    return [(c[2][0],c[2][1]-y) for c in chars]
                for old,new in zip(positions(before),positions(after)):
                    self.assertAlmostEqual(old[0],new[0],delta=.02)
                    self.assertAlmostEqual(old[1],new[1],delta=.02)
                # Ordinary prose really is justified, so identical positions
                # also prove the relaxed math alignment did not leak onward.
                normal_steps=[b[2][0]-a[2][0] for a,b in zip(before,before[1:])
                              if abs(a[2][1]-b[2][1])<.1 and 0<b[2][0]-a[2][0]<18]
                self.assertGreater(max(normal_steps),10.6)

    def test_math_list_uses_natural_cjk_spacing_and_keeps_formula_and_anchors(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            parts=[('text','• 函数'),('math',r'\operatorname{argmin}_{x}[\mathrm{f}[x]]'),
                   ('text','返回使'),('math',r'\mathrm{f}[x]'),('text','最小化的'),
                   ('math','x'),('text','值，因此如果'),
                   ('math',r'y=\operatorname{argmin}_{x}[\mathrm{f}[x]]'),('text','，那么'),
                   ('math',r'\min_x[\mathrm{f}[x]]=\mathrm{f}[y]'),('text','。')]
            atoms=[dict(id=f'a{i}',group='item',page=0,kind=k,role='text',block_type='text',
                        content=s,length=len(s),bbox=[.2,.1,.85,.3]) for i,(k,s) in enumerate(parts)]
            index=SourceIndex(dict(atoms=atoms,source_page_count=1))
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Natural list spacing',author=''),load_config(),root/'latex',sample_mode=True)
            chapter=next(p for p in (root/'latex/chapters').glob('*.tex') if 'source-a0' in p.read_text())
            chapter.write_text('\\begin{minipage}{\\linewidth}\n'+chapter.read_text()+'\n\\end{minipage}\n')
            result=compile_project(root/'latex',{k:executable(k) for k in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                chars=[c for p in pdf for t in p.get_texttrace() for c in t['chars']]
                pairs=[(a,b) for a,b in zip(chars,chars[1:]) if 0x4e00<=a[0]<=0x9fff
                       and 0x4e00<=b[0]<=0x9fff and abs(a[2][1]-b[2][1])<.1]
                self.assertTrue(pairs)
                self.assertGreater(len({round(c[2][1],1) for c in chars if 0x4e00<=c[0]<=0x9fff or c[0]==61}),1)
                # Adjacent CJK words must keep their ordinary advance even on
                # a non-final list line beside multiple unbreakable formulas.
                self.assertTrue(all(b[2][0]-a[2][0]<12 for a,b in pairs))
                self.assertTrue(set(audit['source_anchors'].values())<=pdf.resolve_names().keys())

    def test_short_relation_moves_whole_and_long_expression_still_wraps(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            atoms=[dict(id='compact',group='compact',page=0,kind='math',role='text',
                        block_type='text',content='u=v+w',length=5),
                   dict(id='long',group='long',page=0,kind='math',role='text',
                        block_type='text',content='+'.join(['z']*35),length=69)]
            index=SourceIndex(dict(atoms=atoms,source_page_count=1))
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Inline relations',author=''),load_config(),root/'latex',sample_mode=True)
            chapter=next(p for p in (root/'latex/chapters').glob('*.tex') if 'source-compact' in p.read_text())
            tex=chapter.read_text()
            tex=tex.replace(r'\hypertarget{source-compact}{}',
                r'\begin{minipage}{120pt}\noindent\hspace*{90pt}\hypertarget{source-compact}{}')
            tex=tex.replace(r'\hypertarget{source-long}{}',
                r'\par\end{minipage}\par\begin{minipage}{120pt}\noindent\hypertarget{source-long}{}')
            chapter.write_text(tex+'\n'+r'\par\end{minipage}'+'\n')
            result=compile_project(root/'latex',{k:executable(k) for k in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                chars=[c for p in pdf for t in p.get_texttrace() for c in t['chars']]
                compact=[c for c in chars if normalize('NFKC',chr(c[0])) in 'uvw=']
                self.assertEqual(len(compact),4)
                self.assertLess(max(c[2][1] for c in compact)-min(c[2][1] for c in compact),.1)
                self.assertLess(max(c[3][2] for c in compact)-min(c[3][0] for c in compact),65)
                long=[c for c in chars if normalize('NFKC',chr(c[0]))=='z']
                self.assertEqual(len(long),35)
                self.assertGreater(max(c[2][1] for c in long)-min(c[2][1] for c in long),10)
                self.assertTrue(set(audit['source_anchors'].values())<=pdf.resolve_names().keys())
