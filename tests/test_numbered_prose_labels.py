from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.structure.run_in_titles import numbered_prose_label_spans


class NumberedProseLabelsTests(unittest.TestCase):
    def index(self, root, defect=None, star=False):
        source=root/'source.pdf'
        with pymupdf.open() as pdf:
            page=pdf.new_page(width=500,height=700)
            label='Exercise 4.12'
            page.insert_text((40,100),label,fontname='helv' if defect=='plain' else 'hebo',fontsize=10)
            edge=40+pymupdf.get_text_length(label,fontname='hebo',fontsize=10)
            if star:
                page.insert_text((edge+1,96),'*',fontsize=7)
                edge+=6
            page.insert_text((edge+5,116 if defect=='below' else 100),'Compute the following quantity.',
                             fontname='hebo' if defect=='bold_body' else 'helv',fontsize=10)
            pdf.save(source)
        texts=[('text','习题4.13' if defect=='number' else '习题4.12')]
        if star:texts.append(('math',r'{}^{\ast}'))
        texts.append(('text','计算以下数学量，保留其原来的定义。'))
        atoms=[dict(id=f'a{i}',group='prose',page=0,kind=kind,role='text',block_type='text',
                    content=text,length=len(text),bbox=[.08,.12,.85,.18])
               for i,(kind,text) in enumerate(texts)]
        return SourceIndex(dict(source_pdf=str(source),atoms=atoms))

    def test_emphasis_is_number_and_star_bound_and_source_is_unchanged(self):
        for star in (False,True):
            with self.subTest(star=star), TemporaryDirectory() as directory:
                index=self.index(Path(directory),star=star);before=deepcopy(index.source)
                rows=numbered_prose_label_spans(index,[1])
                self.assertEqual(len(rows),1)
                self.assertEqual(index.text(rows[0]['lo'],rows[0]['mid']),
                                 '习题4.12'+(r'{}^{\ast}' if star else ''))
                self.assertEqual(index.source,before)

    def test_plain_bold_body_below_and_wrong_number_abstain(self):
        for defect in ('plain','bold_body','below','number'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                self.assertEqual(numbered_prose_label_spans(self.index(Path(directory),defect),[1]),[])

    def test_number_in_math_keeps_name_and_number_in_one_bold_label(self):
        for formula,star in [(r'\mathbf { 4 . 1 2 }',False),
                             (r'\mathbf { 4 . 1 2 ^ { * } }',True),
                             (r'\mathbf { 4 . 1 2 } ^ { \ast }',True)]:
            with self.subTest(formula=formula), TemporaryDirectory() as directory:
                index=self.index(Path(directory),star=star)
                atoms=[dict(index.atoms[0],content='习题',length=2),
                       dict(index.atoms[0],id='number',kind='math',content=formula,length=len(formula)),
                       index.atoms[-1]]
                index=SourceIndex(dict(index.source,atoms=atoms));before=deepcopy(index.source)
                row,=numbered_prose_label_spans(index,[1])
                self.assertEqual(index.text(row['lo'],row['mid']),'习题'+formula)
                self.assertEqual(index.source,before)

    def test_split_math_number_requires_pure_matching_number_and_native_emphasis(self):
        for formula,defect,star in [(r'\mathbf{4.13}',None,False),
                                   (r'\mathbf{4.12^{*}}',None,False),
                                   (r'\mathbf{4.12}',None,True),
                                   (r'\mathbf{4.12}+x',None,False),
                                   (r'\frac{4.12}{x}',None,False),
                                   (r'\mathbf{4.12}', 'plain',False),
                                   (r'\mathbf{4.12}', 'bold_body',False),
                                   (r'\mathbf{4.12}', 'below',False)]:
            with self.subTest(formula=formula,defect=defect,star=star), TemporaryDirectory() as directory:
                index=self.index(Path(directory),defect=defect,star=star)
                atoms=[dict(index.atoms[0],content='习题',length=2),
                       dict(index.atoms[0],id='number',kind='math',content=formula,length=len(formula)),
                       index.atoms[-1]]
                index=SourceIndex(dict(index.source,atoms=atoms))
                self.assertEqual(numbered_prose_label_spans(index,[1]),[])

    def test_unreviewed_edits_barriers_and_missing_pdf_abstain(self):
        with TemporaryDirectory() as directory:
            index=self.index(Path(directory))
            self.assertEqual(numbered_prose_label_spans(index),[])
            self.assertEqual(numbered_prose_label_spans(index,[2]),[])
            self.assertEqual(numbered_prose_label_spans(index,[1],changed=['a1']),[])
            self.assertEqual(numbered_prose_label_spans(index,[1],barriers=[dict(lo=1,hi=2)]),[])
            Path(index.source['source_pdf']).unlink()
            self.assertEqual(numbered_prose_label_spans(index,[1]),[])

    def test_mixed_atom_prefix_stops_before_body_and_requires_source_star(self):
        with TemporaryDirectory() as directory:
            index=self.index(Path(directory))
            text='习题4.12 计算以下数学量并解释其意义。'
            index=SourceIndex(dict(index.source,atoms=[dict(index.atoms[0],content=text,length=len(text))]))
            row=numbered_prose_label_spans(index,[1])[0]
            self.assertEqual(index.text(row['lo'],row['mid']).strip(),'习题4.12')
            text=text.replace('4.12','4.12∗')
            index=SourceIndex(dict(index.source,atoms=[dict(index.atoms[0],content=text,length=len(text))]))
            self.assertEqual(numbered_prose_label_spans(index,[1]),[])

    def test_later_inline_power_does_not_displace_label_baseline(self):
        for star in (False,True):
            with self.subTest(star=star), TemporaryDirectory() as directory:
                root=Path(directory);index=self.index(root,star=star)
                path=root/'with-power.pdf'
                with pymupdf.open(index.source['source_pdf']) as pdf:
                    pdf[0].insert_text((350,96),'-1',fontsize=6)
                    pdf.save(path)
                index=SourceIndex(dict(index.source,source_pdf=str(path)))
                before=deepcopy(index.source)
                rows=numbered_prose_label_spans(index,[1])
                self.assertEqual(len(rows),1)
                self.assertEqual(index.text(rows[0]['lo'],rows[0]['mid']),
                                 '习题4.12'+(r'{}^{\ast}' if star else ''))
                self.assertEqual(index.source,before)

    def test_short_translated_body_still_requires_live_regular_source_ink(self):
        for defect in (None,'plain','bold_body','below','number'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                index=self.index(Path(directory),defect=defect)
                text='习题4.12 考虑变量：'
                if defect=='number':text=text.replace('4.12','4.13')
                index=SourceIndex(dict(index.source,atoms=[dict(index.atoms[0],
                    content=text,length=len(text))]))
                before=deepcopy(index.source)
                self.assertEqual(len(numbered_prose_label_spans(index,[1])),int(defect is None))
                self.assertEqual(index.source,before)
                text='习题4.12   '
                index=SourceIndex(dict(index.source,atoms=[dict(index.atoms[0],
                    content=text,length=len(text))]))
                self.assertEqual(numbered_prose_label_spans(index,[1]),[])

    def test_full_size_raised_inline_operator_never_sets_label_baseline(self):
        for star in (False,True):
            for defect in (None,'plain','bold_body','number'):
                with self.subTest(star=star,defect=defect), TemporaryDirectory() as directory:
                    root=Path(directory);index=self.index(root,star=star,defect=defect)
                    path=root/'with-operator.pdf'
                    with pymupdf.open(index.source['source_pdf']) as pdf:
                        # Extensible math operators may retain the body font
                        # size while their PDF origin sits above the baseline.
                        pdf[0].insert_text((350,94),'Q',fontsize=10)
                        pdf.save(path)
                    index=SourceIndex(dict(index.source,source_pdf=str(path)))
                    before=deepcopy(index.source)
                    self.assertEqual(len(numbered_prose_label_spans(index,[1])),int(defect is None))
                    self.assertEqual(index.source,before)

    def test_flattened_text_star_requires_reduced_raised_native_glyph(self):
        for raised in (False, True):
            with self.subTest(raised=raised), TemporaryDirectory() as directory:
                root=Path(directory);index=self.index(root,star=True)
                if not raised:
                    path=root/'baseline.pdf'
                    with pymupdf.open() as pdf:
                        page=pdf.new_page(width=500,height=700)
                        page.insert_text((40,100),'Exercise 4.12',fontname='hebo',fontsize=10)
                        edge=40+pymupdf.get_text_length('Exercise 4.12',fontname='hebo',fontsize=10)
                        page.insert_text((edge+1,100),'*',fontsize=10)
                        page.insert_text((edge+12,100),'Compute the following quantity.',fontsize=10)
                        pdf.save(path)
                    index.source['source_pdf']=str(path)
                text='习题4.12∗ 计算以下数学量并解释其意义。'
                index=SourceIndex(dict(index.source,atoms=[dict(index.atoms[0],content=text,length=len(text))]))
                before=deepcopy(index.source)
                row=numbered_prose_label_spans(index,[1])[0]
                self.assertEqual('raised_text_star' in row,raised)
                if raised:
                    self.assertEqual(row['raised_text_star'],dict(atom='a0',start=6,end=7))
                self.assertEqual(index.source,before)

    def test_rendered_flattened_star_is_raised_without_promoting_body_to_heading(self):
        from book_pipeline.config import executable,load_config
        from book_pipeline.publishing.latex import write_project
        from book_pipeline.publishing.compiler import compile_project
        for role in ('text','paragraph_title'):
            with self.subTest(role=role), TemporaryDirectory() as directory:
                root=Path(directory);index=self.index(root,star=True)
                text='习题4.12∗ 计算以下数学量并解释其意义。'
                index=SourceIndex(dict(index.source,atoms=[dict(index.atoms[0],role=role,block_type=role,content=text,length=len(text))]))
                project=root/'latex'
                audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                    reviewed_numbered_label_pages=[1]),[],[],dict(title='Labels',author=''),
                    load_config(),project,sample_mode=True)
                self.assertTrue(audit['coverage_complete'])
                result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
                self.assertTrue(result['success'],result['log_tail'])
                self.assertEqual(result['warnings'],[])
                with pymupdf.open(project/'main.pdf') as pdf:
                    page=pdf[pdf.resolve_names()['source-a0']['page']]
                    glyphs=[dict(c,size=s['size'],font=s['font']) for b in page.get_text('rawdict')['blocks']
                            for l in b.get('lines',[]) for s in l['spans'] for c in s['chars']]
                    star=next(c for c in glyphs if c['c'] in '*∗')
                    label=next(c for c in glyphs if c['c']=='习')
                    number=next(c for c in glyphs if c['c']=='4')
                    body=next(c for c in glyphs if c['c']=='计')
                    self.assertLess(star['origin'][1],label['origin'][1]-1)
                    self.assertLess(star['size'],label['size']*.85)
                    self.assertIn('Bold',number['font'])
                    self.assertNotIn('Bold',body['font'])
                    self.assertAlmostEqual(label['origin'][1],body['origin'][1],delta=1)

    def test_bare_math_star_needs_reduced_raised_native_ink(self):
        for defect in (None, 'baseline', 'missing', 'edited', 'unreviewed'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root=Path(directory);index=self.index(root,star=True)
                star=dict(index.atoms[1],content='*',length=1)
                index=SourceIndex(dict(index.source,atoms=[index.atoms[0],star,index.atoms[-1]]))
                if defect in ('baseline', 'missing'):
                    path=root/'different.pdf'
                    with pymupdf.open() as pdf:
                        page=pdf.new_page(width=500,height=700)
                        label='Exercise 4.12'
                        page.insert_text((40,100),label,fontname='hebo',fontsize=10)
                        edge=40+pymupdf.get_text_length(label,fontname='hebo',fontsize=10)
                        if defect=='baseline':page.insert_text((edge+1,100),'*',fontsize=10)
                        page.insert_text((edge+12,100),'Compute the following quantity.',fontsize=10)
                        pdf.save(path)
                    index.source['source_pdf']=str(path)
                before=deepcopy(index.source)
                rows=numbered_prose_label_spans(index,[] if defect=='unreviewed' else [1],
                    changed=['a1'] if defect=='edited' else [])
                self.assertEqual(len(rows),int(defect is None))
                if rows:self.assertEqual(rows[0]['raised_math_star'],'a1')
                self.assertEqual(index.source,before)

    def test_rendered_bare_math_star_preserves_anchor_and_regular_body(self):
        from book_pipeline.config import executable,load_config
        from book_pipeline.publishing.latex import write_project
        from book_pipeline.publishing.compiler import compile_project
        with TemporaryDirectory() as directory:
            root=Path(directory);index=self.index(root,star=True)
            index=SourceIndex(dict(index.source,source_page_count=1,atoms=[index.atoms[0],
                dict(index.atoms[1],content='*',length=1),index.atoms[-1]]))
            before=deepcopy(index.source);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_numbered_label_pages=[1]),[],[],dict(title='Labels',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();page=pdf[names['source-a0']['page']]
                chars=[dict(c,size=s['size'],font=s['font']) for b in page.get_text('rawdict')['blocks']
                       for l in b.get('lines',[]) for s in l['spans'] for c in s['chars']]
                star=next(c for c in chars if c['c'] in '*∗')
                label=next(c for c in chars if c['c']=='习');body=next(c for c in chars if c['c']=='计')
                self.assertLess(star['origin'][1],label['origin'][1]-1)
                self.assertLess(star['size'],label['size']*.85)
                self.assertNotIn('Bold',body['font'])
                self.assertEqual({names['source-'+a]['page'] for a in ('a0','a1','a2')},
                                 {names['source-a0']['page']})
            self.assertEqual(index.source,before)

    def test_rendered_split_math_label_emphasizes_name_but_keeps_body_regular(self):
        from book_pipeline.config import executable,load_config
        from book_pipeline.publishing.latex import write_project
        from book_pipeline.publishing.compiler import compile_project
        with TemporaryDirectory() as directory:
            root=Path(directory);index=self.index(root,star=True)
            formula=r'\mathbf { 4 . 1 2 ^ { * } }'
            atoms=[dict(index.atoms[0],content='习题',length=2),
                   dict(index.atoms[0],id='number',kind='math',content=formula,length=len(formula)),
                   index.atoms[-1]]
            index=SourceIndex(dict(index.source,source_page_count=1,atoms=atoms))
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_numbered_label_pages=[1]),[],[],dict(title='Labels',author=''),
                load_config(),project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();page=pdf[names['source-a0']['page']]
                chars=[dict(c,size=s['size']) for b in page.get_text('rawdict')['blocks']
                       for l in b.get('lines',[]) for s in l['spans'] for c in s['chars']]
                label=next(c for c in chars if c['c']=='习')
                body=next(c for c in chars if c['c']=='计')
                star=next(c for c in chars if c['c'] in '*∗')
                trace=page.get_texttrace()
                def stroked(c):
                    point=pymupdf.Rect(c['bbox']).tl+pymupdf.Rect(c['bbox']).br
                    return any(t['type']==1 and pymupdf.Rect(t['bbox']).contains(point/2) for t in trace)
                self.assertTrue(stroked(label));self.assertFalse(stroked(body))
                self.assertLess(star['origin'][1],label['origin'][1]-1)
                self.assertAlmostEqual(label['origin'][1],body['origin'][1],delta=1)
                self.assertEqual({names['source-'+a]['page'] for a in ('a0','number','a2')},{names['source-a0']['page']})


if __name__=='__main__':
    unittest.main()
