"""OCR titles containing a numbered label and prose must keep body typography."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project
from book_pipeline.structure.recognized_headings import recognized_heading_registry
from book_pipeline.structure.run_in_titles import mixed_run_in_title_spans
from tests import test_numbered_prose_labels as fixtures


class MixedNumberedTitlesTests(unittest.TestCase):
    def index(self, root, defect=None, star=False):
        index=fixtures.NumberedProseLabelsTests().index(root,defect,star)
        # Keep the complete translated first line in one OCR title atom.
        label=index.atoms[0]['content']+('∗' if star else '')
        text=label+' 计算以下数学量并解释其意义。'
        atom=dict(index.atoms[0],content=text,length=len(text),
                  role='paragraph_title',block_type='paragraph_title')
        return SourceIndex(dict(index.source,atoms=[atom]))

    def test_number_and_star_bound_prefix_demotes_whole_title_without_mutation(self):
        for star in (False,True):
            with self.subTest(star=star),TemporaryDirectory() as directory:
                index=self.index(Path(directory),star=star);before=deepcopy(index.source)
                rows=mixed_run_in_title_spans(index)
                self.assertEqual(len(rows),1)
                self.assertEqual(index.text(rows[0]['lo'],rows[0]['mid']).strip(),
                                 '习题4.12'+('∗' if star else ''))
                self.assertEqual(recognized_heading_registry(index),[])
                self.assertEqual(index.source,before)

    def test_standalone_plain_bold_body_wrong_number_and_conflicts_keep_heading(self):
        for defect in ('below','plain','bold_body','number'):
            with self.subTest(defect=defect),TemporaryDirectory() as directory:
                index=self.index(Path(directory),defect)
                self.assertEqual(mixed_run_in_title_spans(index),[])
                self.assertEqual(len(recognized_heading_registry(index)),1)
        with TemporaryDirectory() as directory:
            index=self.index(Path(directory))
            self.assertEqual(mixed_run_in_title_spans(index,changed=['a0']),[])
            self.assertEqual(mixed_run_in_title_spans(index,barriers=[dict(lo=0,hi=1)]),[])

    def test_separate_math_star_forms_require_matching_native_star(self):
        for notation in (r'^*', r'^{*}', r'{}^{\ast}', r'^\star', r'^{∗}'):
            for native_star in (False, True):
                with self.subTest(notation=notation, native_star=native_star), TemporaryDirectory() as directory:
                    original=fixtures.NumberedProseLabelsTests().index(Path(directory),star=native_star)
                    atoms=[dict(a,role='paragraph_title',block_type='paragraph_title') for a in original.atoms]
                    if native_star:
                        atoms[1].update(content=notation,length=len(notation))
                    else:
                        atoms.insert(1,dict(atoms[0],id='star',kind='math',content=notation,length=len(notation)))
                    index=SourceIndex(dict(original.source,atoms=atoms));before=deepcopy(index.source)
                    rows=mixed_run_in_title_spans(index)
                    self.assertEqual(len(rows),int(native_star))
                    if rows:
                        self.assertEqual(index.text(rows[0]['lo'],rows[0]['mid']),'习题4.12'+notation)
                        self.assertEqual(recognized_heading_registry(index),[])
                    self.assertEqual(index.source,before)

    def test_numbered_title_continuation_requires_full_native_line_and_plain_unindented_ink(self):
        import pymupdf
        for defect in ('none','short_tail','short_uppercase','short_unfinished','wide_tail','indent','gap','bold','punctuation','changed','barrier','short_line'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root=Path(directory);index=self.index(root)
                path=root/'continued.pdf'
                with pymupdf.open(index.source['source_pdf']) as pdf:
                    page=pdf[0]
                    right=max(s['bbox'][2] for b in page.get_text('dict')['blocks']
                              for l in b.get('lines',[]) for s in l['spans'])
                    if defect=='short_line':right+=30
                    page.insert_text((55 if defect=='indent' else 40,130 if defect=='gap' else 114),
                                     ('continue this sentence' + ('' if defect=='short_unfinished' else '.'))
                                     if defect in {'short_tail','short_unfinished'} else
                                     'Continue this sentence.' if defect=='short_uppercase' else
                                     'Continue the same sentence with this quantity.',
                                     fontname='hebo' if defect=='bold' else 'helv',fontsize=10)
                    pdf.save(path)
                text=index.atoms[0]['content'].rstrip('。')
                title=dict(index.atoms[0],content=text,length=len(text),bbox=[.08,.12,right/500,.148])
                if defect=='punctuation':
                    title['content']+='。';title['length']+=1
                tail=dict(title,id='tail',group='tail',role='text',block_type='text',
                          content='接着给出同一题干的其余条件。',length=15,
                          bbox=[.08,.148,right/500,.21])
                if defect in {'short_tail','short_uppercase','short_unfinished'}:tail['bbox'][2]-=.12
                if defect=='wide_tail':tail['bbox'][2]+=.1
                index=SourceIndex(dict(index.source,source_pdf=str(path),atoms=[title,tail]))
                rows=mixed_run_in_title_spans(index,changed=['tail'] if defect=='changed' else [],
                    barriers=[dict(lo=title['length'],hi=title['length']+1)] if defect=='barrier' else [])
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0].get('right'),'tail' if defect in {'none','short_tail'} else None)

    def test_actual_pdf_uses_bold_label_regular_body_and_no_running_title(self):
        import pymupdf
        with TemporaryDirectory() as directory:
            root=Path(directory);index=self.index(root,star=True)
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                recognized_heading_registry(index),[],dict(title='编号段内标签',author=''),
                load_config(),project,sample_mode=True)
            result=compile_project(project,{k:executable(k) for k in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result)
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                page=next(p for p in pdf if p.search_for('计算以下'))
                label=page.search_for('习题4.12')[0];body=page.search_for('计算以下')[0]
                self.assertLess(abs(label.y1-body.y1),3)
                def traces(needle):
                    return [t for t in page.get_texttrace()
                            if needle in ''.join(chr(c[0]) for c in t['chars'])]
                self.assertTrue(any(t['flags']&16 or t['type']==1 for t in traces('习题')))
                self.assertTrue(traces('计算以下'))
                self.assertTrue(all(not t['flags']&16 and t['type']==0 for t in traces('计算以下')))
                self.assertNotIn('习题',page.get_text(clip=pymupdf.Rect(0,0,page.rect.width,40)))


if __name__=='__main__':
    unittest.main()
