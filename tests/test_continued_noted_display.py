"""A cross-page prefix can join a complete, already captured noted display."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.latex import write_project
from tests import test_cross_figure_prose as fixtures


class ContinuedNotedDisplayTests(unittest.TestCase):
    def fixture(self, root, colon=True):
        base=fixtures.CrossFigureProseTests().source(root,plain=True)
        left,right,following=deepcopy(base.atoms)
        path=root/'noted-display.pdf';x=left['bbox'][2]*500+18
        native='interpretation completes this definition'+(':' if colon else '.')
        with pymupdf.open(base.source['source_pdf']) as pdf:
            page=pdf[1]
            page.add_redact_annot(pymupdf.Rect(0,110,500,150));page.apply_redactions()
            page.insert_text((40,130),native,fontsize=10)
            page.insert_text((x,130),'Appendix B',fontsize=7,color=(.2,.45,.6))
            page.insert_text((95,175),'F = x + y',fontsize=10)
            pdf.save(path)
        left.update(content='根据前面的完整定义，我们考虑',length=len('根据前面的完整定义，我们考虑'))
        value='相应的边缘概率，并用以下完整的积分公式来表示：'
        right.update(content=value,length=len(value))
        note=dict(right,id='note',group='note',role='aside_text',block_type='aside_text',
                  content='附录B',length=3,bbox=[x/500,(130-7*1.075)/700,
                  (x+pymupdf.get_text_length('Appendix B',fontsize=7))/500,(130+7*.3)/700])
        tex=r'F=x+y\tag{7.1}'
        formula=dict(right,id='formula',group='formula',kind='display_math',role='equation',
                     block_type='equation',content=tex,length=len(tex),bbox=[.18,.23,.5,.26])
        index=SourceIndex(dict(base.source,source_pdf=str(path),atoms=[left,note,right,formula,following]))
        main=index.prefix[2:4];display=index.prefix[3:5]
        owner=dict(method='explicit_geometric_side_note',page=2,lo=main[0],hi=display[1],
                   main_range=main,main_ranges=[main],main_bbox=right['bbox'],
                   note_ranges=[index.prefix[1:3]],following_range=display)
        return index,owner

    def test_only_complete_reviewed_native_colon_and_adjacent_display_are_eligible(self):
        for defect in ['none','scope','native_stop','partial','edited','other_page',
                       'gap','outside_column','heading','table','multiple']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index,owner=self.fixture(Path(name),colon=defect!='native_stop')
                changed=[];registry=[]
                if defect=='partial':owner['following_range'][1]-=1
                if defect=='edited':changed=['formula']
                if defect=='other_page':index.atoms[3]['page']=2
                if defect=='gap':index.atoms[3]['bbox'][1]=.4
                if defect=='outside_column':index.atoms[3]['bbox']=[.7,.23,.9,.26]
                if defect=='heading':registry=[dict(lo=index.prefix[3],hi=index.prefix[4],kind='section')]
                if defect=='table':owner['table']={'lo':1,'hi':2}
                if defect=='multiple':owner['main_ranges'].append(index.prefix[:2])
                before=deepcopy(index.source)
                rows=cross_figure_prose(index,registry=registry,changed=changed,
                    pages=None if defect=='scope' else [1,2],owned_notes=[owner],
                    occupied=[owner,dict(zip(('lo','hi'),owner['main_range']))])
                self.assertEqual(len(rows),int(defect=='none'))
                self.assertEqual(index.source,before)
                if rows:
                    self.assertEqual(rows[0]['continuation_note_owner_range'],owner['main_range'])
                    self.assertEqual(rows[0]['prefix_range'],index.prefix[:2])

    def test_final_pdf_keeps_complete_paragraph_note_and_display_once(self):
        with TemporaryDirectory() as name:
            root=Path(name);index,_=self.fixture(root)
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='完整跨页定义',author=''),
                load_config(),root/'latex',sample_mode=True)
            rows=[r for r in audit['source_order_layout'] if r.get('continuation_note_owner_range')]
            self.assertEqual(len(rows),1,audit['source_order_layout'])
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(root/'latex',{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(len({names['source-'+a]['page'] for a in ['left','right','note','formula']}),1)
                text=''.join(page.get_text() for page in pdf)
                self.assertEqual(text.count('附录B'),1);self.assertEqual(text.count('(7.1)'),1)
                # MuPDF can include the side column in the same text block
                # as the second body line. Compare the complete body after
                # removing the independently counted margin reference.
                body=''.join(text.replace('附录B','').split())
                self.assertEqual(body.count('根据前面的完整定义，我们考虑相应的边缘概率，并用以下完整的积分公式来表示：'),1)


if __name__=='__main__':unittest.main()
