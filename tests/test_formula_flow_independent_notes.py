"""Page-serialized margin notes must keep their independent prose owners."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.formula_flow import formula_flow_rows
from book_pipeline.publishing.latex import write_project
from tests import test_formula_flow as fixtures


class IndependentNoteFormulaFlowTests(unittest.TestCase):
    def source(self, root, embedded=False):
        base=fixtures.FormulaFlowTests().index(root)
        path=root/'notes.pdf'
        with pymupdf.open(base.source['source_pdf']) as pdf:
            for page, left, top in [(pdf[0],40,470),(pdf[1],100,410)]:
                for n in range(3):
                    page.insert_text((left,top+14*n),'The surrounding paragraph retains its own marginal reference.',fontsize=10)
            pdf[0].insert_text((415,484),'Note A',fontsize=8,color=(.2,.45,.6))
            pdf[1].insert_text((15,424),'Note B',fontsize=8,color=(.2,.45,.6))
            pdf.save(path)
        def atom(key,page,text,box,role='text'):
            return dict(id=key,group=key,page=page,kind='text',role=role,
                block_type=role,content=text,length=len(text),bbox=box,extraction_method='native')
        before=atom('before',0,'前段正文包含独立的旁注，必须保持原有归属及其分页位置。',[.08,.65,.8,.72])
        after=atom('after',1,'后段正文包含另一个独立旁注，必须保持原有归属及其分页位置。',[.2,.57,.85,.65])
        notes=[atom('note-a',0,'独立旁注甲',[.83,.67,.95,.70],'aside_text'),
               atom('note-b',1,'独立旁注乙',[.03,.59,.15,.62],'aside_text')]
        for note in notes:note['extraction_method']='ocr'
        a={v['id']:v for v in deepcopy(base.atoms)}
        if embedded:a['caption']['group']='image'
        atoms=[before,a['intro'],notes[0],a['footer'],a['header'],notes[1],
               a['image'],a['caption'],a['last'],after]
        index=SourceIndex(dict(base.source,source_pdf=str(path),atoms=atoms))
        def bounds(key):
            n=index.ids[key];return index.prefix[n:n+2]
        owners=[]
        for note,owner in [('note-a','before'),('note-b','after')]:
            lo,hi=bounds(owner)
            owners.append(dict(method='explicit_geometric_side_note',lo=lo,hi=hi,
                main_range=[lo,hi],note_ranges=[bounds(note)],note_ink_evidence=[dict(
                    method='native_owned_note_ink',range=bounds(note),max_font_size=8,
                    body_font_size=10,color=[.2,.45,.6])]))
        return index,owners

    def test_complete_native_note_ranges_can_be_passed_without_moving_their_owners(self):
        with TemporaryDirectory() as name:
            index,owners=self.source(Path(name));before=deepcopy(index.source)
            row,=formula_flow_rows(index,pages=[1,2],owned_notes=owners,occupied=owners)
            self.assertEqual(row['prefix_atoms'],['intro'])
            self.assertEqual(row['following'],'last')
            self.assertEqual(len(row['independent_margin_notes']),2)
            self.assertEqual(index.source,before)

    def test_ambiguous_partial_edited_unproved_or_carried_notes_remain_barriers(self):
        for defect in ['embedded_geometry','embedded_prose','unknown','partial','no_ink','black','body_size','ambiguous','carried','edit','excluded','scope']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index,owners=self.source(Path(name),embedded=defect in {'embedded_prose','embedded_geometry'});exclusions=[];changed=[]
                if defect=='embedded_prose':index.atoms[index.ids['caption']]['role']='text'
                if defect=='embedded_geometry':index.atoms[index.ids['caption']]['bbox']=[.15,.1,.8,.12]
                if defect=='unknown':owners.pop()
                if defect=='partial':owners[0]['note_ranges'][0][1]-=1
                if defect=='no_ink':owners[0]['note_ink_evidence']=[]
                if defect=='black':owners[0]['note_ink_evidence'][0]['color']=[0,0,0]
                if defect=='body_size':owners[0]['note_ink_evidence'][0]['max_font_size']=10
                if defect=='ambiguous':owners.append(deepcopy(owners[0]))
                if defect=='carried':owners[0].update(lo=index.prefix[1],hi=index.prefix[2])
                if defect=='edit':changed=['note-a']
                if defect=='excluded':exclusions=[dict(lo=index.prefix[2],hi=index.prefix[3])]
                self.assertEqual(formula_flow_rows(index,pages=[1] if defect=='scope' else [1,2],
                    owned_notes=owners,occupied=owners,exclusions=exclusions,changed=changed),[])

    def test_compiled_pdf_keeps_note_bindings_and_puts_intro_immediately_before_display(self):
        with TemporaryDirectory() as name:
            root=Path(name);index,_=self.source(root,embedded=True);project=root/'latex'
            exclusions=[dict(lo=index.prefix[n],hi=index.prefix[n+1],reason='source_marginal')
                        for n,a in enumerate(index.atoms) if a['role'] in {'header','footer'}]
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=exclusions,
                bold_spans=[],reviewed_formula_flow_pages=[1,2]),[],[],
                dict(title='独立旁注与公式',author=''),{**load_config(),'float_assets':True},
                project,sample_mode=True)
            rows=[r for r in audit['source_order_layout'] if r['method']=='reviewed_formula_unit_after_figure']
            self.assertEqual(len(rows),1)
            self.assertEqual(len(rows[0]['independent_margin_notes']),2)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                def point(key):
                    loc=names['source-'+key]
                    return loc['page'],(pymupdf.Point(loc['to'])*pdf[loc['page']].transformation_matrix).y
                self.assertEqual(point('intro')[0],point('last')[0])
                self.assertLess(point('caption'),point('intro'))
                self.assertLessEqual(point('intro'),point('last'))
                page=pdf[point('intro')[0]]
                self.assertLess(page.search_for('定义以下函数')[0].y1,page.search_for('=')[0].y0)
                for note,owner in [('note-a','before'),('note-b','after')]:
                    self.assertEqual(point(note)[0],point(owner)[0])
                text=''.join(p.get_text() for p in pdf)
                for value in ['独立旁注甲','独立旁注乙','定义以下函数']:
                    self.assertEqual(text.count(value),1)
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
