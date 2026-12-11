"""Whole illustration pages must not strand the next display's introduction."""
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


class FullPageFormulaFlowTests(unittest.TestCase):
    def source(self, root, note=False):
        path=root/'source.pdf'; image=root/'figure.png'
        with pymupdf.open() as pdf:
            first=pdf.new_page(width=500,height=700)
            first.insert_text((40,490),'The preceding paragraph keeps its note.',fontsize=10)
            first.insert_text((40,560),'Substitution gives the relation:',fontsize=10)
            first.insert_text((40,620),'1 An earlier note stays at its callout.',fontsize=8)
            second=pdf.new_page(width=500,height=700)
            second.draw_rect(pymupdf.Rect(75,120,375,290))
            second.insert_text((75,315),'Figure 1. Complete upper illustration.',fontsize=10)
            second.draw_rect(pymupdf.Rect(75,350,375,530))
            second.insert_text((75,555),'Figure 2. Complete lower illustration.',fontsize=10)
            second.get_pixmap(clip=pymupdf.Rect(75,120,375,290)).save(image)
            third=pdf.new_page(width=500,height=700)
            third.insert_text((150,130),'g = z - 1',fontsize=10)
            third.insert_text((40,180),'The next complete paragraph follows.',fontsize=10)
            pdf.save(path)
        def atom(key,page,kind,role,text,box):
            return dict(id=key,group=key,page=page,kind=kind,role=role,block_type=role,
                content=text,length=max(1,len(text)),bbox=box,extraction_method='native')
        atoms=[atom('body',0,'text','text','前段保留原脚注。',[.08,.68,.85,.71]),
               atom('intro',0,'text','text','代入可得以下关系：',[.08,.78,.85,.81])]
        if note:atoms.append(atom('note',0,'text','page_footnote','¹前段的脚注。',[.08,.86,.85,.89]))
        atoms += [atom('footer',0,'text','footer','Original footer',[.1,.94,.8,.96]),
                  atom('header',1,'text','header','Original header',[.1,.05,.8,.07])]
        for k,top,bottom,caption in [('upper',.17,.42,.46),('lower',.50,.76,.80)]:
            atoms += [dict(atom(k,1,'image','image','',[.15,top,.75,bottom]),asset=str(image)),
                      atom(k+'-caption',1,'text','image_caption','图'+('1 上图。' if k=='upper' else '2 下图。'),[.15,caption-.02,.8,caption])]
        atoms += [atom('third-header',2,'text','header','Original header',[.1,.05,.8,.07]),
                  atom('display',2,'display_math','equation','g=z-1',[.3,.16,.8,.2]),
                  atom('after',2,'text','text','下一完整段落。',[.08,.24,.8,.27])]
        index=SourceIndex(dict(source_pdf=str(path),source_page_count=3,atoms=atoms))
        notes=[]
        if note:
            n=index.ids['note'];notes=[dict(id='footnote',status='matched',lo=index.prefix[n],hi=index.prefix[n+1],
                insert_after=index.prefix[1],reference=dict(lo=0,hi=index.prefix[1]))]
        return index,notes

    def test_complete_page_and_independently_owned_footnote_preserve_source(self):
        for note in (False,True):
            with self.subTest(note=note),TemporaryDirectory() as tmp:
                index,notes=self.source(Path(tmp),note);before=deepcopy(index.source)
                row,=formula_flow_rows(index,pages=[1,2,3],page_notes=notes)
                self.assertEqual(row['prefix_atoms'],['intro'])
                self.assertEqual(row['following'],'display')
                self.assertEqual(row['figures'],['upper','lower'])
                self.assertEqual(row['bypassed_page_note_ids'],['footnote'] if note else [])
                self.assertEqual(index.source,before)

    def test_unknown_partial_carried_or_unreviewed_content_remains_a_barrier(self):
        for defect in ['scope','unknown_note','partial_note','carried_note','unmatched_note',
                       'caption_role','figure_overlap','caption_gap','target_prose','target_low',
                       'prefix_edit','caption_edit','registry','occupied','excluded','native_colon']:
            with self.subTest(defect=defect),TemporaryDirectory() as tmp:
                root=Path(tmp);index,notes=self.source(root,True);changed=[];registry=[];occupied=[];excluded=[]
                if defect=='unknown_note':notes=[]
                if defect=='partial_note':notes[0]['hi']-=1
                if defect=='carried_note':notes[0]['reference']['hi']=index.prefix[2]
                if defect=='unmatched_note':notes[0]['status']='unmatched'
                if defect=='caption_role':index.atoms[index.ids['upper-caption']]['role']='text'
                if defect=='figure_overlap':index.atoms[index.ids['lower']]['bbox'][1]=.43
                if defect=='caption_gap':index.atoms[index.ids['lower-caption']]['bbox'][1]=.86
                if defect=='target_prose':index.atoms[index.ids['display']]['kind']='text'
                if defect=='target_low':index.atoms[index.ids['display']]['bbox']=[.3,.3,.8,.35]
                if defect=='prefix_edit':changed=['intro']
                if defect=='caption_edit':changed=['upper-caption']
                if defect=='registry':registry=[dict(lo=index.prefix[index.ids['upper']],hi=index.prefix[index.ids['lower']],kind='figure')]
                if defect=='occupied':occupied=[dict(lo=index.prefix[1],hi=index.prefix[2])]
                if defect=='excluded':excluded=[dict(lo=index.prefix[2],hi=index.prefix[3])]
                if defect=='native_colon':
                    path=root/'no-colon.pdf'
                    with pymupdf.open(index.source['source_pdf']) as pdf:
                        pdf[0].add_redact_annot(pymupdf.Rect(30,545,400,565));pdf[0].apply_redactions()
                        pdf[0].insert_text((40,560),'Substitution gives a relation.',fontsize=10);pdf.save(path)
                    index.source['source_pdf']=str(path)
                self.assertEqual(formula_flow_rows(index,pages=[1,2] if defect=='scope' else [1,2,3],
                    page_notes=notes,changed=changed,registry=registry,occupied=occupied,exclusions=excluded),[])

    def test_actual_pdf_places_introduction_after_both_figures_with_its_display(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);index,_=self.source(root);project=root/'latex'
            exclusions=[dict(lo=index.prefix[n],hi=index.prefix[n+1],reason='source_marginal')
                        for n,a in enumerate(index.atoms) if a['role'] in {'header','footer'}]
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=exclusions,bold_spans=[],
                reviewed_formula_flow_pages=[1,2,3]),[],[],dict(title='整页插图与公式',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                def point(key):
                    dest=names['source-'+key]
                    return dest['page'],(pymupdf.Point(dest['to'])*pdf[dest['page']].transformation_matrix).y
                self.assertEqual(point('intro')[0],point('display')[0])
                self.assertLess(point('lower-caption'),point('intro'))
                self.assertLessEqual(point('intro'),point('display'))
                text=''.join(p.get_text() for p in pdf)
                for value in ['代入可得以下关系','上图','下图','下一完整段落']:
                    self.assertEqual(text.count(value),1)
