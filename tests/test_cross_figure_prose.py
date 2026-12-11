from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import write_project


class CrossFigureProseTests(unittest.TestCase):
    def source(self, root, *, stop=False, indent=0, font_size=10, plain=False, split_word=False):
        path = root/'original.pdf'
        text = ('The careful search makes little dif-' if split_word else
                'The model combines several smaller networks; one')+('.' if stop else '')
        width = pymupdf.get_text_length(text, fontsize=10)
        right_page = 1 if plain else 2
        specs = [(0, 40, 530, text, 10), (right_page, 40+indent, 130 if plain else 260,
                 'ference between the methods.' if split_word else
                 'interpretation completes this sentence.', font_size)]
        atoms = []
        with pymupdf.open() as pdf:
            for _ in range(3): pdf.new_page(width=500, height=700)
            for n, x, y, content, size in specs:
                pdf[n].insert_text((x,y),content,fontsize=size)
                box = [x/500, (y-1.075*size)/700, (40+width)/500, (y+.3*size)/700]
                atoms.append(dict(id='left' if n==0 else 'right',group=str(n),page=n,
                    kind='text',role='text',block_type='text',content=content,
                    length=len(content),bbox=box,extraction_method='native'))
            following='After the figures, a new paragraph starts.'
            pdf[2].insert_text((40,370),following,fontsize=10)
            pdf.save(path)
        im = root/'diagram.png'
        pix = pymupdf.Pixmap(pymupdf.csRGB,pymupdf.IRect(0,0,250,280),False)
        pix.clear_with(180);pix.save(im)
        figure = dict(id='figure',group='figure',page=1,kind='image',role='image_body',
            block_type='image',content='',length=1,bbox=[.1,.2,.8,.6],asset=str(im),extraction_method='native')
        caption = dict(id='caption',group='caption',page=1,kind='text',role='image_caption',
            block_type='image_caption',content='Figure 1. A complete diagram.',length=29,
            bbox=[.15,.62,.75,.65],extraction_method='native')
        return SourceIndex(dict(source_pdf=str(path),source_page_count=3,
            atoms=[atoms[0],*([] if plain else [figure,caption]),atoms[1],dict(id='following',group='following',
                page=2,kind='text',role='text',block_type='text',content=following,
                length=len(following),bbox=[.08,.51,.55,.54],extraction_method='native')]))

    def test_live_native_boundary_moves_only_continuation_and_keeps_source(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name)); before = deepcopy(index.source)
            rows = cross_figure_prose(index)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['figures'],['figure'])
            self.assertEqual(rows[0]['moved_range'],index.prefix[3:5])
            self.assertEqual(index.source,before)
            self.assertEqual(cross_figure_prose(index,pages=[1,3]),[])
            self.assertEqual(cross_figure_prose(index,pages=[]),[])
            self.assertEqual(len(cross_figure_prose(index,pages=[1,2,3])),1)
            for a in (index.atoms[0], index.atoms[-1]):
                a.update(content='译文仍使用原文段落证据',length=12)
            self.assertEqual(len(cross_figure_prose(SourceIndex(index.source))),1)

    def test_translation_punctuation_does_not_override_live_source_boundary(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name))
            index.atoms[0].update(content='译文错误地加上了句号。',length=12)
            self.assertEqual(len(cross_figure_prose(SourceIndex(index.source))),1)

    def test_reviewed_sentence_can_cross_multiple_complete_figure_pages(self):
        for defect in ['none', 'unreviewed', 'partial_review', 'empty_page', 'body', 'heading']:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                root=Path(name); index=self.source(root); path=root/'two-figures.pdf'
                with pymupdf.open(index.source['source_pdf']) as pdf:
                    pdf.new_page(pno=2, width=500, height=700)
                    pdf.save(path)
                atoms=deepcopy(index.atoms)
                for a in atoms[3:]: a['page']+=1
                more=[dict(a,id=a['id']+'-second',group=a['group']+'-second',page=2)
                      for a in atoms[1:3]]
                if defect=='empty_page': more=more[1:]
                if defect in {'body','heading'}:
                    more[1].update(role='text' if defect=='body' else 'paragraph_title',
                                   block_type='text' if defect=='body' else 'paragraph_title')
                index=SourceIndex(dict(index.source,source_pdf=str(path),source_page_count=4,
                                       atoms=[*atoms[:3],*more,*atoms[3:]]))
                before=deepcopy(index.source)
                pages=None if defect=='unreviewed' else [1,2,4] if defect=='partial_review' else [1,2,3,4]
                rows=cross_figure_prose(index,pages=pages)
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    self.assertEqual(rows[0]['figures'],['figure','figure-second'])
                    self.assertEqual(rows[0]['source_pages'],[1,4])
                self.assertEqual(index.source,before)

    def test_reviewed_captioned_table_preserves_cells_and_moves_only_continuation(self):
        for defect in ['none','unreviewed','no_caption','changed','caption_overlap','ocr_unreviewed']:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name));atoms=deepcopy(index.atoms)
                atoms[1].update(kind='table',role='table_body',block_type='table',
                    content='<table><tr><td>Prediction</td><td>Domain</td></tr></table>')
                atoms[1]['length']=len(atoms[1]['content'])
                atoms[2].update(group='figure',role='table_caption',block_type='table')
                if defect=='no_caption':atoms[2]['role']='text'
                if defect=='caption_overlap':atoms[2]['bbox'][1]=.5
                if defect=='ocr_unreviewed':
                    for a in atoms[1:3]:a['extraction_method']='ocr'
                index=SourceIndex(dict(index.source,atoms=atoms));before=deepcopy(index.source)
                rows=cross_figure_prose(index,pages=None if defect=='unreviewed' else [1,2,3],
                    changed=['figure'] if defect=='changed' else [])
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    self.assertEqual(rows[0]['figures'],['figure'])
                    self.assertEqual(rows[0]['moved_range'],index.prefix[3:5])
                self.assertEqual(index.source,before)

    def test_edited_intervening_caption_keeps_its_position_and_allows_continuation(self):
        with tempfile.TemporaryDirectory() as name:
            index = self.source(Path(name)); before = deepcopy(index.source)
            row, = cross_figure_prose(index, changed=['caption'], pages=[1,2,3])
            self.assertEqual(row['moved_range'], index.prefix[3:5])
            self.assertEqual(index.source, before)
            for key in ['left', 'right', 'figure']:
                self.assertEqual(cross_figure_prose(index, changed=[key], pages=[1,2,3]), [])
            # A text edit cannot turn an unknown note into a caption obstacle.
            index.atoms[2]['role'] = 'aside_text'
            self.assertEqual(cross_figure_prose(SourceIndex(index.source),
                changed=['caption'], pages=[1,2,3]), [])

    def test_reviewed_figure_page_can_resume_below_upper_page_cutoff(self):
        for defect in ['none', 'indent', 'sentence_end', 'body_between', 'too_low', 'no_figure']:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                root=Path(name)
                index=self.source(root, stop=defect=='sentence_end')
                path=root/'lower-continuation.pdf';right=index.atoms[3]
                y=620 if defect=='too_low' else 500
                x=50 if defect=='indent' else 40
                with pymupdf.open(index.source['source_pdf']) as pdf:
                    page=pdf[2]
                    page.add_redact_annot(pymupdf.Rect(0,240,500,400));page.apply_redactions()
                    page.insert_text((x,y),right['content'],fontsize=10)
                    if defect=='body_between':page.insert_text((40,430),'Unrelated body.',fontsize=10)
                    pdf.save(path)
                right['bbox']=[x/500,(y-10.75)/700,index.atoms[0]['bbox'][2],(y+3)/700]
                atoms=list(index.atoms)
                if defect=='body_between':
                    atoms.insert(3,dict(right,id='obstacle',group='obstacle',content='Unrelated body.',length=15,
                                        bbox=[.08,419.25/700,right['bbox'][2],433/700]))
                if defect=='no_figure':atoms=atoms[:1]+atoms[3:]
                index=SourceIndex(dict(index.source,source_pdf=str(path),atoms=atoms))
                before=deepcopy(index.source)
                self.assertEqual(cross_figure_prose(index), [])
                rows=cross_figure_prose(index,pages=[1,2,3])
                self.assertEqual(len(rows),int(defect=='none'))
                self.assertEqual(index.source,before)

    def test_parenthesized_reference_can_resume_a_source_sentence(self):
        for prefix, expected in [('(figure 4.2). ', 1), ('(a) ', 0), ('(1) ', 0),
                                 ('(x + y) ', 0), ('(Figure 4.2). ', 0)]:
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as name:
                root=Path(name);index=self.source(root);path=root/'parenthesis.pdf'
                atom=index.atoms[3]
                with pymupdf.open(index.source['source_pdf']) as pdf:
                    page=pdf[2]
                    page.add_redact_annot(pymupdf.Rect(0,240,500,365));page.apply_redactions()
                    text=prefix+atom['content']
                    # Preserve the original column witness and baseline.
                    page.insert_text((40,260),text,fontsize=10)
                    pdf.save(path)
                atom.update(content=text,length=len(text),
                    bbox=[.08,249.25/700,(40+pymupdf.get_text_length(text,fontsize=10))/500,263/700])
                # A short source line alone must not redefine the column.
                # Reuse the left paragraph's proven full width in both boxes.
                atom['bbox'][2]=index.atoms[0]['bbox'][2]
                index=SourceIndex(dict(index.source,source_pdf=str(path)))
                self.assertEqual(len(cross_figure_prose(index)),expected)

    def test_short_display_introduction_requires_independent_column_evidence(self):
        for defect in ('none', 'no_column', 'indent', 'no_display'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                index = self.source(root)
                path = root/'short-introduction.pdf'
                intro = 'attention, compute the following:'
                proof = index.atoms[0]['content']
                with pymupdf.open(index.source['source_pdf']) as pdf:
                    page = pdf[2]
                    page.add_redact_annot(pymupdf.Rect(0, 240, 500, 400))
                    page.apply_redactions()
                    page.insert_text((40, 260), intro, fontsize=10)
                    x = 55 if defect == 'indent' else 40
                    for y in (400, 412):
                        page.insert_text((x, y), proof, fontsize=10)
                    pdf.save(path)
                width = pymupdf.get_text_length(proof, fontsize=10)
                right = dict(index.atoms[3], content=intro, length=len(intro),
                             bbox=[.08, 249.25/700, (40+pymupdf.get_text_length(intro,fontsize=10))/500, 263/700])
                display = dict(id='display',group='display',page=2,kind='display_math',
                               role='equation' if defect != 'no_display' else 'text',
                               block_type='equation',content='q=k',length=3,bbox=[.2,.42,.6,.45])
                column = dict(index.atoms[-1], content=proof+' '+proof, length=len(proof)*2+1,
                              bbox=[x/500,389.25/700,(x+width)/500,415/700])
                index = SourceIndex(dict(index.source, source_pdf=str(path),
                    atoms=[*index.atoms[:3],right,display,*([column] if defect!='no_column' else [])]))
                before = deepcopy(index.source)
                rows = cross_figure_prose(index)
                self.assertEqual(len(rows),1 if defect=='none' else 0)
                self.assertEqual(index.source,before)

    def test_consecutive_page_continuations_need_no_intervening_figure(self):
        for defect in ('none','period','indent','font','gap','body','heading'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                index=self.source(Path(name),plain=True,stop=defect=='period',
                    indent=16 if defect=='indent' else 0,font_size=7 if defect=='font' else 10)
                registry=[]
                if defect=='gap':index.atoms[1]['page']=2
                if defect=='body':
                    middle=deepcopy(index.atoms[0]);middle.update(id='middle',group='middle',
                        content='A distinct paragraph.',bbox=[.08,.4,.54,.44])
                    index=SourceIndex(dict(index.source,atoms=[index.atoms[0],middle,*index.atoms[1:]]))
                if defect=='heading':registry=[dict(lo=index.prefix[1],hi=index.prefix[2],kind='section')]
                rows=cross_figure_prose(index,registry,pages=[1,2,3])
                if defect=='none':
                    self.assertEqual(len(rows),1)
                    self.assertEqual(rows[0]['method'],'native_sentence_across_pages')
                    self.assertEqual(rows[0]['figures'],[])
                else:self.assertEqual(rows,[])

    def test_reviewed_translation_can_join_a_source_word_split(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name),plain=True,split_word=True)
            # English keeps the existing spelling until a separate word repair.
            self.assertEqual(cross_figure_prose(index,pages=[1,2]),[])
            index.source['translation']=dict(target_language='zh')
            index.atoms[0].update(content='仔细搜索时，方法之间几乎没有',length=len('仔细搜索时，方法之间几乎没有'))
            index.atoms[1].update(content='差异。',length=3)
            index=SourceIndex(index.source)
            self.assertEqual(len(cross_figure_prose(index,pages=[1,2])),1)
            self.assertEqual(cross_figure_prose(index,pages=[]),[])

    def test_translated_word_split_compiles_as_one_paragraph(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root,plain=True,split_word=True)
            index.source['translation']=dict(target_language='zh')
            index.atoms[0].update(content='仔细搜索时，方法之间几乎没有',length=len('仔细搜索时，方法之间几乎没有'))
            index.atoms[1].update(content='差异。',length=3)
            index=SourceIndex(index.source);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='译文续句',author=''),
                load_config(),project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(names['source-left']['page'],names['source-right']['page'])
                blocks=[''.join(b[4].split()) for p in pdf for b in p.get_text('blocks') if b[6]==0]
                self.assertTrue(any('仔细搜索时，方法之间几乎没有差异。' in b for b in blocks))

    def test_reviewed_ocr_needs_live_native_geometry_and_explicit_scope(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name),plain=True)
            index.atoms[1]['extraction_method']='ocr'
            self.assertEqual(cross_figure_prose(index,pages=[1,2]),[])
            self.assertEqual(len(cross_figure_prose(index,pages=[1,2],ocr_pages=[2])),1)
            # A scan has no native text evidence even after explicit review.
            with pymupdf.open(index.source['source_pdf']) as pdf:
                path=Path(name)/'scan.pdf'
                with pymupdf.open() as scan:
                    for page in pdf:
                        new=scan.new_page(width=page.rect.width,height=page.rect.height)
                        new.insert_image(new.rect,stream=page.get_pixmap().tobytes('png'))
                    scan.save(path)
            index.source['source_pdf']=str(path)
            self.assertEqual(cross_figure_prose(index,pages=[1,2],ocr_pages=[2]),[])

    def test_reviewed_ocr_padding_tightens_to_glyphs_but_keeps_real_indent(self):
        for indent in (0,16):
            with self.subTest(indent=indent), tempfile.TemporaryDirectory() as name:
                root=Path(name);index=self.source(root,plain=True)
                old=Path(index.source['source_pdf']);new=root/'padded.pdf'
                with pymupdf.open(old) as pdf:
                    pdf.delete_page(1)
                    page=pdf.new_page(pno=1,width=500,height=700)
                    page.insert_text((40+indent,130),'interpretation completes',fontsize=10)
                    page.insert_text((40,144),'this sentence.',fontsize=10)
                    pdf.save(new)
                right=index.atoms[1]
                text='interpretation completes this sentence.'
                right.update(extraction_method='ocr',content=text,length=len(text),
                    bbox=[(40-4.1)/500,(130-10.75)/700,index.atoms[0]['bbox'][2],147/700])
                index=SourceIndex(dict(index.source,source_pdf=str(new)))
                rows=cross_figure_prose(index,pages=[1,2],ocr_pages=[2])
                self.assertEqual(len(rows),int(indent==0))

    def test_owned_main_can_continue_but_other_occupied_content_remains_blocked(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name))
            own=dict(method='explicit_geometric_side_note',lo=index.prefix[0],hi=index.prefix[1],
                     main_range=index.prefix[0:2],note_ranges=[index.prefix[2:4]])
            index.atoms[2]['role']='aside_text'
            self.assertEqual(cross_figure_prose(index,occupied=[own]),[])
            rows=cross_figure_prose(index,occupied=[own],owned_notes=[own])
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['side_note_owner_range'],own['main_range'])
            for defect in ('display','table','ambiguous','other_occupied','wrong_note','right_owner'):
                owner=deepcopy(own);occupied=[owner];owners=[owner]
                if defect=='display':owner['following_range']=[1,2]
                if defect=='table':owner['table']={'lo':0,'hi':1}
                if defect=='ambiguous':owners.append(deepcopy(owner))
                if defect=='other_occupied':occupied.append(dict(lo=owner['lo']+1,hi=owner['hi']))
                if defect=='wrong_note':owner['note_ranges']=[index.prefix[1:3]]
                if defect=='right_owner':
                    owners.append(dict(method='explicit_geometric_side_note',lo=index.prefix[3],hi=index.prefix[4],
                        main_range=index.prefix[3:5],note_ranges=[index.prefix[1:3]]))
                with self.subTest(defect=defect):
                    self.assertEqual(cross_figure_prose(index,occupied=occupied,owned_notes=owners),[])

    def test_owned_side_note_and_cross_page_sentence_compile_together_once(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root,plain=True)
            original=Path(index.source['source_pdf']);changed=root/'with-note.pdf'
            left=index.atoms[0];x=left['bbox'][2]*500+20
            with pymupdf.open(original) as pdf:
                pdf[0].insert_text((40,450),left['content'],fontsize=10)
                pdf[0].insert_text((x,450),'Earlier note',fontsize=7)
                pdf[0].insert_text((x,530),'See details',fontsize=7)
                pdf.save(changed)
            note=dict(id='note',group='note',page=0,kind='text',role='aside_text',
                block_type='aside_text',content='See details',length=len('See details'),
                bbox=[x/500,(530-7*1.075)/700,
                      (x+pymupdf.get_text_length('See details',fontsize=7))/500,(530+7*.3)/700],
                extraction_method='native')
            prior=dict(id='prior',group='prior',page=0,kind='text',role='text',block_type='text',
                content=left['content'],length=left['length'],
                bbox=[40/500,(450-10.75)/700,left['bbox'][2],453/700],extraction_method='native')
            prior_note=dict(note,id='prior-note',group='prior-note',content='Earlier note',length=len('Earlier note'),
                bbox=[x/500,(450-7*1.075)/700,
                      (x+pymupdf.get_text_length('Earlier note',fontsize=7))/500,(450+7*.3)/700])
            index=SourceIndex(dict(index.source,source_pdf=str(changed),
                                   atoms=[prior,left,prior_note,note,*index.atoms[1:]]))
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='Owner continuation',author=''),
                load_config(),project,sample_mode=True)
            moves=[r for r in audit['source_order_layout'] if r.get('side_note_owner_range')]
            self.assertEqual(len(moves),1)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(names['source-left']['page'],names['source-right']['page'])
                self.assertEqual(names['source-left']['page'],names['source-note']['page'])
                text=' '.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('interpretation completes'),1)
                self.assertEqual(text.count('See details'),1)
                self.assertEqual(text.count('Earlier note'),1)
                blocks=[b[4] for p in pdf for b in p.get_text('blocks') if b[6]==0]
                self.assertTrue(any('networks; one' in b and 'interpretation completes' in b for b in blocks))

    def test_continuation_carries_its_note_before_the_figure_with_entire_prefix(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root)
            original=Path(index.source['source_pdf']);changed=root/'right-note.pdf'
            left,right=index.atoms[0],index.atoms[3]
            x=left['bbox'][2]*500+20
            with pymupdf.open(original) as pdf:
                pdf[0].insert_text((40,516),left['content'],fontsize=10)
                page=pdf[2]
                page.add_redact_annot(pymupdf.Rect(39,245,280,265))
                page.apply_redactions()
                right['content']='interpretation completes the example sentence.'
                right['length']=len(right['content'])
                page.insert_text((40,260),right['content'],fontsize=10)
                pdf[2].insert_text((x,260),'See Appendix',fontsize=7,color=(.2,.4,.6))
                pdf.save(changed)
            note=dict(id='right-note',group='right-note',page=2,kind='text',role='text',block_type='text',
                content='See Appendix',length=12,extraction_method='native',
                bbox=[x/500,(260-7*1.075)/700,
                      (x+pymupdf.get_text_length('See Appendix',fontsize=7))/500,(260+7*.3)/700])
            prefix=dict(left,id='prefix',group='prefix',content='Earlier part of this paragraph; ',length=32,
                        bbox=[.08,(516-10.75)/700,left['bbox'][2],519/700])
            prefix['length']=len(prefix['content'])
            index=SourceIndex(dict(index.source,source_pdf=str(changed),
                atoms=[prefix,*index.atoms[:4],note,*index.atoms[4:]]))
            project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_prose_pages=[1],reviewed_cross_figure_pages=[1,2,3]),
                [],[],dict(title='Continuation note',author=''),load_config(),project,sample_mode=True)
            moves=[r for r in audit['source_order_layout'] if r.get('continuation_note_owner_range')]
            self.assertEqual(len(moves),1,str(audit['source_order_layout']))
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names();text=' '.join(p.get_text() for p in pdf)
                for atom in ['prefix','left','right','right-note']:
                    self.assertEqual(names['source-'+atom]['page'],names['source-prefix']['page'])
                self.assertEqual(text.count('See Appendix'),1)
                self.assertEqual(text.count('interpretation completes'),1)
                page=pdf[names['source-prefix']['page']]
                # Nearby note ink may split a PDF text block. Check actual
                # consecutive body baselines, independent of word wrapping,
                # first-line indentation or text-block grouping by the reader.
                end=page.search_for('example sentence.')[0].y1
                lines=sorted((l for b in page.get_text('dict')['blocks'] for l in b.get('lines',[])
                    if l['bbox'][1]<end and max(s['size'] for s in l['spans'])>=10),
                    key=lambda l:l['bbox'][1])
                self.assertGreaterEqual(len(lines),2)
                self.assertTrue(all(z['bbox'][1]-a['bbox'][1] < 1.75*max(s['size'] for s in a['spans'])
                                    for a,z in zip(lines,lines[1:])))
                self.assertIn('paragraph; The model',page.get_text())
                self.assertGreaterEqual(names['source-figure']['page'],names['source-right']['page'])

    def test_plain_page_join_compiles_as_one_paragraph_without_duplication(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root,plain=True);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='Page continuation',author=''),
                load_config(),project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail'])
            self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(names['source-left']['page'],names['source-right']['page'])
                text=' '.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('interpretation completes'),1)
                blocks=[b[4] for p in pdf for b in p.get_text('blocks') if b[6]==0]
                self.assertTrue(any('networks; one' in b and 'interpretation completes' in b for b in blocks))

    def test_sentence_indent_font_boundaries_and_unproven_content_stop_motion(self):
        for defect in ('period','indent','font','heading','excluded','occupied','edit','no_source',
                       'ocr','display','body','unmatched_note','unselected_page','panel','recovery'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index = self.source(Path(name),stop=defect=='period',
                                    indent=16 if defect=='indent' else 0,
                                    font_size=7 if defect=='font' else 10)
                registry=[];excluded=[];occupied=[];changed=[]
                span=dict(lo=index.prefix[3],hi=index.prefix[4])
                if defect=='heading':registry=[dict(span,kind='section')]
                if defect=='excluded':excluded=[dict(span,reason='outside_scope')]
                if defect=='occupied':occupied=[span]
                if defect=='edit':changed=['right']
                if defect=='no_source':index.source['source_pdf']=''
                if defect=='ocr':index.atoms[index.ids['right']]['extraction_method']='ocr'
                if defect=='display':index.atoms[2]['kind']='display_math'
                if defect=='body':index.atoms[2].update(role='text',block_type='text')
                if defect=='unmatched_note':index.atoms[2]['role']='page_footnote'
                if defect=='unselected_page':index.atoms[1]['page']=2;index.atoms[2]['page']=2
                if defect=='panel':index.atoms[1]['source_panel']='panel'
                if defect=='recovery':index.atoms[1]['recovery_issue']='unknown'
                self.assertEqual(cross_figure_prose(index,registry,excluded,occupied,changed=changed),[])

    def test_only_matched_footnote_may_be_bypassed(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));index.atoms[2]['role']='page_footnote'
            note=dict(lo=index.prefix[2],hi=index.prefix[3],status='matched')
            self.assertEqual(len(cross_figure_prose(index,notes=[note])),1)
            note['status']='unmatched'
            self.assertEqual(cross_figure_prose(index,notes=[note]),[])

    def test_independently_proven_running_header_does_not_interrupt_a_sentence(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name));index.atoms[2].update(role='paragraph_title',block_type='paragraph_title')
            self.assertEqual(cross_figure_prose(index),[])
            span=dict(lo=index.prefix[2],hi=index.prefix[3],reason='source_marginal')
            self.assertEqual(cross_figure_prose(index,exclusions=[span]),[])
            proven=dict(span,method='native_repeated_ruled_running_header')
            self.assertEqual(len(cross_figure_prose(index,exclusions=[proven])),1)
            # A real heading elsewhere in the interval remains a barrier.
            index.atoms[1].update(kind='text',role='paragraph_title')
            self.assertEqual(cross_figure_prose(index,exclusions=[proven]),[])

    def test_a_continuation_with_a_footnote_reference_is_not_moved_alone(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name))
            note=dict(lo=index.prefix[2],hi=index.prefix[3],status='matched',
                      reference=dict(lo=index.prefix[3]+2,hi=index.prefix[3]+3))
            self.assertEqual(cross_figure_prose(index,notes=[note]),[])

    def noted_source(self, root):
        index = self.source(root)
        right = index.atoms[3]
        right.update(content='interpretation¹ completes this sentence².', length=41)
        atoms = deepcopy(index.atoms)
        for number in (1, 2):
            text = f'{number} Unique carried footnote {number}.'
            atoms.append(dict(id=f'note{number}', group=f'note{number}', page=2,
                kind='text', role='page_footnote', block_type='page_footnote',
                content=text, length=len(text), bbox=[.08,.86+number*.025,.7,.88+number*.025],
                extraction_method='native'))
        index = SourceIndex(dict(index.source, atoms=atoms))
        notes = []
        for number, marker in enumerate(('¹','²'), 1):
            start = index.prefix[3] + right['content'].index(marker)
            lo, hi = index.prefix[4+number:6+number]
            notes.append(dict(id=f'carried{number}', status='matched', page=3,
                lo=lo, hi=hi, marker=dict(text=str(number),style='number',number=str(number)),
                marker_lo=lo, marker_hi=lo+1, insert_after=start+1,
                reference=dict(lo=start,hi=start+1,edited_lo=start,edited_hi=start+1),
                anchor=f'book-carried{number}', reference_anchor=f'ref-carried{number}',
                reason='unique_same_page_marker'))
        return index, notes

    def test_complete_matched_page_notes_move_only_with_their_own_callouts(self):
        for defect in ('none','unmatched','other_page','partial_reference','edited_reference',
                       'changed_body','image_body','body_above','excluded_body','boxed_owner'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                index, notes = self.noted_source(Path(name))
                changed, exclusions, owned = [], [], []
                if defect=='unmatched':notes[0]['status']='unmatched'
                if defect=='other_page':notes[0]['page']=2
                if defect=='partial_reference':notes[0]['reference']['hi']=index.prefix[4]+1
                if defect=='edited_reference':notes[0]['reference']['edited_lo']+=1
                if defect=='changed_body':changed=['note1']
                if defect=='image_body':index.atoms[5]['kind']='image'
                if defect=='body_above':index.atoms[5]['bbox'][1]=.2
                if defect=='excluded_body':exclusions=[dict(lo=notes[0]['lo'],hi=notes[0]['hi'])]
                if defect=='boxed_owner':
                    owned=[dict(method='native_small_font_side_note',lo=index.prefix[3],hi=index.prefix[4],
                                main_range=index.prefix[3:5],note_ranges=[index.prefix[5:7]])]
                rows=cross_figure_prose(index,notes=notes,changed=changed,exclusions=exclusions,
                                       owned_notes=owned)
                self.assertEqual(len(rows),1 if defect=='none' else 0)
                if rows:self.assertEqual(rows[0]['moved_footnote_ids'],['carried1','carried2'])

    def test_only_independently_owned_panel_letters_can_be_bypassed(self):
        with tempfile.TemporaryDirectory() as name:
            index=self.source(Path(name))
            label=dict(index.atoms[2],id='panel',group='panel',role='text',block_type='text',
                       content='b)',length=2,bbox=[.1,.17,.13,.19])
            index=SourceIndex(dict(index.source,atoms=[*index.atoms[:1],label,*index.atoms[1:]]))
            self.assertEqual(cross_figure_prose(index),[])
            proof=dict(members=['figure','panel'])
            rows=cross_figure_prose(index,image_rows=[proof])
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['figures'],['figure'])
            self.assertEqual(cross_figure_prose(index,image_rows=[proof],changed=['panel']),[])

    def test_compiled_continuation_keeps_multiple_footnotes_at_their_inline_references(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index,notes=self.noted_source(root);project=root/'latex'
            cfg=load_config();cfg['float_assets']=True
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2,3],page_footnotes=notes),
                [],[],dict(title='Carried notes',author=''),cfg,project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                for note in notes:
                    self.assertEqual(names[note['reference_anchor']]['page'],names[note['anchor']]['page'])
                page=pdf[names['source-right']['page']]
                blocks=[b[4] for b in page.get_text('blocks') if b[6]==0]
                self.assertTrue(any('networks; one' in b and 'interpretation' in b
                                    and 'completes this sentence' in b for b in blocks))
                text=' '.join(p.get_text() for p in pdf)
                for number in (1,2):self.assertEqual(text.count(f'Unique carried footnote {number}.'),1)
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())

    def test_compiled_sentence_is_uninterrupted_and_figures_retain_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            cfg=load_config();cfg['float_assets']=True
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2,3]),
                [],[],dict(title='Continuation',author=''),cfg,project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            unreviewed=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Unreviewed',author=''),cfg,root/'unreviewed',sample_mode=True)
            self.assertFalse(any(r['method']=='native_sentence_across_figures'
                                 for r in unreviewed['source_order_layout']))
            self.assertEqual(len([r for r in audit['source_order_layout']
                                  if r['method']=='native_sentence_across_figures']),1)
            with pymupdf.open(project/'main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertTrue(set(audit['source_anchors'].values())<=names.keys())
                left=names['source-left'];right=names['source-right'];image=names['source-figure']
                self.assertEqual(left['page'],right['page'])
                self.assertLessEqual(right['page'],image['page'])
                following=names['source-following']
                self.assertTrue(following['page']>image['page'] or (
                    following['page']==image['page'] and following['to'][1]<image['to'][1]))
                text=' '.join(p.get_text() for p in pdf)
                self.assertEqual(text.count('interpretation completes'),1)
                blocks=[b[4] for b in pdf[right['page']].get_text('blocks') if b[6]==0]
                self.assertTrue(any('networks; one' in b and 'interpretation completes' in b for b in blocks))
