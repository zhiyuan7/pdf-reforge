"""Short indented formula introductions retain independently proved notes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.side_notes import explicit_side_note_rows, include_following_display
from book_pipeline.publishing.reviewed_margin_groups import _physical_body_lines


class IndentedMarginIntroductionTests(unittest.TestCase):
    def test_native_script_fragments_share_a_physical_line_only_with_font_and_geometry(self):
        for defect in ('none','ordinary_small','unknown_font','unraised_prime','second_baseline'):
            with self.subTest(defect=defect):
                def span(text,x,y,size,font,box):
                    return dict(text=text,origin=(x,y),size=size,font=font,bbox=box)
                first=span('The mean f',100,150,10,'LMRoman10-Regular',[100,142,150,152])
                prime=span('x' if defect=='ordinary_small' else '′',150,150,7,
                    'Times-Roman' if defect=='unknown_font' else 'CMSY7',
                    [150,146 if defect=='unraised_prime' else 141,153,151])
                script=span('i',150,153,7,'CMMI7',[150,148,153,154])
                tail=span(' is:',155,164 if defect=='second_baseline' else 150,10,
                          'LMRoman10-Regular',[155,142,170,152])
                # Three separate PDF line objects; native text is untouched.
                selected=[dict(spans=[first,prime]),dict(spans=[script]),dict(spans=[tail])]
                before=deepcopy(selected);rows=_physical_body_lines(selected,10)
                self.assertEqual(len(rows),1 if defect=='none' else 2 if defect=='second_baseline' else 0)
                self.assertEqual(selected,before)

    def source(self, root, defect='none'):
        path=root/'source.pdf'
        with pymupdf.open() as pdf:
            p=pdf.new_page(width=600,height=800)
            text='The mathematical argument in this ordinary paragraph continues here.'
            for y in [240,254,268]:p.insert_text((100,y),text,fontsize=10)
            intro='We can write the network equivalently in a single function:'
            p.insert_text((115,300),intro[:-1]+'.' if defect=='live_colon' else intro,fontsize=10)
            p.insert_text((460,307),'Problems 7.1-7.4',fontsize=8,
                          color=(0,0,0) if defect=='black' else (.2,.4,.6))
            lines=[l for b in p.get_text('dict')['blocks'] for l in b.get('lines',[])]
            main_lines=lines[:3];live_intro=next(l for l in lines if 'single function' in ''.join(s['text'] for s in l['spans']))
            right=max(l['bbox'][2] for l in main_lines)/600
            pdf.save(path)
        def atom(key,text,box,kind='text',role='text'):
            return dict(id=key,group=key,page=0,kind=kind,role=role,block_type=role,
                        content=text,length=len(text),bbox=box,extraction_method='native')
        ib=[v/(600 if n%2==0 else 800) for n,v in enumerate(live_intro['bbox'])]
        atoms=[atom('body','这是完整数学正文。'*8,[100/600,225/800,right,273/800]),
               atom('note','习题7.1–7.4',[460/600,298/800,535/600,310/800]),
               atom('intro','我们可以等价地将网络写成单个函数：',ib),
               atom('display',r'y=f[x,\phi]',[(115/600),330/800,right,360/800],
                    'display_math','equation')]
        if defect=='missing_witness':atoms=atoms[1:]
        if defect=='other_column':atoms[0]['bbox'][0]=.3
        if defect=='no_display':atoms[-1]['kind']='text'
        if defect=='tall_display':atoms[-1]['bbox'][3]=.8
        if defect=='ocr':atoms[-2]['extraction_method']='ocr'
        if defect=='no_colon':atoms[-2]['content']=atoms[-2]['content'][:-1]+'。'
        return SourceIndex(dict(source_pdf=str(path),atoms=atoms))

    def test_live_column_proof_attaches_only_reviewed_bounded_introduction(self):
        defects=['none','unreviewed','live_colon','no_colon','missing_witness','other_column',
                 'no_display','tall_display','ocr','black','changed','excluded','display_changed']
        for defect in defects:
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                index=self.source(Path(name),defect)
                before=deepcopy(index.source)
                changed=['body'] if defect=='changed' else ['display'] if defect=='display_changed' else []
                excluded=[dict(lo=0,hi=index.prefix[1])] if defect=='excluded' else []
                rows=explicit_side_note_rows(index,reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                                             changed=changed,exclusions=excluded)
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    row=rows[0]
                    self.assertEqual(index.text(*row['note_ranges'][0]),'习题7.1–7.4')
                    self.assertEqual(row['main_column_evidence']['witnesses'],['body'])
                    self.assertIn('following_range',include_following_display(index,rows)[0])
                self.assertEqual(index.source,before)

    def test_interleaved_note_can_witness_long_display_without_boxing_it(self):
        for defect in ('none','short_display','intervening_prose','changed_note',
                       'excluded_note','wrong_page','unreviewed','too_tall'):
            with self.subTest(defect=defect), TemporaryDirectory() as name:
                source=self.source(Path(name))
                body,note,intro,display=source.atoms
                # Native reading order puts the narrow note after its owner.
                display['bbox'][3]=display['bbox'][1]+(.04 if defect=='short_display' else .18)
                if defect=='too_tall':display['bbox'][3]=.8
                if defect=='wrong_page':note['page']=1
                atoms=[body,intro,note,display]
                if defect=='intervening_prose':
                    extra=dict(intro,id='extra',group='extra',content='另外一段正文',length=6)
                    atoms.insert(3,extra)
                index=SourceIndex(dict(source_pdf=source.source['source_pdf'],atoms=atoms))
                before=deepcopy(index.source)
                rows=explicit_side_note_rows(index,
                    reviewed_prose_pages=[] if defect=='unreviewed' else [1],
                    changed=['note'] if defect=='changed_note' else [],
                    exclusions=[dict(lo=index.prefix[2],hi=index.prefix[3])]
                               if defect=='excluded_note' else [])
                self.assertEqual(len(rows),int(defect in {'none','short_display'}))
                if rows:
                    self.assertEqual(rows[0]['main_column_evidence']['witnesses'],['body'])
                    self.assertEqual(rows[0]['note_ranges'],[index.prefix[2:4]])
                    extended=include_following_display(index,rows)[0]
                    self.assertEqual('following_range' in extended,defect=='short_display')
                self.assertEqual(index.source,before)


if __name__=='__main__':unittest.main()
