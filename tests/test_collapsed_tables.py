from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.ingestion.collapsed_tables import recover_collapsed_table
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.config import executable, load_config
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import table_tex, write_project
from book_pipeline.publishing.native_tables import native_table_captions


class CollapsedTableTests(unittest.TestCase):
    def source(self, defect='none'):
        pdf = pymupdf.open()
        page = pdf.new_page(width=500,height=700)
        bounds = [80,180,280,420]
        for y in ([120,160] if defect=='rules' else [120,160,250]):
            page.draw_line((80,y),(420,y),width=.5)
        for y in [170,210]:
            if defect=='unshaded':
                continue
            for left,right in zip(bounds,bounds[1:]):
                page.draw_rect((left+(3 if defect=='gap' else 0),y,right,y+20),
                               color=None,fill=(.8,.8,.8))
        cells = [[['Model'],['Sample','quality'],['Score']],
                 [['Alpha'],['?'],['n/a']], [['Beta'],['?'],['?']],
                 [['Gamma'],['n/a'],['?']]]
        for row,cy in zip(cells,[140,185,205,225]):
            for col,parts in enumerate(row):
                for n,text in enumerate(parts):
                    page.insert_text((bounds[col]+8,cy+n*12),text,fontsize=8)
        if defect=='foreign':page.insert_text((260,198),'Unexpected',fontsize=8)
        original='\n'.join(s for row in cells for cell in row for s in cell)
        translated=original.replace('Model','模型').replace('Sample','样本').replace('quality','质量').replace('Score','评分')
        if defect=='changed_mark':translated=translated.replace('?', '!',1)
        if defect=='line_break':translated=translated.replace('样本\n质量','样本质量')
        if defect=='changed_source':original=original.replace('Alpha','Other')
        old=dict(type='table_caption',bbox=[.17,.18,.82,.33],content=original)
        block=dict(old,content=translated)
        if defect=='role':block['type']='text'
        return pdf,page,block,old

    def test_live_grid_and_every_original_line_must_agree(self):
        for defect in ['none','rules','unshaded','gap','foreign','changed_mark','line_break','changed_source','role']:
            with self.subTest(defect=defect):
                pdf,page,block,old=self.source(defect)
                before=deepcopy(block)
                result=recover_collapsed_table(block,old,page)
                self.assertEqual(result is not None,defect=='none')
                self.assertEqual(block,before)
                if result:
                    self.assertEqual(result['cells'][0],['模型','样本 质量','评分'])
                    self.assertEqual(result['row_colors'],[None,'#CCCCCC',None,'#CCCCCC'])
                pdf.close()

    def test_row_colors_and_crosses_are_safe_and_visible_tex(self):
        html='<table><tr><th>A</th><th>B</th></tr><tr bgcolor="#C7C8CA"><td>✓</td><td>✗</td></tr></table>'
        tex=table_tex(html)
        self.assertIn(r'\rowcolor[HTML]{C7C8CA}',tex)
        self.assertIn(r'\checkmark',tex);self.assertIn(r'\ding{55}',tex)
        self.assertIn(r'\midrule',tex)
        self.assertEqual(table_tex(html.replace('<table>','<table><tr></tr>')),tex)
        self.assertEqual(table_tex(html.replace('<tr>','<tr class="header">',1)),tex)
        for value in ['red',r'#FFFFFF}\input{x}', '#abcd', '']:
            self.assertIsNone(table_tex(html.replace('#C7C8CA',value)))

    def index(self):
        html='<table><tr><th>模型</th><th>性质</th></tr><tr bgcolor="#C7C8CA"><td>Alpha</td><td>✓</td></tr><tr><td>Beta</td><td>✗</td></tr></table>'
        atoms=[]
        for ident,content,kind,role,box in [
            ('table',html,'table','table_body',[.16,.18,.84,.36]),
            ('caption','图1 两个模型的性质。','text','image_caption',[.2,.38,.8,.43]),
            ('body','表后的完整段落。','text','text',[.16,.48,.84,.55])]:
            atoms.append(dict(id=ident,group=ident,content=content,length=len(content),kind=kind,
                              role=role,block_type=role,page=0,bbox=box,extraction_method='native'))
        return SourceIndex(dict(atoms=atoms,source_page_count=1))

    def test_caption_ownership_requires_adjacent_disjoint_same_page_native_groups(self):
        for defect in ['none','page','overlap','far','ocr','edit','semantic','exclude','long']:
            with self.subTest(defect=defect):
                idx=self.index();registry=[];excluded=[];changed=[]
                if defect=='page':idx.atoms[1]['page']=1
                if defect=='overlap':idx.atoms[1]['bbox'][1]=.3
                if defect=='far':idx.atoms[1]['bbox']=[.2,.55,.8,.6]
                if defect=='ocr':idx.atoms[1]['extraction_method']='ocr'
                if defect=='edit':changed=['table']
                if defect=='semantic':registry=[dict(lo=0,hi=idx.prefix[-1])]
                if defect=='exclude':excluded=[dict(lo=0,hi=idx.prefix[1])]
                if defect=='long':
                    content='<table>'+''.join('<tr><td>row</td></tr>' for _ in range(14))+'</table>'
                    atoms=deepcopy(idx.atoms);atoms[0].update(content=content,length=len(content));idx=SourceIndex(dict(atoms=atoms))
                before=deepcopy(idx.source)
                rows=native_table_captions(idx,registry,excluded,changed)
                self.assertEqual(len(rows),int(defect=='none'))
                self.assertEqual(idx.source,before)

    def test_compiled_table_caption_marks_shading_and_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);idx=self.index()
            audit=write_project(idx,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='Table',author=''),load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names()
                self.assertEqual(names['source-table']['page'],names['source-caption']['page'])
                page=pdf[names['source-table']['page']]
                self.assertLess(page.search_for('Alpha')[0].y0,page.search_for('Beta')[0].y0)
                self.assertEqual(page.get_text().count('两个模型的性质'),1)
                self.assertTrue(any(d.get('fill') and all(abs(c-.78)<.03 for c in d['fill']) for d in page.get_drawings()))
                self.assertEqual({f'source-{a["id"]}' for a in idx.atoms}&names.keys(),
                                 {f'source-{a["id"]}' for a in idx.atoms})


if __name__=='__main__':unittest.main()
