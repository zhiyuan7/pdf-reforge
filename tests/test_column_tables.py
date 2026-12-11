from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import executable,load_config
from book_pipeline.ingestion.column_tables import recover_native_column_lists
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import table_tex,write_project
from book_pipeline.publishing.native_tables import native_table_captions


class ColumnTableTests(unittest.TestCase):
    def source(self, defect='none'):
        doc=pymupdf.open();page=doc.new_page(width=500,height=700)
        for y in ([120,150] if defect=='rules' else [120,150,240]):page.draw_line((80,y),(420,y),width=.5)
        for x,text in [(90,'Collect'),(250,'Prepare')]:page.insert_text((x,140),text,fontsize=8)
        for x,y,text,white in [(90,170,'Find lack of',False),(90,186,'data and collect',True),
                                (250,170,'Change labels',False),(250,186,'Change input/',False),
                                (250,202,'output pairs',True)]:
            page.insert_text((x,y),'·',fontsize=8,color=(1,1,1) if white and defect!='visible' else (0,0,0))
            page.insert_text((x+7,y),text,fontsize=8)
        if defect=='hidden_prose':page.insert_text((90,218),'Hidden words',color=(1,1,1),fontsize=8)
        html=('<table><tr><td>Collect</td><td>Prepare</td></tr>'
              '<tr><td>· Find lack of</td><td>· Change labels</td></tr>'
              '<tr><td>· data and collect</td><td>· Change input/</td></tr>'
              '<tr><td></td><td>· output pairs</td></tr></table>')
        if defect=='words':html=html.replace('data and collect','invented text')
        if defect=='header':html=html.replace('Collect','Other')
        box=[.16,120/700,.84,240/700]
        block=dict(type='table',bbox=box,content=[dict(type='table_body',bbox=box,content=html)])
        return doc,page,block

    def test_only_white_bullets_are_continuations_and_words_must_agree(self):
        for defect in ['none','visible','rules','words','header','hidden_prose']:
            with self.subTest(defect=defect):
                doc,page,block=self.source(defect);before=deepcopy(block)
                row=recover_native_column_lists(block,page)
                self.assertEqual(row is not None,defect=='none')
                if row:
                    self.assertEqual(row['items'],[['Find lack of data and collect'],['Change labels','Change input/ output pairs']])
                    self.assertEqual(row['invisible_alignment_bullets'],2)
                    self.assertEqual(row['html'].count('<br>'),1)
                self.assertEqual(block,before);doc.close()

    def index(self):
        html=('<table><tr><th>采集</th><th>预处理</th></tr><tr><td>• 识别缺乏的样本或变量并收集</td>'
              '<td>• 修改标签<br>• 修改输入数据<br>• 修改输入输出对</td></tr></table>')
        atoms=[]
        for ident,content,kind,role,box in [('table',html,'table','table_body',[.16,.17,.84,.35]),
                ('caption','图2 完整的列内项目。','text','table_caption',[.2,.37,.8,.42]),
                ('body','表后的正文。','text','text',[.16,.46,.84,.52])]:
            atoms.append(dict(id=ident,group='figure' if ident!='body' else 'body',content=content,
                length=len(content),kind=kind,role=role,block_type='table' if ident!='body' else 'text',
                page=0,bbox=box,extraction_method='ocr',ocr_table_recovery='native_visible_column_lists_v1'))
        return SourceIndex(dict(atoms=atoms,source_page_count=1))

    def test_only_grounded_ocr_recovery_keeps_its_original_caption_below(self):
        index=self.index();rows=native_table_captions(index)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['caption_range'],index.prefix[1:3])
        index.atoms[0].pop('ocr_table_recovery')
        self.assertEqual(native_table_captions(index),[])

    def test_compiled_column_lists_preserve_true_items_and_following_caption(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);index=self.index()
            tex=table_tex(index.atoms[0]['content'])
            self.assertIn(r'\newline',tex);self.assertIn(r'\raggedright',tex)
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),[],[],
                dict(title='Columns',author=''),load_config(),root/'latex',sample_mode=True)
            result=compile_project(root/'latex',{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            with pymupdf.open(root/'latex/main.pdf') as pdf:
                names=pdf.resolve_names();self.assertEqual(names['source-table']['page'],names['source-caption']['page'])
                page=pdf[names['source-table']['page']]
                self.assertEqual(page.get_text().count('完整的列内项目'),1)
                labels=[page.search_for(s)[0] for s in ['修改标签','修改输入数据','修改输入输出对']]
                self.assertTrue(all(a.y0<b.y0 for a,b in zip(labels,labels[1:])))
                self.assertLess(labels[-1].y1,page.search_for('完整的列内项目')[0].y0)
                self.assertEqual(set(names)&{f'source-{a["id"]}' for a in index.atoms},{f'source-{a["id"]}' for a in index.atoms})


if __name__=='__main__':unittest.main()
