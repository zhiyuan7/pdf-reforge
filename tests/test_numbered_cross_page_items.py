"""Numbered hanging items require live geometry and a consecutive native peer."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pymupdf
from book_pipeline.config import executable, load_config
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.cross_figure_prose import cross_figure_prose
from book_pipeline.publishing.list_layout import list_paragraphs
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project
from tests import test_hanging_bullet_cross_page as fixtures


class NumberedCrossPageTests(unittest.TestCase):
    def source(self, root, defect='none'):
        fixture = 'misaligned_tail' if defect == 'misaligned_tail' else 'translated_marker_only'
        index = fixtures.HangingBulletCrossPageTests().source(root, fixture)
        path = root/'numbered.pdf'
        with pymupdf.open(index.source['source_pdf']) as pdf:
            # The misalignment fixture has a bullet, so redact it first.
            if defect == 'misaligned_tail':
                pdf[0].add_redact_annot(pymupdf.Rect(39,539,46,553));pdf[0].apply_redactions()
            if defect != 'translated_only':pdf[0].insert_text((40,550),'1.',fontsize=10)
            if defect != 'no_peer':
                marker = '3.' if defect == 'nonconsecutive' else '2.'
                pdf[1].insert_text((77,310),marker,fontsize=10)
                pdf[1].insert_text((90,310),'Another item has its own paragraph.',fontsize=10)
                pdf[1].insert_text((90+(8 if defect == 'peer_indent' else 0),324),
                                   'This is its continuation.',fontsize=10)
            pdf.save(path)
        atoms=deepcopy(index.atoms)
        atoms[0]['content']='1. '+atoms[0]['content'].removeprefix('• ')
        if defect == 'native_only':atoms[0]['content']=atoms[0]['content'].removeprefix('1. ')
        if defect == 'wrong_translation_label':atoms[0]['content']=atoms[0]['content'].replace('1. ','5. ',1)
        atoms[0]['length']=len(atoms[0]['content'])
        if defect != 'no_peer':
            if defect == 'heading_barrier':
                atoms.append(dict(id='heading',group='heading',page=1,kind='text',
                    role='paragraph_title',block_type='paragraph_title',content='新节',length=2,
                    bbox=[.18,.41,.74,.42],extraction_method='native'))
            text=('3.' if defect=='nonconsecutive' else '2.')+' 第二项保持独立段落。'
            atoms.append(dict(id='peer',group='peer',page=1,kind='text',role='text',block_type='text',
                content=text,length=len(text),bbox=[77/500,299.25/700,370/500,327/700],extraction_method='native'))
        return SourceIndex(dict(index.source,source_pdf=str(path),atoms=atoms))

    def test_only_complete_live_number_and_next_peer_prove_cross_page_item(self):
        for defect in ['none','unreviewed','translated_only','native_only','wrong_translation_label',
                       'no_peer','nonconsecutive','peer_indent','misaligned_tail','heading_barrier']:
            with self.subTest(defect=defect),TemporaryDirectory() as name:
                index=self.source(Path(name),defect);before=deepcopy(index.source)
                rows=cross_figure_prose(index,pages=None if defect=='unreviewed' else [1,2])
                self.assertEqual(len(rows),int(defect=='none'))
                if rows:
                    self.assertEqual(rows[0]['source_hanging_number']['label'],'1.')
                    styles=list_paragraphs(index,rows)
                    self.assertEqual({k:v['label'] for k,v in styles.items()},{'left':'1.','peer':'2.'})
                    for atom in ['left','right','peer']:
                        self.assertEqual(cross_figure_prose(index,pages=[1,2],changed=[atom]),[])
                self.assertEqual(index.source,before)

    def test_pdf_keeps_complete_first_item_and_separate_next_item(self):
        with TemporaryDirectory() as name:
            root=Path(name);index=self.source(root);project=root/'latex'
            audit=write_project(index,dict(corrections=[],joins=[],exclusions=[],bold_spans=[],
                reviewed_cross_figure_pages=[1,2]),[],[],dict(title='编号列表',author=''),
                {**load_config(),'float_assets':True},project,sample_mode=True)
            self.assertTrue(audit['coverage_complete'])
            chapters=''.join(p.read_text() for p in (project/'chapters').glob('*.tex'))
            tail=chapters.index('source-right')
            self.assertLess(chapters.rfind('BookListBegin',0,tail),tail)
            self.assertNotIn('BookListEnd',chapters[chapters.rfind('BookListBegin',0,tail):tail])
            styles=[r for r in audit['source_order_layout'] if r['method']=='source_list_hanging_indent']
            self.assertEqual({r['label'] for r in styles},{'1.','2.'})
            result=compile_project(project,{t:executable(t) for t in ['xelatex','latexmk']})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            with pymupdf.open(project/'main.pdf') as pdf:
                text=''.join(''.join(p.get_text().split()) for p in pdf)
                self.assertEqual(text.count('部署：模型使用网络数据训练，然而当生成的模型输出被发布到网上时，未来训练数据的质量会下降。'),1)
                self.assertEqual(text.count('第二项保持独立段落。'),1)
                names=pdf.resolve_names()
                first,tail,peer=[names['source-'+a] for a in ['left','right','peer']]
                self.assertEqual(first['page'],tail['page'])
                self.assertLess((tail['page'],-tail['to'][1]),(peer['page'],-peer['to'][1]))
