from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pymupdf

from book_pipeline.config import digest, fingerprint, load_config, save, executable
from book_pipeline.ingestion.source import SourceIndex
from book_pipeline.publishing.image_labels import reviewed_image_label_assets, balanced_label
from book_pipeline.publishing.latex import write_project
from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.project_assets import verify_asset_manifest


class TranslatedImageLabelTests(unittest.TestCase):
    def test_two_line_labels_avoid_short_tails_and_split_no_latin_word(self):
        font=pymupdf.Font('china-s')
        value=balanced_label('一个大脑乘坐火箭飞向月球',font,10,75)
        self.assertEqual(value.replace('\n',''),'一个大脑乘坐火箭飞向月球')
        self.assertGreater(min(map(len,value.splitlines())),3)
        value=balanced_label('纽约天际线，烟花写出Hello World',font,10,110)
        self.assertNotIn('Hel\n',value)
        self.assertIn('Hello',value)

    def fixture(self, root):
        asset = root/'image.png'
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=180)
            page.draw_rect((0, 0, 195, 115), fill=(.7, .3, .2))
            page.draw_rect((205, 0, 400, 115), fill=(.2, .5, .7))
            page.insert_text((20, 140), 'A transparent duck')
            page.insert_text((225, 140), 'A rocket to the moon')
            page.get_pixmap().save(asset)
        image = dict(id='image', group='figure', page=0, kind='image', role='image_body',
            block_type='image', content='', length=1, bbox=[.1,.2,.9,.56],
            extraction_method='native', asset=str(asset))
        labels = [dict(id=identifier, group='figure', page=0, kind='text',
            role='image_footnote', block_type='image', content=text, length=len(text),
            bbox=box, extraction_method='native') for identifier, text, box in
            [('left','一尊透明玻璃鸭雕塑',[.14,.44,.44,.50]),
             ('right','大脑乘火箭飞向月球',[.54,.44,.86,.50])]]
        idx = SourceIndex(dict(atoms=[image,*labels], source_page_count=1, mineru_dir=str(root)))
        review = dict(source_sha256=fingerprint(idx.source), evidence='Compared complete two-panel source.',
            images=[dict(image='image', image_sha256=digest(asset), image_bbox=image['bbox'],
                labels=[dict(atom=a['id'], quote=a['content'], mask_bbox=box) for a,box in zip(labels,
                    [[.1,.432,.49,.56],[.51,.432,.9,.56]])])])
        save(root/'image_label_layout.json',review)
        return idx,review

    def test_complete_label_text_remains_at_its_panel_with_unchanged_photographs(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);idx,_=self.fixture(root);before=deepcopy(idx.source)
            rows=reviewed_image_label_assets(idx,root/'out',load_config())
            row=rows['image'];self.assertEqual(row['labels'],['left','right'])
            with pymupdf.open(row['asset']) as pdf:
                page=pdf[0]
                # Balanced wrapping may split a longer phrase at a CJK
                # boundary; position checks use the beginning of each label.
                left=page.search_for('一尊')[0];right=page.search_for('大脑')[0]
                text=''.join(page.get_text().split())
                self.assertIn('一尊透明玻璃鸭雕塑',text)
                self.assertIn('大脑乘火箭飞向月球',text)
                self.assertLess(left.x1,right.x0)
                self.assertNotIn('transparent',page.get_text())
                rendered=page.get_pixmap();original=pymupdf.Pixmap(idx.atoms[0]['asset'])
                for x,y in [(40,40),(300,70)]:self.assertEqual(rendered.pixel(x,y),original.pixel(x,y))
            self.assertEqual(idx.source,before)

    def test_stale_ambiguous_or_incomplete_ownership_is_rejected(self):
        for defect in ('source','digest','quote','duplicate','missing','outside','overlap','foreign',
                       'edit','semantic','too_long','unknown'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as name:
                root=Path(name);idx,review=self.fixture(root);row=review['images'][0]
                if defect=='source':review['source_sha256']='bad'
                if defect=='digest':row['image_sha256']='bad'
                if defect=='quote':row['labels'][0]['quote']='different'
                if defect=='duplicate':row['labels'].append(row['labels'][0])
                if defect=='missing':row['labels'].pop()
                if defect=='outside':row['labels'][0]['mask_bbox']=[.01,.432,.49,.56]
                if defect=='overlap':row['labels'][0]['mask_bbox']=[.1,.432,.6,.56]
                if defect in ('foreign','too_long','unknown'):
                    source=deepcopy(idx.source)
                    if defect=='foreign':source['atoms'].append(dict(source['atoms'][1],id='foreign',group='prose'))
                    if defect=='unknown':source['atoms'][1]['recovery_issue']='unknown'
                    if defect=='too_long':
                        source['atoms'][1].update(content='不可截短的完整译文'*300,length=2700)
                        row['labels'][0]['quote']=source['atoms'][1]['content']
                    idx=SourceIndex(source);review['source_sha256']=fingerprint(idx.source)
                save(root/'image_label_layout.json',review)
                with self.assertRaises(ValueError):
                    reviewed_image_label_assets(idx,root/'out',load_config(),
                        registry=[dict(lo=0,hi=1)] if defect=='semantic' else [],
                        changed=['left'] if defect=='edit' else [])

    def test_exported_latex_embeds_searchable_labels_once_and_preserves_every_anchor(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);idx,_=self.fixture(root);project=root/'latex'
            audit=write_project(idx,dict(corrections=[],joins=[],exclusions=[],bold_spans=[]),
                [],[],dict(title='图内译文',author=''),{**load_config(),'float_assets':True},
                project,sample_mode=True)
            result=compile_project(project,{t:executable(t) for t in ('xelatex','latexmk')})
            self.assertTrue(result['success'],result['log_tail']);self.assertEqual(result['warnings'],[])
            self.assertTrue(audit['coverage_complete'])
            self.assertEqual(verify_asset_manifest(project,audit['asset_files']),[])
            with pymupdf.open(project/'main.pdf') as pdf:
                text=''.join(''.join(p.get_text().split()) for p in pdf)
                self.assertEqual(text.count('一尊透明玻璃鸭雕塑'),1)
                self.assertEqual(text.count('大脑乘火箭飞向月球'),1)
                names=pdf.resolve_names()
                self.assertEqual(len({names['source-'+a['id']]['page'] for a in idx.atoms}),1)


if __name__=='__main__':unittest.main()
