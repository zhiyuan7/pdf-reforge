from copy import deepcopy
import unittest

from book_pipeline.ingestion.native_headings import restore_fragmented_title_roles


class NativeTitleRoleTests(unittest.TestCase):
    def test_numbered_first_line_and_short_terminal_line_are_one_translation_unit(self):
        for defect in ('none','bold_tail','indent','wide','gap','uppercase','complete',
                       'section','caption','paragraph','color','size','math','missing_origin'):
            with self.subTest(defect=defect):
                lookup=dict(label=dict(text='Problem 4.12 ',font='Sans-Bold',size=9,line=1,
                                      bbox=[.2,.2,.31,.212],origin=[.2,.21],color=0),
                            body=dict(text='Describe the adjacency matrix of the node',font='Roman',
                                      size=9,line=1,bbox=[.31,.2,.84,.212],origin=[.31,.21],color=0),
                            tail=dict(text='graph and its corresponding edge graph.',font='Roman',
                                      size=9,line=2,bbox=[.2,.214,.69,.226],origin=[.2,.224],color=0))
                rows=[dict(type='paragraph_title',bbox=[.2,.2,.84,.212],parts=[dict(kind='text',spans=['label','body'])]),
                      dict(type='text',bbox=[.2,.214,.69,.226],parts=[dict(kind='text',spans=['tail'])])]
                if defect=='bold_tail':lookup['tail']['font']='Sans-Bold'
                if defect=='indent':lookup['tail']['bbox'][0]=rows[1]['bbox'][0]=.23
                if defect=='wide':lookup['tail']['bbox'][2]=rows[1]['bbox'][2]=.95
                if defect=='gap':lookup['tail']['origin'][1]=.25
                if defect=='uppercase':lookup['tail']['text']='An independent paragraph.'
                if defect=='complete':lookup['body']['text']+='.'
                if defect=='section':lookup['label']['text']='Section 4.12 '
                if defect=='caption':lookup['label']['text']='Figure 4.12 '
                if defect=='paragraph':rows[1]['native_paragraph_start']={'method':'reviewed'}
                if defect=='color':lookup['tail']['color']=123
                if defect=='size':lookup['tail']['size']=7
                if defect=='math':rows[1]['parts'][0]['kind']='math'
                if defect=='missing_origin':lookup['tail'].pop('origin')
                before=deepcopy((rows,lookup));result=restore_fragmented_title_roles(rows,lookup)
                self.assertEqual((rows,lookup),before)
                if defect=='none':
                    self.assertEqual(len(result),1)
                    self.assertEqual(result[0]['parts'],rows[0]['parts']+rows[1]['parts'])
                    self.assertEqual(result[0]['bbox'],[.2,.2,.84,.226])
                else:self.assertEqual(result,rows)

    def prose(self):
        lookup = dict(prefix=dict(text='The representation in the encoder is con-', font='Roman',
                                  size=10, line=0, bbox=[.12, .3, .8, .32]),
                      body=dict(text='catenated to the matching decoder representation.', font='Roman',
                                size=10, line=1, bbox=[.1, .325, .8, .345]))
        rows = [dict(type='paragraph_title', bbox=lookup['prefix']['bbox'],
                     parts=[dict(kind='text', spans=['prefix'])]),
                dict(type='text', bbox=lookup['body']['bbox'],
                     parts=[dict(kind='text', spans=['body'])])]
        return rows, lookup

    def test_plain_wrapped_word_is_prose_without_changing_source_spans(self):
        rows, lookup = self.prose()
        before = deepcopy((rows, lookup))
        result = restore_fragmented_title_roles(rows, lookup)
        self.assertEqual((rows, lookup), before)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['type'], 'text')
        self.assertEqual(result[0]['parts'], rows[0]['parts']+rows[1]['parts'])
        self.assertEqual(result[0]['bbox'], [.1, .3, .8, .345])

    def test_prose_recovery_requires_native_continuation_and_style(self):
        for defect in ['bold', 'complete', 'uppercase', 'column', 'gap', 'size', 'number', 'same_line', 'missing_size']:
            with self.subTest(defect=defect):
                rows, lookup = self.prose()
                if defect == 'bold':
                    lookup['prefix']['font'] = 'Roman-Bold'
                if defect == 'complete':
                    lookup['prefix']['text'] = 'An independent title'
                if defect == 'uppercase':
                    lookup['body']['text'] = 'Another independent paragraph.'
                if defect == 'column':
                    rows[1]['bbox'] = [.4, .325, .95, .345]
                if defect == 'gap':
                    lookup['body']['bbox'] = [.1, .5, .8, .52]
                if defect == 'size':
                    lookup['body']['size'] = 8
                if defect == 'number':
                    lookup['prefix']['text'] = '2.3 An independent con-'
                if defect == 'same_line':
                    lookup['body']['line'] = 0
                if defect == 'missing_size':
                    lookup['prefix'].pop('size')
                self.assertEqual(restore_fragmented_title_roles(rows, lookup), rows)

    def caption(self):
        lookup = dict(label=dict(text='Figure 2.3 ', font='Sans-Bold', size=9, line=0,
                                 bbox=[.1, .2, .22, .22]),
                      prefix=dict(text='A complete illustration caption', font='Roman', size=9, line=0,
                                  bbox=[.22, .2, .45, .22]),
                      body=dict(text='continues beside its own illustration.', font='Roman', size=9,
                                line=1, bbox=[.1, .225, .45, .38]))
        rows = [dict(type='paragraph_title', bbox=[.1, .2, .45, .22],
                     parts=[dict(kind='text', spans=['label', 'prefix'])]),
                dict(type='text', bbox=lookup['body']['bbox'],
                     parts=[dict(kind='text', spans=['body'])]),
                dict(type='image', bbox=[.51, .19, .8, .39], parts=[])]
        return rows, lookup

    def test_lateral_caption_retains_all_owned_parts_and_image(self):
        rows, lookup = self.caption()
        before = deepcopy((rows, lookup))
        result = restore_fragmented_title_roles(rows, lookup)
        self.assertEqual((rows, lookup), before)
        self.assertEqual([row['type'] for row in result], ['image_caption', 'image'])
        self.assertEqual(result[0]['parts'], rows[0]['parts']+rows[1]['parts'])
        self.assertEqual(result[0]['bbox'], [.1, .2, .45, .38])
        self.assertEqual(result[1], rows[2])

    def test_lateral_caption_rejects_ambiguous_native_or_illustration_evidence(self):
        for defect in ['no_image', 'below', 'far', 'bold_body', 'no_label', 'gap', 'size', 'short']:
            with self.subTest(defect=defect):
                rows, lookup = self.caption()
                if defect == 'no_image':
                    rows[2]['type'] = 'text'
                if defect == 'below':
                    rows[2]['bbox'] = [.1, .4, .8, .6]
                if defect == 'far':
                    rows[2]['bbox'] = [.7, .19, .95, .39]
                if defect == 'bold_body':
                    lookup['prefix']['font'] = 'Sans-Bold'
                if defect == 'no_label':
                    lookup['label']['text'] = 'A heading '
                if defect == 'gap':
                    rows[1]['bbox'] = [.1, .3, .45, .38]
                if defect == 'size':
                    lookup['body']['size'] = 12
                if defect == 'short':
                    rows[1]['bbox'] = [.1, .225, .45, .24]
                self.assertEqual(restore_fragmented_title_roles(rows, lookup), rows)

    def test_below_image_caption_joins_same_baseline_label_and_body_only(self):
        for defect in ['none', 'no_image', 'far', 'below', 'bold', 'different_number', 'size', 'separate_column']:
            with self.subTest(defect=defect):
                rows, lookup = self.caption()
                rows = [dict(type='image', bbox=[.08, .08, .8, .18], parts=[]),
                        dict(type='paragraph_title', bbox=lookup['label']['bbox'],
                             parts=[dict(kind='text', spans=['label'])]),
                        dict(type='text', bbox=[.22, .2, .75, .26],
                             parts=[dict(kind='text', spans=['prefix', 'body'])])]
                if defect == 'no_image':
                    rows[0]['type'] = 'text'
                if defect == 'far':
                    rows[0]['bbox'][3] = .1
                if defect == 'below':
                    lookup['prefix']['line'] = 1
                if defect == 'bold':
                    lookup['prefix']['font'] = 'Sans-Bold'
                if defect == 'different_number':
                    lookup['label']['text'] = 'Section 2.3 '
                if defect == 'size':
                    lookup['prefix']['size'] = 12
                if defect == 'separate_column':
                    rows[2]['bbox'][0] = .4
                before = deepcopy(rows)
                result = restore_fragmented_title_roles(rows, lookup)
                self.assertEqual(rows, before)
                if defect == 'none':
                    self.assertEqual([row['type'] for row in result], ['image', 'image_caption'])
                    self.assertEqual(result[1]['parts'], rows[1]['parts']+rows[2]['parts'])
                else:
                    self.assertEqual(result, rows)

    def test_lateral_caption_accepts_split_native_baseline_not_overlapping_ink(self):
        for overlapping in [False, True]:
            with self.subTest(overlapping=overlapping):
                rows, lookup = self.caption()
                lookup['body']['bbox'] = [.1, .225, .25, .245]
                rows[1]['bbox'] = [.1, .225, .45, .245]
                lookup['tail'] = dict(text='The same line continues.', font='Roman', size=9,
                                      line=2, bbox=[.2 if overlapping else .27, .225, .45, .245])
                lookup['last'] = dict(text='The final caption lines.', font='Roman', size=9,
                                      line=3, bbox=[.1, .25, .45, .38])
                rows[2:2] = [dict(type='text', bbox=lookup['tail']['bbox'],
                                 parts=[dict(kind='text', spans=['tail'])]),
                             dict(type='text', bbox=lookup['last']['bbox'],
                                  parts=[dict(kind='text', spans=['last'])])]
                result = restore_fragmented_title_roles(rows, lookup)
                if overlapping:
                    self.assertEqual(result, rows)
                else:
                    self.assertEqual([row['type'] for row in result], ['image_caption', 'image'])
                    self.assertEqual(result[0]['parts'], [part for row in rows[:-1] for part in row['parts']])


if __name__ == '__main__':
    unittest.main()
