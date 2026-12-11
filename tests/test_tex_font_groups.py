from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from book_pipeline.publishing.compiler import compile_project
from book_pipeline.publishing.latex import font_group


class TexFontGroupsTests(unittest.TestCase):
    def test_comments_end_before_style_braces_without_new_paragraphs(self):
        value='% source-atom: math\n$x$%\n% end-source-atom: math'
        for font in (r'\bfseries',r'\BookCaptionFont',r'\BookExampleAnswerFont'):
            grouped=font_group(font,value)
            self.assertTrue(grouped.endswith('\n}'))
            self.assertNotIn('\n\n',grouped)
        self.assertEqual(font_group(r'\bfseries',r'plain 10\%'),r'{\bfseries plain 10\%}')

    def test_zero_tex_exit_with_an_unclosed_group_is_a_failed_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'main.pdf').write_bytes(b'fixture PDF exists')
            (root/'main.log').write_text('(\\end occurred inside a group at level 1)\n')
            with patch('book_pipeline.publishing.compiler.subprocess.Popen') as start:
                start.return_value.communicate.return_value=('finished',None)
                start.return_value.returncode=0
                result=compile_project(root,dict(xelatex='/fake/xelatex',latexmk='/fake/latexmk'))
            self.assertFalse(result['success'])
            self.assertEqual(result['exit_code'],0)
            self.assertEqual(len(result['warnings']),1)


if __name__=='__main__':unittest.main()
