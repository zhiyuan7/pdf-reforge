"""Recover reviewed column lists when white alignment bullets pollute OCR.

Only live three-rule tables with exact native/header/OCR word agreement are
eligible. Visible bullets start items; white bullets supply no reading order.
The caller saves a new English source and translates complete cells afterwards.
"""
from html import escape
from html.parser import HTMLParser
import re
from unicodedata import normalize


class LiteralGrid(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.rows=[];self.row=None;self.cell=None;self.valid=True
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag not in {'table','tbody','thead','tr','td','th','br'} or attrs:
            self.valid=False
        if tag=='tr':self.row=[]
        if tag in {'td','th'}:self.cell=''
        if tag=='br' and self.cell is not None:self.cell+=' '

    def handle_data(self, text):
        if self.cell is not None:self.cell+=text

    def handle_endtag(self, tag):
        if tag in {'td','th'}:
            if self.row is None or self.cell is None:self.valid=False
            else:self.row.append(self.cell)
            self.cell=None
        if tag=='tr':
            if self.row:self.rows.append(self.row)
            self.row=None


def recover_native_column_lists(block, page):
    import pymupdf
    if block.get('type')!='table' or not isinstance(block.get('content'),list):return None
    bodies=[n for n in block['content'] if n.get('type')=='table_body']
    if len(bodies)!=1:return None
    grid=LiteralGrid(bodies[0]['content'])
    if (not grid.valid or len(grid.rows)<3 or not 2<=len(grid.rows[0])<=6
            or any(len(row)!=len(grid.rows[0]) for row in grid.rows)):
        return None
    plain=lambda s:re.sub(r'[\s•·]','',normalize('NFKC',s))
    rules=sorted((d['rect'] for d in page.get_drawings()
        if len(d['items'])==1 and d['items'][0][0]=='l' and d.get('fill') is None
        and d.get('color') and max(d['color'])<.65 and .2<=d['width']<=2
        and d['rect'].height<.1 and d['rect'].width>.3*page.rect.width),key=lambda r:r.y0)
    candidates=[]
    for top,middle,bottom in zip(rules,rules[1:],rules[2:]):
        if (any(abs(r.x0-top.x0)>.5 or abs(r.x1-top.x1)>.5 for r in [middle,bottom])
                or not .03<(bottom.y0-top.y0)/page.rect.height<.4):continue
        region=pymupdf.Rect(top.x0,top.y0,top.x1,bottom.y0)
        original=pymupdf.Rect(*(v*(page.rect.width if k%2==0 else page.rect.height)
                                  for k,v in enumerate(bodies[0]['bbox'])))
        if not (region+(-4,-4,4,4)).contains(original) or abs(original.width-region.width)>8:continue
        lines=[];white=0;bad=False
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines',[]):
                rect=pymupdf.Rect(line['bbox'])
                if not region.intersects(rect):continue
                if line.get('dir')!=(1.,0.) or not region.contains(rect):bad=True;break
                # White marks in the source PDF are alignment placeholders.
                # Reject other invisible prose instead of silently dropping it.
                visible=[]
                for span in line['spans']:
                    if span.get('color')==0xFFFFFF:
                        if span['text'].strip() not in {'•','·'}:bad=True
                        white+=span['text'].count('•')+span['text'].count('·')
                    else:visible.append(span)
                if not visible:bad=True;break
                text=''.join(s['text'] for s in visible).strip()
                box=pymupdf.Rect(visible[0]['bbox'])
                for s in visible[1:]:box.include_rect(s['bbox'])
                lines.append(dict(text=text,box=box))
            if bad:break
        if bad or not white:continue
        headers=sorted([l for l in lines if l['box'].y1<middle.y0],key=lambda l:l['box'].x0)
        if len(headers)!=len(grid.rows[0]) or [plain(l['text']) for l in headers]!=[plain(s) for s in grid.rows[0]]:continue
        bounds=[top.x0,*[l['box'].x0-1 for l in headers[1:]],top.x1]
        body=[l for l in lines if l['box'].y0>middle.y0]
        columns=[[l for l in body if a<=l['box'].x0<l['box'].x1<=z] for a,z in zip(bounds,bounds[1:])]
        if sum(map(len,columns))!=len(body) or len(body)+len(headers)!=len(lines):continue
        items=[]
        for col,observed in enumerate(columns):
            observed.sort(key=lambda l:l['box'].y0)
            if plain(''.join(l['text'] for l in observed))!=plain(''.join(r[col] for r in grid.rows[1:])):break
            parts=[];previous=None
            for line in observed:
                text=line['text'];box=line['box']
                if previous and not 0<=box.y0-previous.y1<=2*box.height:break
                if text.startswith(('•','·')):parts.append(text[1:].strip())
                elif parts:parts[-1]+=' '+text
                else:break
                previous=box
            else:
                if parts and all(parts):items.append(parts);continue
            break
        if len(items)!=len(headers):continue
        html=('<table><tr>'+''.join('<th>'+escape(l['text'])+'</th>' for l in headers)+'</tr><tr>'+
              ''.join('<td>'+'<br>'.join('• '+escape(s) for s in col)+'</td>' for col in items)+'</tr></table>')
        candidates.append(dict(html=html,headers=[l['text'] for l in headers],items=items,
            invisible_alignment_bullets=white,method='native_visible_column_lists_v1',
            bbox=[region.x0/page.rect.width,region.y0/page.rect.height,region.x1/page.rect.width,region.y1/page.rect.height]))
    return candidates[0] if len(candidates)==1 else None
