"""Recover a reviewed collapsed table from live rules and shaded cell boxes.

This is an explicit source-revision operation. The retained English text must
match every native line in cell order, and translation must preserve those
line boundaries. Ambiguous geometry or changed symbolic cells is rejected.
"""
from html import escape
from unicodedata import normalize

from .source import flatten


def recover_collapsed_table(block, original, page, glyph_replacements=None):
    import pymupdf
    if any(len(k)!=1 or ord(k)>=32 or len(v)!=1 or ord(v)<32
           for k,v in (glyph_replacements or {}).items()):
        raise ValueError('Only individually reviewed control glyphs may be replaced')
    if block.get('type') != 'table_caption' or original.get('type') != 'table_caption':
        return None
    translated = flatten(block).split('\n')
    source = flatten(original).split('\n')
    if len(source) != len(translated) or any(not s.strip() for s in source+translated):
        return None
    drawings = page.get_drawings()
    rules = sorted((d['rect'] for d in drawings
        if len(d['items']) == 1 and d['items'][0][0] == 'l'
        and d.get('fill') is None and d.get('color')
        and max(d['color']) < .65 and .2 <= d['width'] <= 2
        and d['rect'].height < .1 and d['rect'].width > page.rect.width*.3),
        key=lambda r:r.y0)
    candidates = []
    for top, middle, bottom in zip(rules, rules[1:], rules[2:]):
        if (any(abs(r.x0-top.x0) > .5 or abs(r.x1-top.x1) > .5 for r in (middle,bottom))
                or not .05 < (bottom.y0-top.y0)/page.rect.height < .6):
            continue
        region = pymupdf.Rect(top.x0, top.y0, top.x1, bottom.y0)
        box = pymupdf.Rect(*(v*(page.rect.width if k%2 == 0 else page.rect.height)
                              for k,v in enumerate(original['bbox'])))
        if not region.contains(box):
            continue
        fills = [d for d in drawings if len(d['items']) == 1
                 and d['items'][0][0] == 're' and d.get('fill') is not None
                 and region.contains(d['rect']) and d['rect'].y0 > middle.y0]
        if not fills:
            continue
        first_y = min(d['rect'].y0 for d in fills)
        stripe = sorted((d for d in fills if abs(d['rect'].y0-first_y)<.1),key=lambda d:d['rect'].x0)
        if (not 2 <= len(stripe) <= 10
                or abs(stripe[0]['rect'].x0-top.x0)>.1 or abs(stripe[-1]['rect'].x1-top.x1)>.1
                or any(abs(a['rect'].x1-b['rect'].x0)>.1 for a,b in zip(stripe,stripe[1:]))):
            continue
        boundaries = [d['rect'].x0 for d in stripe]+[stripe[-1]['rect'].x1]
        lines = []
        for native in page.get_text('dict')['blocks']:
            for line in native.get('lines',[]):
                rect = pymupdf.Rect(line['bbox'])
                if not region.intersects(rect):
                    continue
                if line.get('dir') != (1.,0.) or not region.contains(rect):
                    break
                text = ''.join(s['text'] for s in line['spans'])
                if text.strip():
                    lines.append(dict(text=text,box=rect))
            else:
                continue
            lines = []
            break
        if len(lines) != len(source):
            continue
        header = [l for l in lines if l['box'].y1 < middle.y0]
        body = sorted((l for l in lines if l['box'].y0 > middle.y0),key=lambda l:l['box'].y0)
        rows = []
        for line in body:
            if not rows or abs(line['box'].y0-rows[-1][0]['box'].y0) > .4*line['box'].height:
                rows.append([])
            rows[-1].append(line)
        if len(rows)<2 or not header or len(header)+len(body) != len(lines):
            continue
        grid = []
        for row in [header,*rows]:
            cells = [[l for l in row if left <= l['box'].x0 < l['box'].x1 <= right]
                     for left,right in zip(boundaries,boundaries[1:])]
            if (any(not c for c in cells) or sum(map(len,cells)) != len(row)
                    or row is not header and any(len(c)!=1 for c in cells)):
                break
            grid.append([sorted(c,key=lambda l:l['box'].y0) for c in cells])
        if len(grid) != len(rows)+1:
            continue
        native_order = [l for row in grid for cell in row for l in cell]
        canonical = lambda s: normalize('NFKC',s).strip()
        if [canonical(l['text']) for l in native_order] != [canonical(s) for s in source]:
            continue
        # Nonword symbols carry no translation ambiguity. A changed mark must
        # never be accepted merely because the line count still agrees.
        if any(not any(c.isalpha() for c in s) and canonical(s)!=canonical(t)
               for s,t in zip(source,translated)):
            continue
        replacements = glyph_replacements or {}
        if any(ord(c)<32 and c not in replacements for t in translated for c in t):
            continue
        cursor = 0; rendered = []; colors = []; cell_text = []
        for number,row in enumerate(grid):
            rendered_cells=[]; texts=[]; row_colors=[]
            for col,cell in enumerate(row):
                values=translated[cursor:cursor+len(cell)]; cursor+=len(cell)
                text=' '.join(values)
                for before,after in replacements.items():
                    text=text.replace(before,after)
                texts.append(text)
                tag = 'th' if number == 0 else 'td'
                rendered_cells.append('<'+tag+'>'+escape(text)+'</'+tag+'>')
                rect=cell[0]['box']
                matches=[d['fill'] for d in fills
                         if abs(d['rect'].x0-boundaries[col])<.1
                         and abs(d['rect'].x1-boundaries[col+1])<.1
                         and d['rect'].contains(rect)]
                if len(matches)>1:
                    break
                row_colors.append(matches[0] if matches else None)
            if len(row_colors)!=len(row) or any(c!=row_colors[0] for c in row_colors):
                break
            color=('#'+''.join(f'{round(c*255):02X}' for c in row_colors[0])) if row_colors[0] else None
            colors.append(color);cell_text.append(texts)
            rendered.append('<tr'+(' bgcolor="'+color+'"' if color else '')+'>'+''.join(rendered_cells)+'</tr>')
        if len(rendered)!=len(grid):
            continue
        candidates.append(dict(html='<table>'+''.join(rendered)+'</table>',cells=cell_text,
            row_colors=colors,bbox=[region.x0/page.rect.width,region.y0/page.rect.height,
                                  region.x1/page.rect.width,region.y1/page.rect.height],
            original_lines=source,translated_lines=translated,
            method='reviewed_native_shaded_cell_grid_v1'))
    return candidates[0] if len(candidates)==1 else None
