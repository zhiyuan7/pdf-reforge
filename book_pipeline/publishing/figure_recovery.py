"""Preserve figure-only source pages when OCR splits diagram labels into math."""
from collections import defaultdict
from pathlib import Path
import re

from book_pipeline.ingestion.math_syntax import formula_tags
from book_pipeline.structure.headings import valid_box
from book_pipeline.structure.numbered import CAPTION_ROLES


def outlined_label_paths(page):
    """Keep adjacent filled glyph outlines whole at a crop's search edge."""
    paths = page.get_drawings()
    small = [p for p in paths if 'f' in p['type'] and 0 < p['rect'].width <= 16
             and 2 <= p['rect'].height <= 20]
    # A glyph near the search boundary can be split into separate paths (b and
    # its parenthesis, for example). A matching baseline and a small gap supply
    # independent evidence for considering the complete label as one object.
    clusters = []
    for p in sorted(small, key=lambda p:(p['rect'].x0,p['rect'].y0)):
        rect = p['rect']
        matches = [c for c in clusters
                   if .5 <= rect.height/c.height <= 2
                   and abs(rect.y1-c.y1) <= .3*max(rect.height,c.height)
                   and 0 <= rect.x0-c.x1 <= .8*max(rect.height,c.height)
                   and (c | rect).width <= 24]
        if len(matches)==1:
            matches[0].include_rect(rect)
        else:
            clusters.append(rect+ (0,0,0,0))
    return paths + [dict(rect=c,type='f',complete_label=True) for c in clusters
                    if sum(c.contains(p['rect']) for p in small) >= 2]


def recover_native_vector_labels(index,directory,edited_atoms=(), *, reviewed_pages=()):
    """Include nearby outlined plot labels without crossing owned text.

    Native plots can encode tick/axis labels as small vector paths. They have
    no text spans, so a layout box tightly enclosing the axes can lose them.
    Only bounded, unassigned source paths can enlarge the rendered crop.
    OCR-derived boxes require an explicit page review and live native text;
    this also covers native pages that fell back to OCR during extraction.
    """
    source=index.source.get('source_pdf')
    if not source or not Path(source).is_file():return {}
    import pymupdf
    result={}
    page_paths={}
    with pymupdf.open(source) as pdf:
        for atom in index.atoms:
            native = atom.get('extraction_method') == 'native'
            reviewed_ocr = (atom.get('extraction_method') == 'ocr'
                            and atom['page']+1 in reviewed_pages)
            if (atom['kind']!='image' or not (native or reviewed_ocr)
                    or atom['id'] in edited_atoms or atom.get('recovery_issue')
                    or not valid_box(atom.get('bbox')) or not 0<=atom['page']<len(pdf)):
                continue
            page=pdf[atom['page']]
            if reviewed_ocr and not page.get_text('words'):
                continue
            b=atom['bbox'];region=list(b)
            clipped_filled_ink=False
            completed_labels=[]
            blockers=[a['bbox'] for a in index.atoms if a['page']==atom['page']
                      and a['id']!=atom['id'] and valid_box(a.get('bbox'))]
            image_blockers=[a['bbox'] for a in index.atoms if a['page']==atom['page']
                            and a['id']!=atom['id'] and a['kind']=='image'
                            and valid_box(a.get('bbox'))]
            image_boxes=[(a['id'],a['bbox']) for a in index.atoms if a['page']==atom['page']
                         and a['kind']=='image' and valid_box(a.get('bbox'))]
            def distance(c, box):
                return (max(box[0]-c[2],c[0]-box[2],0)*page.rect.width)**2 + (
                    max(box[1]-c[3],c[1]-box[3],0)*page.rect.height)**2
            overlaps=lambda a,c:min(a[2],c[2])>max(a[0],c[0]) and min(a[3],c[3])>max(a[1],c[1])
            def blocked(region):
                # Extraction boxes can already overlap at a panel boundary.
                # Preserve that intersection, but never enlarge it or accept
                # an overlap with independently owned prose or mathematics.
                def area(box, other):
                    return (max(0,min(box[2],other[2])-max(box[0],other[0]))
                            *max(0,min(box[3],other[3])-max(box[1],other[1])))
                return any(overlaps(region,other) and
                           (other not in image_blockers or
                            area(region,other)>area(b,other)+1e-12)
                           for other in blockers)
            if atom['page'] not in page_paths:
                page_paths[atom['page']] = outlined_label_paths(page)
            for path in page_paths[atom['page']]:
                rect=path['rect']
                c=[rect.x0/page.rect.width,rect.y0/page.rect.height,
                   rect.x1/page.rect.width,rect.y1/page.rect.height]
                halo = .08 if path.get('complete_label') else .05
                if (not valid_box(c) or c[2]-c[0]>.08 or c[3]-c[1]>.08
                        or c[0]<b[0]-halo or c[1]<b[1]-.05
                        or c[2]>b[2]+halo or c[3]>b[3]+.05
                        or (path.get('complete_label') and
                            (c[2]<b[0]-.05 or c[0]>b[2]+.05))
                        or any(overlaps(c,other) for other in blockers)):
                    continue
                # Panel letters between two rows belong to the nearer image.
                # Ties have no reliable owner and must not enlarge either crop.
                own_distance=distance(c,b)
                if any(other!=atom['id'] and distance(c,box)<=own_distance+1e-6
                       for other,box in image_boxes):
                    continue
                proposed=[min(region[0],c[0]),min(region[1],c[1]),
                          max(region[2],c[2]),max(region[3],c[3])]
                if not blocked(proposed):
                    if path.get('complete_label') and proposed != region:
                        completed_labels.append(c)
                    region=proposed
                    # A glyph bisected by the crop can lose its upper half
                    # while protruding less than the normal overshoot cutoff.
                    # Require substantial filled ink on both sides of the
                    # original edge, not a thin stroke or antialiasing fringe.
                    area=rect.width*rect.height
                    overlap=(max(0,min(c[2],b[2])-max(c[0],b[0]))*page.rect.width
                             *max(0,min(c[3],b[3])-max(c[1],b[1]))*page.rect.height)
                    protrusion=max(abs(x-y)*scale for x,y,scale in
                                   zip(proposed,b,[page.rect.width,page.rect.height]*2))
                    if ('f' in path['type'] and area>=4 and .15<=overlap/area<=.85
                            and protrusion>=.5):
                        clipped_filled_ink=True
            # Small outlined panel letters can extend only a few points beyond
            # a tight plot box. Reject minor stroke overshoot while retaining
            # these labels; ownership and text barriers were checked above.
            if max(abs(x-y) for x,y in zip(region,b))<.003 and not clipped_filled_ink:continue
            # A small antialiasing border is clipped to the same text barriers.
            padded=[max(0,region[0]-.001),max(0,region[1]-.001),
                    min(1,region[2]+.001),min(1,region[3]+.001)]
            if not blocked(padded):region=padded
            path=Path(directory)/'images'/('native-vector-labels-'+atom['id']+'.png')
            path.parent.mkdir(parents=True,exist_ok=True)
            clip=pymupdf.Rect([v*d for v,d in zip(region,[page.rect.width,page.rect.height]*2)])
            page.get_pixmap(dpi=240,clip=clip,alpha=False).save(path)
            result[atom['id']]=dict(asset=str(path.resolve()),bbox=region,page=atom['page']+1,
                labels=[],method='bounded_unassigned_native_vector_labels',original_bbox=b,
                **({'completed_label_boxes':completed_labels} if completed_labels else {}))
    return result


def recover_fragmented_figures(index, registry, directory, edited_atoms=()):
    source_pdf = index.source.get('source_pdf')
    if not source_pdf:
        return {}
    by_page = defaultdict(list)
    for atom in index.atoms:
        by_page[atom['page']].append(atom)
    result = {}
    for page, atoms in by_page.items():
        images = [a for a in atoms if a['kind'] == 'image']
        targets = [r for r in registry if r.get('page') == page + 1]
        if len(images) != 1 or len(targets) != 1 or targets[0]['kind'] != 'figure':
            continue
        image = images[0]
        labels = [a for a in atoms if a['id'] != image['id'] and a['role'] not in CAPTION_ROLES]
        # Restrict recovery to a complete diagram page: no prose, corrections,
        # linked text, or independent objects can be hidden by this operation.
        if not labels or any(a['id'] in edited_atoms for a in atoms):
            continue
        if any(a['kind'] not in {'text', 'math', 'display_math'} or len(a['content']) > 40
               or re.search(r'[。！？；]', a['content']) for a in labels):
            continue
        if not any(len(re.findall(r'\\tag\*?\s*\{', a['content'])) != len(formula_tags(a['content']))
                   for a in labels if a['kind'] in {'math', 'display_math'}):
            continue
        if not all(valid_box(a.get('bbox')) for a in [image, *labels]):
            continue
        box = image['bbox']
        if not all(a['bbox'][0] >= box[0] - .15 and a['bbox'][2] <= box[2] + .15
                   and a['bbox'][1] >= box[1] - .06 and a['bbox'][3] <= box[3] + .06 for a in labels):
            continue
        boxes = [a['bbox'] for a in [image, *labels]]
        region = [max(0, min(b[0] for b in boxes) - .008), max(0, min(b[1] for b in boxes) - .008),
                  min(1, max(b[2] for b in boxes) + .008), min(1, max(b[3] for b in boxes) + .008)]
        import pymupdf
        path = Path(directory) / 'images' / f'source-figure-page-{page+1:06d}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(source_pdf) as document:
            source = document[page]
            clip = pymupdf.Rect(region[0] * source.rect.width, region[1] * source.rect.height,
                                region[2] * source.rect.width, region[3] * source.rect.height)
            source.get_pixmap(dpi=180, clip=clip, alpha=False).save(path)
        result[image['id']] = dict(asset=str(path.resolve()), bbox=region, page=page+1,
                                  labels=[a['id'] for a in labels])
    return result
