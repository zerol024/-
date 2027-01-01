# -*- coding: utf-8 -*-
"""V1.4.3: local geometric candidates, not final engineering recognition."""
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

VERSION = 'V1.4.3'
OUTPUT = Path(__file__).resolve().parent / 'geometry_results'


def load_image(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        bg.alpha_composite(im)
        return bg.convert('RGB')


def bbox(contour):
    x, y, w, h = cv2.boundingRect(contour)
    return [int(x), int(y), int(x+w), int(y+h)]


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def size(b):
    return b[2]-b[0], b[3]-b[1]


def center(b):
    return (b[0]+b[2])/2, (b[1]+b[3])/2


def inside(a, b):
    return a[0]>=b[0] and a[1]>=b[1] and a[2]<=b[2] and a[3]<=b[3]


def same_center(a,b):
    aw,ah=size(a); bw,bh=size(b)
    ax,ay=center(a); bx,by=center(b)
    return (abs(ax-bx)<=.14*max(aw,bw) and abs(ay-by)<=.14*max(ah,bh)
            and .48<=aw/bw<=2.1 and .48<=ah/bh<=2.1)


def _detect_pass(image, fixed_threshold=None):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    if fixed_threshold is None:
        threshold, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    else:
        threshold, ink = cv2.threshold(gray, fixed_threshold, 255, cv2.THRESH_BINARY_INV)
    contours, hier = cv2.findContours(ink.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return [], [], threshold
    hier = hier[0]
    W,H=image.size; short=min(W,H)
    low=max(10, .008*short); high=max(30,.19*short)
    shapes=[]; cells=[]
    for i,c in enumerate(contours):
        parent=int(hier[i][3]); child=int(hier[i][2])
        # Closed white interiors of ink outlines. Odd hierarchy depths are holes.
        if parent<0: continue
        depth=0; p=i
        while hier[p][3]>=0:
            depth+=1; p=int(hier[p][3])
        if depth%2!=1: continue
        b=bbox(c); w,h=size(b)
        if h<low or h>high or w<low*.65: continue
        area=cv2.contourArea(c); per=cv2.arcLength(c,True)
        if per<=0 or area<=0: continue
        poly=cv2.approxPolyDP(c,.025*per,True)
        rectangularity=area/(w*h)
        if 4==len(poly) and rectangularity>.78 and .42<=w/h<=12 and w<=.65*W:
            cells.append(b)
        if not (.72<=w/h<=1.65 and w<=high*1.5 and child>=0): continue
        # An enclosed ink component must be present, but its identity is unknown.
        hull=cv2.convexHull(c)
        convexity=area/max(1,cv2.contourArea(hull))
        if convexity<.90: continue
        circ=4*math.pi*area/(per*per)
        n=len(poly)
        if n==6 and rectangularity>.60 and rectangularity<.88:
            kind='hexagon'
        elif n>=7 and circ>.73 and .78<=w/h<=1.28 and .58<rectangularity<.86:
            kind='circle'
        else: continue
        # Record nearest outline when it is not connected to unrelated geometry.
        outer=bbox(contours[parent]); ow,oh=size(outer)
        if ow<=w*1.35 and oh<=h*1.35 and inside(b,outer): b=outer
        shapes.append(dict(kind=kind,bbox_px=b,interior_bbox_px=bbox(c),contour_index=i))
    # Neighboring rectangular cells: one roughly square symbol cell followed by text cells.
    cells.sort(key=lambda b:(b[1],b[0]))
    frames=[]
    for a in cells:
        aw,ah=size(a)
        if not .65<=aw/ah<=1.6: continue
        row=[a]
        while len(row)<10:
            last=row[-1]; lw,lh=size(last)
            options=[]
            for b in cells:
                bw,bh=size(b); gap=b[0]-last[2]
                if b in row or not (-2<=gap<=max(5,.22*ah)): continue
                if abs(b[1]-a[1])>max(3,.15*ah) or abs(b[3]-a[3])>max(3,.15*ah): continue
                options.append(b)
            if not options: break
            row.append(min(options,key=lambda b:b[0]))
        if len(row)<2: continue
        b=union(row); w,h=size(b)
        if not (2.2 if len(row)==2 else 2.5)<=w/h<=13 or w>.75*W: continue
        # Typical feature control frame has at least one wider value cell.
        if not any(size(c)[0]>=1.35*ah for c in row[1:]): continue
        if any(inside(b,f['bbox_px']) for f in frames): continue
        frames=[f for f in frames if not inside(f['bbox_px'],b)]
        frames.append(dict(kind='feature_control_frame_candidate',bbox_px=b,cell_bboxes_px=row))
    # Exclude rows in obvious stacked tables, but retain isolated rows for review.
    def stacked(f,g):
        a,b=f['bbox_px'],g['bbox_px']; aw,ah=size(a); bw,bh=size(b)
        overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))
        gap=max(a[1],b[1])-min(a[3],b[3])
        return overlap>=.75*min(aw,bw) and -2<=gap<=.35*max(ah,bh)
    frames=[f for f in frames if not any(f is not g and stacked(f,g) for g in frames)]
    # Merge concentric circles (double outlines) and discard modifier circles inside frames.
    shapes.sort(key=lambda s:-math.prod(size(s['bbox_px'])))
    markers=[]
    for s in shapes:
        if any(inside(s['bbox_px'],f['bbox_px']) for f in frames): continue
        found=next((m for m in markers if m['kind'] in ('circle','double_circle') and s['kind']=='circle'
                    and same_center(m['bbox_px'],s['bbox_px'])),None)
        if found:
            found['kind']='double_circle'
            found['nested_interiors_px'].append(s['interior_bbox_px'])
        else:
            markers.append(dict(kind=s['kind'],bbox_px=s['bbox_px'],interior_bbox_px=s['interior_bbox_px'],nested_interiors_px=[]))
    markers.sort(key=lambda x:(x['bbox_px'][1],x['bbox_px'][0]))
    frames.sort(key=lambda x:(x['bbox_px'][1],x['bbox_px'][0]))
    for i,m in enumerate(markers,1):
        m.update(candidate_id=f'M{i:03}',needs_review=True,original_number=None)
    for i,f in enumerate(frames,1):
        f.update(candidate_id=f'F{i:03}',needs_review=True)
    return markers,frames,threshold


def detect(image, marker_threshold=200):
    # Otsu for frame cells, a lighter threshold for pale inspection outlines.
    _, frames, otsu = _detect_pass(image)
    effective=max(float(marker_threshold),float(otsu))
    markers, _, _ = _detect_pass(image, effective)
    markers=[m for m in markers if not any(inside(m['bbox_px'],f['bbox_px']) for f in frames)]
    for i,m in enumerate(markers,1): m['candidate_id']=f'M{i:03}'
    return markers,frames,dict(frame_otsu=float(otsu),marker_threshold=effective)


def run(path,output=OUTPUT,marker_threshold=200):
    image=load_image(path)
    start=time.perf_counter()
    markers,frames,thresholds=detect(image,marker_threshold)
    elapsed=round(time.perf_counter()-start,3)
    folder=Path(output)/(path.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:6])
    folder.mkdir(parents=True,exist_ok=False)
    image.save(folder/'page.png')
    marked=image.copy(); d=ImageDraw.Draw(marked); line=max(2,round(max(image.size)/1000))
    for item in markers+frames:
        b=item['bbox_px']; color={'hexagon':'#15803d','circle':'#d97706','double_circle':'#9333ea'}.get(item['kind'],'#2563eb')
        d.rectangle((b[0],b[1],b[2]-1,b[3]-1),outline=color,width=line)
        if 'cell_bboxes_px' in item:
            for cb in item['cell_bboxes_px']:
                d.rectangle((cb[0],cb[1],cb[2]-1,cb[3]-1),outline=color,width=1)
        d.text((b[0],max(0,b[1]-12)),item['candidate_id'],fill=color,stroke_width=1,stroke_fill='white')
    marked.save(folder/'geometry_bbox.png')
    data=dict(source='geometry',module_version=VERSION,engine='opencv',engine_version=cv2.__version__,image_name=path.name,
              image_size_px=list(image.size),pixel_origin=[0,0],coordinate_system='top-left pixels of saved page.png; x right, y down; bbox [x0,y0,x1,y1) ',
              thresholds=thresholds,elapsed_seconds=elapsed,marker_count=len(markers),frame_count=len(frames),markers=markers,frames=frames,
              note='Geometry candidates only; no confirmed numbers, symbols, or engineering characteristics. All require review.')
    (folder/'geometry_result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (folder/'geometry_result.txt').write_text('\n'.join(f'{i["candidate_id"]} | {i["kind"]} | {i["bbox_px"]}' for i in markers+frames),encoding='utf-8')
    return folder,data






