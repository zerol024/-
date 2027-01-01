# -*- coding: utf-8 -*-
"""C12.2: local multi-pass OCR, with original-page coordinates and evidence."""
import argparse
import json
import math
import re
import unicodedata
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
from PIL import Image, ImageDraw, ImageOps

VERSION = 'V1.4.5-C12.3'
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'ocr_results'


def load_image(path):
    with Image.open(path) as src:
        if getattr(src, 'n_frames', 1) > 1:
            print('提示：多帧图片仅识别第一帧。')
        im = ImageOps.exif_transpose(src).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        bg.alpha_composite(im)
        return bg.convert('RGB')


def normalize_rows(raw, size, review_score=0.8):
    """Preserve OCR strings; report malformed rows rather than guessing."""
    w, h = size
    lines, rejected = [], []
    for idx, row in enumerate(raw if raw is not None else [], 1):
        try:
            if len(row) != 3:
                raise ValueError('unexpected OCR row length')
            points, txt, score = row
            if not isinstance(txt, str) or not txt.strip():
                raise ValueError('empty text')
            if len(points) != 4 or any(len(p) != 2 for p in points):
                raise ValueError('expected four xy points')
            poly = [[float(p[0]), float(p[1])] for p in points]
            score = float(score)
            if not all(math.isfinite(v) for p in poly for v in p) or not 0 <= score <= 1:
                raise ValueError('invalid coordinate or confidence')
            # Permit at most one pixel of numerical boundary overshoot.
            if any(not (-1 <= x <= w+1 and -1 <= y <= h+1) for x,y in poly):
                raise ValueError('coordinate outside image')
            poly = [[round(min(w,max(0,x)),3),round(min(h,max(0,y)),3)] for x,y in poly]
            xs, ys = zip(*poly)
            bbox = [min(xs),min(ys),max(xs),max(ys)]
            area = abs(sum(poly[i][0]*poly[(i+1)%4][1]-poly[(i+1)%4][0]*poly[i][1] for i in range(4)))/2
            if area <= 0 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValueError('degenerate polygon')
            lines.append(dict(line_id=len(lines)+1, raw_index=idx, text=txt,
                              bbox_px=bbox, polygon_px=poly, confidence=round(score,6),
                              needs_review=score < review_score))
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            rejected.append({'raw_index':idx,'reason':str(exc),'raw_repr':repr(row)})
    return lines, rejected


def tile_boxes(size, tile=2304, overlap=320, max_tiles=12):
    """Cover the complete page, adapting tile size to bound CPU work."""
    w,h=size
    def starts(n,t):
        if n <= t: return [0]
        result=list(range(0,n-t+1,t-overlap))
        if result[-1]!=n-t: result.append(n-t)
        return result
    while len(starts(w,tile))*len(starts(h,tile)) > max_tiles:
        tile=int(tile*1.25)+1
    return [(x,y,min(x+tile,w),min(y+tile,h))
            for y in starts(h,tile) for x in starts(w,tile)]


def remap_rows(raw, box, rotation=0):
    """Inverse transform PIL ROTATE_90 (counterclockwise) or ROTATE_270.
    Coordinates use pixel-boundary convention, as in original OCR export.
    Malformed rows are left for normalize_rows to reject.
    """
    x0,y0,x1,y1=box; w=x1-x0; h=y1-y0
    result=[]
    for row in raw if raw is not None else []:
        try:
            pts,txt,score=row
            points=[]
            for x,y in pts:
                x,y=float(x),float(y)
                if rotation==90: x,y=w-y,x
                elif rotation==270: x,y=y,h-x
                points.append([x+x0,y+y0])
            result.append([points,txt,score])
        except (TypeError,ValueError,IndexError,OverflowError):
            result.append(row)
    return result


def remap_scaled_rows(raw, crop_box, scale, rotation=270):
    """Map OCR rows from an upscaled/rotated crop back to page coordinates."""
    x0,y0,x1,y1=crop_box
    sw=round((x1-x0)*scale); sh=round((y1-y0)*scale)
    mapped=remap_rows(raw,(0,0,sw,sh),rotation)
    result=[]
    for row in mapped:
        try:
            pts,txt,score=row
            points=[[float(x)/scale+x0,float(y)/scale+y0] for x,y in pts]
            result.append([points,txt,score])
        except (TypeError,ValueError,IndexError,OverflowError):
            result.append(row)
    return result


def candidate_roi_boxes(raw_passes, size, zone=None):
    """Find compact rotated dimension labels/fragments worth a high-resolution reread."""
    rows=[]
    for raw in raw_passes:
        parsed,_=normalize_rows(raw,size,review_score=0.0)
        rows.extend(parsed)
    if zone:
        rows=[r for r in rows if zone[0]<=(r["bbox_px"][0]+r["bbox_px"][2])/2<=zone[2] and zone[1]<=(r["bbox_px"][1]+r["bbox_px"][3])/2<=zone[3]]
    candidates=[]
    digit_rows=[]
    for r in rows:
        b=r.get('bbox_px')
        if not b:continue
        x,y,X,Y=map(float,b);w=X-x;h=Y-y;text=compact(r['text'])
        if re.fullmatch(r'\d',text):
            digit_rows.append(r)
        # Two independent passes already reading a complete tolerant dimension
        # do not need another expensive local OCR call.
        if zone and re.fullmatch(r"(?:[øφ])?\d+(?:\.\d+)?(?:°)?±\d+(?:\.\d+)?(?:°)?",text) and r.get("confidence",0)>=.96 and any(o is not r and compact(o["text"])==text and o.get("confidence",0)>=.96 and _same_location(b,o["bbox_px"]) for o in rows):
            continue
        # Short vertical labels such as 1x45°, 45° and 16 are the main
        # beneficiaries of a crop-upscale-and-rotate recognition pass.
        if (h>=1.18*w and h<=180 and w<=100 and y<.88*size[1] and
                len(text)<=8 and re.search(r'\d|[x×°]',text)):
            candidates.append([x,y,X,Y])
    # Join adjacent one-character digits aligned in one vertical column.
    for i,a in enumerate(digit_rows):
        ba=a['bbox_px'];aw=ba[2]-ba[0];ah=ba[3]-ba[1]
        for b_row in digit_rows[i+1:]:
            bb=b_row['bbox_px'];bw=bb[2]-bb[0];bh=bb[3]-bb[1]
            xov=max(0,min(ba[2],bb[2])-max(ba[0],bb[0]))/max(1,min(aw,bw))
            gap=max(0,max(ba[1],bb[1])-min(ba[3],bb[3]))
            if xov>=.78 and gap<=.30*max(ah,bh):
                candidates.append([min(ba[0],bb[0]),min(ba[1],bb[1]),
                                   max(ba[2],bb[2]),max(ba[3],bb[3])])
    expanded=[]
    for b in candidates:
        x,y,X,Y=b;w=X-x;h=Y-y
        if h>1.18*w:
            # For vertically rotated text, the missing leading glyph often
            # sits just beyond the OCR box at its reading-start side.
            pl=max(28,round(.95*h));pr=max(22,round(.50*h));py=max(24,round(.55*h))
        else:
            pl=pr=max(24,round(.65*max(w,h)));py=max(20,round(.45*max(w,h)))
        q=[max(0,round(x-pl)),max(0,round(y-py)),
           min(size[0],round(X+pr)),min(size[1],round(Y+py))]
        if q[2]-q[0]<20 or q[3]-q[1]<20:continue
        if any(_overlap(q,old)[1]>.72 for old in expanded):continue
        expanded.append(q)
    return expanded[:24]


def _richer_dimension_text(old, new):
    a,b=compact(old),compact(new)
    if not a or len(b)<=len(a) or a not in b:
        return False
    # Prefer a complete dimension expression over a contained OCR fragment.
    return bool(re.search(r'\d',b) and
                (re.search(r'[°±]|[x×]',b) or re.fullmatch(r'\d{2,4}',b) or
                 re.search(r'(?:H|h|f|g|js)\d{1,2}',b,re.I)))


def compact(text):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',text).casefold()).replace(',','.').replace('×','x')


def _area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def _overlap(a,b):
    inter=_area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    aa,bb=_area(a),_area(b)
    return inter/max(1,min(aa,bb)),inter/max(1,aa+bb-inter)


def _vertical(b): return b[3]-b[1] > 1.3*(b[2]-b[0])


def _evidence(row):
    return {k:row[k] for k in ('text','bbox_px','polygon_px','confidence','ocr_pass') if k in row}


def _record(old,new,reason):
    old.setdefault('ocr_alternatives',[]).append(dict(_evidence(new),reason=reason))


def _same_location(a,b):
    cover,iou=_overlap(a,b)
    # Prevent merging adjacent labels or large boxes covering different labels.
    return cover>=0.65 and iou>=0.48


def _richer_symbol_text(old,new):
    a,b=compact(old),compact(new)
    symbols='ø⌀φ⌴⌵↧↓」'
    strip=lambda s: ''.join(c for c in s if c not in symbols)
    # A new observed symbol is useful only when the rest of the string agrees.
    # Do not synthesize a symbol or substitute numeric characters.
    return (strip(a)==strip(b) and any(c in b for c in symbols[:-1]) and
            sum(c in symbols[:-1] for c in b)>sum(c in symbols[:-1] for c in a))


def merge_passes(passes, size, review_score=0.8):
    """Merge OCR observations spatially; preserve source and conflicting readings.
    A supplemental pass is not independent proof of engineering meaning.
    """
    lines=[]; rejected=[]; stats=[]
    native=[(label,raw) for label,raw in passes if label.startswith('native_scan_')]
    for label,raw in passes:
        if label.startswith('native_scan_'):continue
        rows,bad=normalize_rows(raw,size,review_score)
        rejected.extend(dict(r,ocr_pass=label) for r in bad)
        stat=dict(pass_id=label,valid=len(rows),rejected=len(bad),added=0,matched=0,replaced=0,conflicts=0)
        for r in rows:
            r['ocr_pass']=label
            if label.startswith('axis_guided_'):
                matches=[(_overlap(r['bbox_px'],o['bbox_px'])[0],o) for o in lines if _overlap(r['bbox_px'],o['bbox_px'])[0]>.40]
                if matches:
                    _record(max(matches,key=lambda x:x[0])[1],r,'paired_arrow_text_reread');stat['matched']+=1
                else:
                    r['needs_review']=True;lines.append(r);stat['added']+=1
                continue
            if label=='whole_0':
                lines.append(r);stat['added']+=1;continue
            b=r['bbox_px']; text=compact(r['text'])
            # Final local rereads are independent observations only. Keep
            # the established primary OCR rows and attach close alternatives.
            if label.startswith('roi_final_'):
                matches=[(_overlap(b,x['bbox_px'])[1],x) for x in lines if _same_location(b,x['bbox_px'])]
                if matches:
                    _,parent=max(matches,key=lambda v:v[0])
                    _record(parent,r,'local_oriented_reread')
                    stat['matched']+=1
                continue
            # Repair an observed complete decimal covering multiple short numeric
            # fragments in the same column/row. Never infer digits from symmetry.
            fragments=[]
            if re.fullmatch(r'[+-]?\d+[.]\d+',text) and r['confidence']>=review_score:
                for old in lines:
                    a=old['bbox_px']; o=compact(old['text'])
                    cover,_=_overlap(a,b)
                    contained=_area(a)<=_area(b)*0.78 and cover>=0.80
                    if contained and re.fullmatch(r'\d{1,2}',o):
                        # The new box must cover the fragment along the text axis.
                        axis=0 if _vertical(b) else 1
                        center=lambda q:(q[axis]+q[axis+2])/2
                        if abs(center(a)-center(b))<=0.42*(b[axis+2]-b[axis]): fragments.append(old)
            # Require multiple fragments and at least one low-confidence fragment.
            if len(fragments)>=2 and any(x['confidence']<review_score for x in fragments):
                if not any(_same_location(b,x['bbox_px']) for x in lines if x not in fragments):
                    for old in fragments:
                        _record(r,old,'complete_decimal_over_fragments')
                        r.setdefault('ocr_alternatives',[]).extend(old.get('ocr_alternatives',[]))
                    r['needs_review']=True
                    index=min(lines.index(x) for x in fragments)
                    lines=[x for x in lines if x not in fragments]
                    lines.insert(index,r);stat['replaced']+=len(fragments);continue
            matches=[( _overlap(b,x['bbox_px'])[1],i,x) for i,x in enumerate(lines) if _same_location(b,x['bbox_px'])]
            if not matches:
                # A small reread inside an existing complete label is evidence, not
                # a new dimension. Preserve it, including a conflicting fragment.
                parent=next((x for x in lines if _area(b)<_area(x['bbox_px'])*0.6 and _overlap(b,x['bbox_px'])[0]>=0.85 and text and len(text)<=2),None)
                if parent is not None:
                    _record(parent,r,'contained_fragment');stat['matched']+=1;continue
                lines.append(r);stat['added']+=1;continue
            _,i,old=max(matches,key=lambda v:v[0]); prev=compact(old['text'])
            if prev==text:
                _record(old,r,'same_text_same_location');stat['matched']+=1
            elif r['confidence']>=review_score and (_richer_symbol_text(old['text'],r['text']) or _richer_dimension_text(old['text'],r['text'])):
                reason='observed_symbol_recovery' if _richer_symbol_text(old['text'],r['text']) else 'higher_resolution_complete_dimension'
                _record(r,old,reason)
                r.setdefault('ocr_alternatives',[]).extend(old.get('ocr_alternatives',[]))
                r['needs_review']=True;lines[i]=r;stat['replaced']+=1
            else:
                _record(old,r,'conflicting_reading');old['needs_review']=True;stat['conflicts']+=1
        stats.append(stat)
    if native:
        bad,extra=merge_native_evidence(lines,native,size,review_score)
        rejected.extend(bad);stats.extend(extra)
    for i,row in enumerate(lines,1): row['line_id']=i
    return lines,rejected,stats


def worksheet_graphic_zone(passes,size):
    # Only work-unit sheets identified by all three semantic boundaries.
    res=[]
    for _,raw in passes:
        rr,_=normalize_rows(raw,size,0)
        res.extend(rr)
    def find(t):return [r['bbox_px'] for r in res if t in compact(r['text']) and r['confidence']>=.85]
    a,b,c=find('总时间'),find('主要组成件'),find('本工作单元表还适')
    if not (a and b and c and find('工作单元表')):return None
    q=(0,round(max(x[3] for x in a)),round(min(x[0] for x in c)),round(min(x[1] for x in b)))
    return q if q[2]>200 and q[3]-q[1]>100 else None


def worksheet_angle_passes(im,engine,zone,source=None,page=1,viewport=None):
    """High-resolution graphic compartment only. All coordinates inverse mapped."""
    a,b,c,d=zone;scale=min(2.2,2400/max(c-a,d-b))
    tile=None;ox,oy=a,b
    if source and Path(source).suffix.lower()=='.pdf':
        try:
            import fitz
            with fitz.open(str(source)) as doc:
                pg=doc[page-1]
                vx,vy=viewport['bbox_px'][:2] if viewport else (0,0)
                fw,fh=viewport['original_size_px'] if viewport else im.size
                sx=fw/pg.rect.width;sy=fh/pg.rect.height
                if not pg.rotation:
                    px=pg.get_pixmap(matrix=fitz.Matrix(sx*scale,sy*scale),clip=fitz.Rect((a+vx)/sx,(b+vy)/sy,(c+vx)/sx,(d+vy)/sy),alpha=False)
                    tile=Image.frombytes('RGB',(px.width,px.height),px.samples);ox,oy=px.x/scale-vx,px.y/scale-vy
        except (OSError,ValueError,IndexError,RuntimeError):pass
    if tile is None:tile=im.crop(zone).resize((round((c-a)*scale),round((d-b)*scale)),Image.Resampling.LANCZOS)
    tile=ImageOps.autocontrast(tile.convert('L'),cutoff=0).convert('RGB')
    out=[]
    for angle in (0,-32,32,-60,60):
        view=tile if not angle else tile.rotate(angle,expand=True,resample=Image.Resampling.BICUBIC,fillcolor='white')
        raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
        theta=math.radians(angle);co,si=math.cos(theta),math.sin(theta)
        mapped=[]
        for row in (raw if raw is not None else []):
            try:
                poly,txt,score=row
                if not isinstance(txt,str) or float(score)<.90 or not re.search(r'\d',txt) or len(txt)>80:continue
                pts=[]
                for x,y in poly:
                    x-=view.width/2;y-=view.height/2
                    pts.append([(co*x-si*y+tile.width/2)/scale+ox,(si*x+co*y+tile.height/2)/scale+oy])
                if not all(a-2<=x<=c+2 and b-2<=y<=d+2 for x,y in pts):continue
                # Keep explicit angle, tolerance, model group, or labeled weld
                # readings only. Bare integers from rotated drawing lines are unsafe.
                t=compact(txt)
                if not (re.search(r'[°º′±≤≥øφ]|焊缝|压装长度|\d{3}/\d{3}|\d+x\d+',t) or re.fullmatch(r'\(?\d+(?:\.\d+)?[-–]\d+(?:\.\d+)?\)?',t)):continue
                mapped.append([pts,txt,float(score)])
            except (ValueError,TypeError,IndexError,ArithmeticError):continue
        out.append(('sheet_s4_'+str(angle),mapped))
    return out


def scan_local_rereads(im,engine,passes,source,page,limit=12):
    """Bounded high-resolution OCR observations on existing ambiguous
    scan labels. All coordinates map back to the original page.
    No new primary row is created by a reread alone."""
    import numpy as np
    if source is None:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        try:
            import fitz
            with fitz.open(str(source)) as doc:
                pg=doc[page-1]
                if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
        except (OSError,ValueError,RuntimeError,IndexError):return []
    elif ext not in ('.tif','.tiff'):return []
    # Retain the fast path for scan-only documents without inspection
    # overlays, and for vector work-unit pages handled elsewhere.
    rgb=np.asarray(im.convert('RGB'))[::2,::2].astype(np.int16)
    red=(rgb[:,:,0]-rgb[:,:,1]>55)&(rgb[:,:,0]-rgb[:,:,2]>55)
    if int(red.sum())<10:return []
    del red,rgb
    lines,_,_=merge_passes(passes,im.size)
    candidates=[]
    for l in lines:
        t=compact(l['text']);b=l['bbox_px'];x,y,X,Y=b
        if not re.search(r'\d',t) or len(t)>23 or not .03*im.width<(x+X)/2<.95*im.width or not .03*im.height<(y+Y)/2<.86*im.height:continue
        poly=np.array(l['polygon_px'],float)
        d=poly[1]-poly[0];e=poly[3]-poly[0];w=float(np.linalg.norm(d));h=float(np.linalg.norm(e))
        if min(w,h)<8 or max(w,h)>310:continue
        d/=w;e/=h
        if abs(float(np.dot(d,e)))>.25:continue
        # Skip clear, high-confidence identical evidence. A missing
        # degree, diameter prefix or tolerance can survive a high score;
        # geometric misorientation and disagreement trigger a reread.
        alts=l.get('ocr_alternatives',[])
        same=sum(compact(q.get('text',''))==t and float(q.get('confidence',0))>.93 for q in alts)
        conflict=sum(compact(q.get('text',''))!=t and float(q.get('confidence',0))>.75 for q in alts)
        angle=abs(math.degrees(math.atan2(d[1],d[0])))%180
        oblique=12<angle<168
        special=bool(re.search(r'[±°øφ⌀%]|(?:[hfg]\d{1,2})|[r][0-9]|[+−-]0[.]|[()]',t))
        if same>=2 and not conflict and not (oblique and special):continue
        if not (oblique or conflict or l['confidence']<.86):continue
        if not special and not (len(t)<=8 and oblique):continue
        # When polygon order is sideways for a vertical label, use the
        # actual long axis; perform the opposite orientation as well.
        if h>1.6*w:
            d,e=e,-d;w,h=h,w;origin=poly[1]
        else:origin=poly[0]
        score=2*int(special)+int(oblique)+min(2,conflict)+max(0,.93-l['confidence'])*3
        candidates.append((score,l,origin,d,e,w,h))
    out=[];chosen=[]
    for _,l,origin,d,e,w,h in sorted(candidates,key=lambda x:-x[0]):
        if len(chosen)>=limit:break
        if any(_overlap(l['bbox_px'],b)[0]>.65 for b in chosen):continue
        chosen.append(l['bbox_px'])
        # Small crop in the OCR baseline's own coordinate system; provide
        # white margins and upscale original pixels, not the full page.
        pad=max(8,.55*h);scale=min(3.0,max(1.5,64/max(12,h)))
        ow=max(20,round((w+2*pad)*scale));oh=max(20,round((h+2*pad)*scale))
        a=origin-pad*d-pad*e
        crop=im.transform((ow,oh),Image.Transform.AFFINE,(float(d[0]/scale),float(e[0]/scale),float(a[0]),float(d[1]/scale),float(e[1]/scale),float(a[1])),resample=Image.Resampling.BICUBIC,fillcolor='white')
        for rot in (0,180):
            view=ImageOps.autocontrast(crop.convert('L'),cutoff=0).convert('RGB')
            if rot:view=view.transpose(Image.Transpose.ROTATE_180)
            try:
                raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
            except Exception as exc:
                # Optional evidence only; preserve the established baseline.
                print('局部OCR复读未执行:',str(exc),flush=True);continue
            mapped=[]
            for item in raw if raw is not None else []:
                try:
                    pts,txt,confidence=item
                    if float(confidence)<.83 or not re.search(r'\d',str(txt)) or len(str(txt))>28:continue
                    new=[]
                    for u,v in pts:
                        if rot:u,v=ow-float(u),oh-float(v)
                        p=a+float(u)/scale*d+float(v)/scale*e
                        new.append([float(p[0]),float(p[1])])
                    xs,ys=zip(*new);b=[min(xs),min(ys),max(xs),max(ys)]
                    if not _same_location(b,l['bbox_px']):continue
                    mapped.append([new,txt,float(confidence)])
                except (ValueError,TypeError,IndexError,ArithmeticError):continue
            if mapped:out.append((f'roi_final_{len(chosen):02d}_{rot}',mapped))
    return out


def missing_axis_rois(im, lines, limit=6):
    """Find unoccupied text bands beside real paired filled-arrow dimension
    lines. The candidate is a pixel region, not an inferred numeric value."""
    import numpy as np
    from scipy.ndimage import binary_opening,label,find_objects
    hs=[min(l['bbox_px'][2]-l['bbox_px'][0],l['bbox_px'][3]-l['bbox_px'][1]) for l in lines if len(str(l.get('text','')))<=10 and re.search(r'\d',str(l.get('text','')))]
    if len(hs)<5:return []
    h=float(np.median(hs))
    if not 9<h<65:return []
    A=np.asarray(im.convert('RGB')).max(2)<175
    found=[]
    for vert,B in [(False,A),(True,A.T)]:
        M=binary_opening(B,structure=np.ones((1,max(10,round(1.4*h)))))
        for aa,bb in find_objects(label(M)[0]):
            y=(aa.start+aa.stop)//2;l=bb.start;r=bb.stop;w=r-l
            if not 1.55*h<w<8*h or aa.stop-aa.start>.25*h:continue
            if l<.025*B.shape[1] or r>.90*B.shape[1] or y<.03*B.shape[0] or y>.89*B.shape[0] or y<1.5*h:continue
            if y+round(.8*h)>=B.shape[0]:continue
            d=max(3,round(.28*h));v=B[y-d:y+d+1,l:r].sum(0)
            if len(v)<16:continue
            m=max(3,round(.13*h));k=int(min(w*.36,.95*h))
            if k<=m+2:continue
            stem=float(np.median(v[int(w*.4):int(w*.6)]))
            if not 0<stem<.16*h:continue
            ends=[v[m:k],v[-k:-m][::-1]]
            if not all(np.max(t)>=max(stem+2,.19*h) and np.max(t)<=.55*h and np.argmax(t)>len(t)*.26 and np.median(t[:max(2,len(t)//3)])<np.max(t)-1 for t in ends):continue
            if not all(B[max(0,y-round(.8*h)):y+round(.8*h),max(0,X-2):X+3].sum()>.70*h for X in (l,r-1)):continue
            # Text band is between arrows, on the conventional side of the
            # axis. Exclude arrowhead pixels and extension strokes.
            u=max(0,round(l+.18*w));U=min(B.shape[1],round(r-.18*w))
            v0=max(0,round(y-1.45*h));V=max(v0+1,round(y-.13*h))
            q=B[v0:V,u:U]
            if q.size==0:continue
            labs,_=label(q,np.ones((3,3),bool))
            boxes=[]
            for obj in find_objects(labs):
                a,b=obj;ch=a.stop-a.start;cw=b.stop-b.start
                if .10*h<ch<1.10*h and .06*h<cw<1.4*h and (ch>.35*h or cw>.35*h):boxes.append((b.start,a.start,b.stop,a.stop))
            if not boxes:continue
            # Choose one compact central group, not contours or hatch lines.
            bx=min(x[0] for x in boxes)+u;by=min(x[1] for x in boxes)+v0
            Bx=max(x[2] for x in boxes)+u;By=max(x[3] for x in boxes)+v0
            if not .35*h<By-by<1.12*h or not .12*h<Bx-bx<min(3.2*h,.66*w) or abs((bx+Bx)/2-(l+r)/2)>.25*w:continue
            b=[by,bx,By,Bx] if vert else [bx,by,Bx,By]
            if any(_overlap(b,o['bbox_px'])[0]>.40 for o in lines):continue
            if any(_overlap(b,x['bbox'])[0]>.45 for x in found):continue
            score=min(float(np.max(t))-stem for t in ends)
            found.append({'bbox':b,'vertical':vert,'axis':[y,l,y,r] if vert else [l,y,r,y],'score':score})
    return sorted(found,key=lambda x:-x['score'])[:limit]


def axis_guided_passes(im,engine,passes,source,page):
    """Direct recognition of isolated text between verified arrow pairs.
    No detection-stage confidence is fabricated: require consistent actual
    recognizer scores on two contrasting views of the same pixels."""
    if source is None:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        import fitz
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.50*pg.rect.get_area() for q in pg.get_image_info()):return []
    elif ext not in ('.tif','.tiff'):return []
    lines,_,_=merge_passes(passes,im.size)
    rois=missing_axis_rois(im,lines)
    out=[]
    for i,r in enumerate(rois,1):
        x,y,X,Y=r['bbox'];crop=im.crop((x,y,X,Y))
        options=[]
        # Two orientations if vertical; position and original pixel box stay
        # fixed. Contrast and mild threshold provide two OCR observations.
        for angle in ((90,270) if r['vertical'] else (0,)):
            tile=crop if not angle else crop.transpose(Image.Transpose.ROTATE_90 if angle==90 else Image.Transpose.ROTATE_270)
            sc=max(2,min(5,round(48/max(1,tile.height))))
            tile=ImageOps.autocontrast(tile.convert('L')).resize((tile.width*sc,tile.height*sc),Image.Resampling.LANCZOS)
            votes=[]
            for variant in (0,1,2):
                from PIL import ImageEnhance,ImageFilter
                view=tile if not variant else ImageEnhance.Contrast(tile).enhance(1.12) if variant==1 else tile.filter(ImageFilter.UnsharpMask(radius=1,percent=60,threshold=1))
                view=ImageOps.expand(view,border=max(8,round(view.height*.20)),fill=255).convert('RGB')
                raw,_=engine(view,use_det=False,use_cls=False,use_rec=True)
                if not raw or len(raw)!=1:continue
                rec=raw[0]
                try:
                    # RapidOCR recognition-only returns (text, score).
                    txt,confidence=rec[-2],float(rec[-1])
                except (ValueError,TypeError,IndexError):continue
                t=_dimension_text_key(str(txt))
                if confidence>=.88 and re.fullmatch(r'\d{1,4}(?:[.]\d{1,4})?',t):votes.append((t,confidence))
            if len(votes)>=2 and len({q[0] for q in votes})==1 and max(q[1] for q in votes)>=.94:
                options.append(votes)
        if not options or len({v[0][0] for v in options})!=1:continue
        votes=sorted(options[0],key=lambda q:-q[1])[:2];pts=[[x,y],[X,y],[X,Y],[x,Y]]
        for j,(txt,score) in enumerate(votes):
            out.append((f'axis_guided_{i:02d}_{j}',[[pts,txt,score]]))
    if rois:print(f'双箭头空白标注复读：{len(rois)} 个区域，确认 {len(out)//2} 个文字',flush=True)
    return out


def native_scan_image(im, source, page, *, max_pixels=28000000):
    """Recover detail discarded by display-DPI rendering. Never change the
    original page coordinate system; only return a supplemental OCR raster."""
    if source is None or Path(source).suffix.lower()!='.pdf':return None
    import fitz
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        images=pg.get_image_info()
        if not images:return None
        q=max(images,key=lambda q:fitz.Rect(q['bbox']).get_area())
        r=fitz.Rect(q['bbox'])
        if r.is_empty or r.get_area()<.65*pg.rect.get_area():return None
        # Image may be rotated inside the PDF. Compare sorted axes and use
        # the conservative smaller ratio so interpolation is not mistaken
        # for native detail.
        xy=sorted([r.width*im.width/pg.rect.width,r.height*im.height/pg.rect.height])
        pixels=sorted([q['width'],q['height']])
        ratio=min(pixels[0]/xy[0],pixels[1]/xy[1],3.0,(max_pixels/(im.width*im.height))**.5)
        if ratio<1.25:return None
        # Full render preserves annotations, rotation and clipping. Map with
        # actual resulting dimensions (including PDF integer rounding).
        pix=pg.get_pixmap(matrix=fitz.Matrix(im.width/pg.rect.width*ratio,im.height/pg.rect.height*ratio),colorspace=fitz.csRGB,alpha=False)
        return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)


def native_scan_passes(im, engine, source, page):
    """Native-pixel tiles, two orientations, bounded calls and original-page
    coordinate remapping. These passes do not individually change primaries."""
    hi=native_scan_image(im,source,page)
    if hi is None:return []
    sx=im.width/hi.width;sy=im.height/hi.height
    out=[]
    for i,box in enumerate(tile_boxes(hi.size,tile=2304,overlap=400,max_tiles=12),1):
        crop=hi.crop(box)
        for ang in (0,90):
            view=crop if not ang else crop.transpose(Image.Transpose.ROTATE_90)
            raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
            keep=[]
            for row in remap_rows(raw,box,ang):
                try:
                    pts,txt,score=row;xs,ys=zip(*pts)
                    if float(score)<.70:continue
                    if ((box[0]>0 and min(xs)<=box[0]+10) or (box[1]>0 and min(ys)<=box[1]+10) or (box[2]<hi.width and max(xs)>=box[2]-10) or (box[3]<hi.height and max(ys)>=box[3]-10)):continue
                    keep.append([[[x*sx,y*sy] for x,y in pts],txt,score])
                except (ValueError,TypeError,IndexError):continue
            out.append((f'native_scan_{i:02d}_{ang}',keep))
    print(f'原始扫描像素OCR：{hi.width}×{hi.height}，{len(out)} 次分块',flush=True)
    return out


def _dimension_text_key(txt):
    t=compact(txt).replace('⌀','ø').replace('φ','ø').replace('−','-').replace('–','-').replace('×','x').replace('º','°').replace('（','(').replace('）',')')
    return t


def _complete_dimension(t):
    # Bare numbers are kept as evidence but not new primary rows here;
    # notes and marker IDs often have the same spelling.
    n=r'\d+(?:[.]\d+)?'
    nominal=r'(?:[rø])?'+n
    qty=r'(?:[1-9]\d?x)?'
    if re.fullmatch(r'\d{2,4}[-./]\d{1,2}[-./]\d{1,4}',t):return False
    patterns=[
        qty+r'[rø]'+n+r'(?:max\.?|min\.?)?',
        qty+nominal+r'±'+n+r'°?',
        qty+nominal+r'°',
        qty+nominal+r'(?:max\.?|min\.?)',
        qty+nominal+r'x'+n+r'°',
        qty+nominal+r'[+-]'+n+r'/[+-]'+n,
        r'\((?:ø)?'+n+r'\)',
        r'rz'+n,
    ]
    return any(re.fullmatch(p,t) for p in patterns)


def _native_richer(old,new):
    a,b=_dimension_text_key(old),_dimension_text_key(new)
    if not _complete_dimension(b):return False
    # Do not replace a valid, contradictory value even if the native score
    # is higher. Only explicit extension of an incomplete reading or a
    # symbol recovered around the exact same nominal numeric string.
    if _complete_dimension(a):return False
    return bool(a and (b==a+'°' or b in ('r'+a,'ø'+a,'('+a+')','(ø'+a+')') or (a.endswith('.') and b.startswith(a)) or (re.fullmatch(r'\d+(?:\.\d+)?',a) and re.fullmatch(re.escape(a)+r'±\d+(?:\.\d+)?',b))))


def merge_native_evidence(lines,passes,size,review_score):
    """Require distinct native OCR observations before accepting a new text
    row; existing values are not blindly overwritten."""
    native=[];bad=[];stats=[]
    for name,raw in passes:
        rs,reject=normalize_rows(raw,size,review_score)
        bad.extend(dict(r,ocr_pass=name) for r in reject)
        stat=dict(pass_id=name,valid=len(rs),rejected=len(reject),added=0,matched=0,replaced=0,conflicts=0)
        stats.append(stat)
        for r in rs:
            r['ocr_pass']=name
            if r['confidence']>=.80:native.append(r)
    # Spatially local indexing keeps the native stage near-linear in the
    # number of OCR rows instead of repeatedly comparing entire pages.
    from collections import defaultdict
    cells=defaultdict(list);step=max(80,min(size)//24)
    def key(b):return (int((b[0]+b[2])/2//step),int((b[1]+b[3])/2//step))
    def nearby(b):
        x,y=key(b)
        for i in range(x-2,x+3):
            for j in range(y-2,y+3):yield from cells[i,j]
    for r in native:cells[key(r['bbox_px'])].append(r)
    seen=set();added=matched=replaced=conflicts=0
    for r in sorted(native,key=lambda x:-x['confidence']):
        if id(r) in seen:continue
        b=r['bbox_px'];t=_dimension_text_key(r['text'])
        neighbors=[q for q in nearby(b) if _same_location(b,q['bbox_px'])]
        agree=[q for q in neighbors if _dimension_text_key(q['text'])==t]
        seen.update(id(q) for q in agree)
        repeated=len({q['ocr_pass'] for q in agree if q['confidence']>=.85})>=2 and r['confidence']>=.93
        contradict=any(_complete_dimension(_dimension_text_key(q['text'])) and _dimension_text_key(q['text'])!=t and q['confidence']>=.93 for q in neighbors)
        matches=[(_overlap(b,o['bbox_px'])[1],i,o) for i,o in enumerate(lines) if _same_location(b,o['bbox_px'])]
        if matches:
            _,idx,old=max(matches,key=lambda v:v[0])
            for q in agree[:4]:_record(old,q,'native_pixel_observation')
            matched+=1
            if repeated and not contradict and _native_richer(old['text'],r['text']):
                r['ocr_alternatives']=list(old.get('ocr_alternatives',[]));_record(r,old,'native_pixel_complete_symbol')
                r['needs_review']=True;lines[idx]=r;replaced+=1
            elif _dimension_text_key(old['text'])!=t and _complete_dimension(t):conflicts+=1
            continue
        if not repeated or contradict or not _complete_dimension(t):continue
        # Suppress split fragments inside an already recorded larger label,
        # or duplicated text spanning an existing annotation.
        if any(_overlap(b,o['bbox_px'])[1]>.20 or _overlap(b,o['bbox_px'])[0]>.60 for o in lines):continue
        r['needs_review']=True
        for q in agree:
            if q is not r:_record(r,q,'native_pixel_agreement')
        lines.append(r);added+=1
    stats.append(dict(pass_id='native_evidence_merge',valid=len(native),rejected=0,added=added,matched=matched,replaced=replaced,conflicts=conflicts))
    return bad,stats


def recognize_passes(im, engine, *, enhance=True, source=None, page=1, viewport=None):
    """Baseline + native-resolution overlapping tiles in two orientations.
    Fail loudly if a supplemental OCR call fails: never label a partial pass complete.
    """
    whole=(0,0,*im.size)
    raw,_=engine(im,use_det=True,use_cls=True,use_rec=True)
    passes=[('whole_0',raw)]
    if not enhance: return passes
    for i,box in enumerate(tile_boxes(im.size),1):
        tile=im.crop(box)
        for angle in (0,90):
            if angle==0 and box==whole: continue
            view=tile if angle==0 else tile.transpose(Image.Transpose.ROTATE_90)
            raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
            # Discard observations cut by internal tile boundaries. Overlap lets
            # the neighboring tile see the complete label. Keep page-edge labels.
            mapped=remap_rows(raw,box,angle); keep=[]
            for row in mapped:
                try:
                    pts=row[0]; xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
                    if ((box[0]>0 and min(xs)<=box[0]+8) or
                        (box[1]>0 and min(ys)<=box[1]+8) or
                        (box[2]<im.width and max(xs)>=box[2]-8) or
                        (box[3]<im.height and max(ys)>=box[3]-8)): continue
                except (TypeError,ValueError,IndexError): pass
                keep.append(row)
            passes.append((f'tile{i:02d}_{angle}',keep))
    # High-resolution local reread for small rotated labels. This is still
    # pure local OCR; it uses the same RapidOCR engine and records its own pass.
    zone=worksheet_graphic_zone(passes,im.size)
    roi_list=candidate_roi_boxes([batch for _,batch in passes],im.size,zone=zone)
    for i,box in enumerate(roi_list,1):
        crop=im.crop(tuple(box))
        scale=2.0
        enlarged=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),
                             Image.Resampling.LANCZOS)
        view=enlarged.transpose(Image.Transpose.ROTATE_270)
        raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
        mapped=remap_scaled_rows(raw,box,scale,rotation=270)
        passes.append((f'roi{i:02d}_270',mapped))
    if zone:
        passes.extend(worksheet_angle_passes(im,engine,zone,source,page,viewport=viewport))
    else:
        try:
            passes.extend(scan_local_rereads(im,engine,passes,source,page))
        except Exception as exc:
            print('局部OCR补充未执行，保留原始识别:',str(exc),flush=True)
        # Full native scan remains available for isolated future research.
        # Never mix it into the established OCR observations by default:
        # conflicting datum letters and numeric fragments can invalidate
        # strong, previously correct feature-control frames.
    if not zone:
        try:passes.extend(axis_guided_passes(im,engine,passes,source,page))
        except Exception as exc:print('双箭头补充OCR未执行:',str(exc),flush=True)
    return passes


def save_results(image, source, raw, seconds, *, engine_version, min_score, review_score, output=OUTPUT, merged=None, axis_evidence=None):
    if merged is None:
        lines,rejected=normalize_rows(raw,image.size,review_score); stats=[]
    else:
        lines,rejected,stats=merged
    folder = output / (source.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:6])
    folder.mkdir(parents=True, exist_ok=False)
    image.save(folder/'page.png')
    annotated=image.copy()
    draw=ImageDraw.Draw(annotated)
    width=max(1,round(max(image.size)/1600))
    for line in lines:
        pts=[tuple(p) for p in line['polygon_px']]
        color='#e49b15' if line['needs_review'] else '#16a34a'
        draw.line(pts+[pts[0]],fill=color,width=width)
    annotated.save(folder/'ocr_bbox.png')
    data=dict(source='ocr', engine='rapidocr_onnxruntime', engine_version=engine_version,
              module_version=VERSION, image_name=source.name, image_size_px=list(image.size),
              pixel_origin=[0,0], coordinate_system='top-left pixels of saved page.png; x right, y down',
              line_count=len(lines), review_count=sum(x['needs_review'] for x in lines),
              rejected_count=len(rejected), min_score=min_score, review_score=review_score,
              elapsed_seconds=round(seconds,3), lines=lines, rejected=rejected,
              pass_count=len(stats), pass_stats=stats, axis_guided_evidence=axis_evidence or [])
    (folder/'ocr_result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (folder/'ocr_result.txt').write_text(''.join(f'{x["text"]}\n' for x in lines),encoding='utf-8')
    return folder,data


class ProfiledEngine:
    """Only memoize byte-identical small crops within a single OCR page.
    Keep all original pass results; no cross-page cache or threshold change."""
    def __init__(self,engine):
        from collections import OrderedDict
        self.engine=engine;self.memo=OrderedDict();self.calls=[]
    def __call__(self,im,**kwargs):
        import hashlib,copy
        started=time.perf_counter();key=None;hit=False
        if isinstance(im,Image.Image) and im.width*im.height<=1000000:
            key=(im.mode,im.size,tuple(sorted(kwargs.items())),hashlib.sha256(im.tobytes()).digest())
        if key is not None and key in self.memo:
            hit=True;self.memo.move_to_end(key);out=copy.deepcopy(self.memo[key])
        else:
            out=self.engine(im,**kwargs)
            # Avoid retaining large full-page responses or stateful objects.
            if key is not None and len(str(out))<=150000:
                self.memo[key]=copy.deepcopy(out)
                if len(self.memo)>24:self.memo.popitem(last=False)
        self.calls.append({'sequence':len(self.calls)+1,'seconds':round(time.perf_counter()-started,4),
                           'image_size_px':list(im.size) if isinstance(im,Image.Image) else None,
                           'detect':kwargs.get('use_det'),'recognize':kwargs.get('use_rec'),'memo_hit':hit})
        return out

def selection_ocr_box(polygon, size):
    """Padded original-coordinate ROI; final polygon membership remains independent."""
    w,h=size
    pad=max(96,min(320,round(.08*min(w,h))))
    xs,ys=zip(*polygon)
    return (max(0,math.floor(min(xs))-pad),max(0,math.floor(min(ys))-pad),
            min(w,math.ceil(max(xs))+pad),min(h,math.ceil(max(ys))+pad))


def translate_ocr_evidence(value, dx, dy):
    """Translate primary boxes, alternatives, and arrow-guided evidence, never IDs."""
    if isinstance(value,list):
        return [translate_ocr_evidence(v,dx,dy) for v in value]
    if not isinstance(value,dict):
        return value
    out={}
    for k,v in value.items():
        if k=='bbox_px' and isinstance(v,(list,tuple)) and len(v)==4:
            out[k]=[round(float(x)+(dx if i%2==0 else dy),3) for i,x in enumerate(v)]
        elif k=='polygon_px' and isinstance(v,(list,tuple)):
            out[k]=[[round(float(x)+dx,3),round(float(y)+dy,3)] for x,y in v]
        else:
            out[k]=translate_ocr_evidence(v,dx,dy)
    return out


def recognize_image(path, *, min_score=0.3, review_score=0.8, output=OUTPUT, enhance=True, source=None, page=1, roi_box=None):
    from rapidocr_onnxruntime import RapidOCR
    im=load_image(path)
    original=im
    scope=None
    if roi_box is not None:
        x,y,X,Y=map(int,roi_box)
        if not (0<=x<X<=im.width and 0<=y<Y<=im.height):
            raise ValueError('OCR选区超出原页')
        if (x,y,X,Y)!=(0,0,*im.size):
            im=im.crop((x,y,X,Y))
            scope={'kind':'padded_selection','bbox_px':[x,y,X,Y],
                   'input_size_px':list(im.size),'original_size_px':list(original.size),
                   'area_fraction':round(im.width*im.height/(original.width*original.height),6)}
    # Avoid aggressive whole-sheet downscaling for CAD; use cropped input on low-RAM systems.
    start=time.perf_counter()
    engine=RapidOCR(text_score=min_score, max_side_len=3000,
                    det_limit_side_len=736, det_limit_type='min',
                    width_height_ratio=-1, min_height=1,
                    det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False,
                    intra_op_num_threads=4, inter_op_num_threads=1)
    engine=ProfiledEngine(engine)
    passes=recognize_passes(im,engine,enhance=enhance,source=source,page=page,viewport=scope)
    merge_started=time.perf_counter()
    # Additional arrow evidence is a separate stream, never a primary
    # OCR row fed into region/fusion/numbering/legacy semantic rules.
    base=[(n,r) for n,r in passes if not n.startswith('axis_guided_')]
    extra=[(n,r) for n,r in passes if n.startswith('axis_guided_')]
    merged=merge_passes(base,im.size,review_score)
    axis_evidence,_,extra_stats=merge_passes(extra,im.size,review_score)
    merged[2].extend(extra_stats)
    if scope:
        x,y=scope['bbox_px'][:2]
        merged=(translate_ocr_evidence(merged[0],x,y),
                translate_ocr_evidence(merged[1],x,y),merged[2])
        axis_evidence=translate_ocr_evidence(axis_evidence,x,y)
    folder,data=save_results(original,path,None,time.perf_counter()-start,
                        engine_version=version('rapidocr-onnxruntime'), min_score=min_score,
                        review_score=review_score,output=output,merged=merged,axis_evidence=axis_evidence)
    if scope:
        im.save(folder/'roi_input.png')
        data['ocr_scope']=scope
        data['rejected_raw_coordinate_system']='raw_repr uses ROI-local pixels'
    data['call_profile']={'calls':len(engine.calls),'memo_hits':sum(c['memo_hit'] for c in engine.calls),'engine_seconds':round(sum(c['seconds'] for c in engine.calls),3),'merge_and_write_seconds':round(time.perf_counter()-merge_started,3),'details':engine.calls}
    (folder/'ocr_result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return folder,data








# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 deep_scan.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_deep_scan():
    """Optional supplementary crop OCR. Original OCR is never replaced.
New observations must still pass the dimension-arrow/annotation evidence gate.
"""
    import math, re, json, traceback
    from pathlib import Path
    from PIL import Image, ImageOps
    from numbering import _section_numbered_finish; compact = _section_numbered_finish().compact; box = _section_numbered_finish().box; overlap = _section_numbered_finish().overlap

    N=r'\d+(?:\.\d+)?'
    def eligible(s):
        s=compact(s)
        return bool(re.fullmatch(r'(?:'+N+r'±'+N+r'|\('+N+r'(?:-'+N+r')?\)|[LM]\d?|'+N+r')',s))

    def remap(poly, x, y, w, scale, angle):
        # PIL ROTATE_90 is counterclockwise; invert it before translating.
        return [[x+(w-b if angle==90 else a)/scale,
                 y+(a if angle==90 else b)/scale] for a,b in poly]

    def scan(image, zone, raw, root, source=None, page_number=1, engine=None):
        report={'enabled':True,'passes':0,'accepted':0,'observations':[],'errors':[]}
        root=Path(root); dest=root/'ocr'/'c1230_deep_scan.json'
        dest.parent.mkdir(parents=True,exist_ok=True)
        try:
            x,y,X,Y=map(round,zone);x=max(0,x);y=max(0,y);X=min(image.width,X);Y=min(image.height,Y)
            if X-x<20 or Y-y<20:raise ValueError('局部识别范围无效')
            if engine is None:
                from rapidocr_onnxruntime import RapidOCR
                engine=RapidOCR(text_score=.50,max_side_len=2600,det_limit_side_len=960,det_limit_type='min',width_height_ratio=-1,min_height=1,det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,intra_op_num_threads=2,inter_op_num_threads=1)
            # Bounded overlapping tiles. Use native PDF re-rendering when possible.
            def starts(a,b,span):
                if b-a<=span:return [a]
                n=math.ceil((b-a-span)/max(1,span-160))+1
                return sorted(set(round(a+(b-a-span)*i/(n-1)) for i in range(n)))
            span=1450
            while len(starts(x,X,span))*len(starts(y,Y,span))>6:span+=200
            doc=None;pdfpage=None
            try:
                if source and Path(source).suffix.lower()=='.pdf':
                    import fitz
                    doc=fitz.open(source);pdfpage=doc[page_number-1]
                    if pdfpage.rotation:pdfpage=None
                for a in starts(x,X,span):
                    for b in starts(y,Y,span):
                        c,d=min(X,a+span),min(Y,b+span);scale=min(1.8,2500/max(c-a,d-b))
                        if pdfpage is not None:
                            sx=image.width/pdfpage.rect.width;sy=image.height/pdfpage.rect.height
                            pix=pdfpage.get_pixmap(matrix=fitz.Matrix(sx*scale,sy*scale),clip=fitz.Rect(a/sx,b/sy,c/sx,d/sy),alpha=False)
                            tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                            ox,oy=pix.x/scale,pix.y/scale
                        else:
                            tile=image.crop((a,b,c,d)).resize((round((c-a)*scale),round((d-b)*scale)),Image.Resampling.LANCZOS);ox,oy=a,b
                        tile=ImageOps.autocontrast(tile.convert('L'),cutoff=0).convert('RGB')
                        for angle in (0,90):
                            view=tile if angle==0 else tile.transpose(Image.Transpose.ROTATE_90)
                            report['passes']+=1
                            try: rows,_=engine(view,use_det=True,use_cls=True,use_rec=True)
                            except Exception as exc:
                                report['errors'].append(type(exc).__name__+': '+str(exc));continue
                            for row in rows if rows is not None else []:
                                try:
                                    poly,txt,conf=row;conf=float(conf)
                                    if conf<.92 or not eligible(txt) or len(poly)!=4:continue
                                    p=remap(poly,ox,oy,tile.width,scale,angle);xs,ys=zip(*p);bb=[min(xs),min(ys),max(xs),max(ys)]
                                    if bb[0]<a+3 or bb[1]<b+3 or bb[2]>c-3 or bb[3]>d-3:continue
                                    if bb[2]<=bb[0] or bb[3]<=bb[1]:continue
                                    r={'text':txt,'confidence':conf,'bbox_px':bb,'polygon_px':p,'origin':'ocr','line_id':'C1230-D'+str(len(report['observations'])+1),'needs_review':True,'source_pass':angle}
                                    # Never overwrite a different high-confidence old reading. Preserve conflicts in the audit.
                                    old=[l for l in raw+report['observations'] if box(l) and overlap(bb,box(l))>.60]
                                    if any(compact(l.get('text',''))==compact(txt) for l in old):continue
                                    if any(eligible(l.get('text','')) and float(l.get('confidence') or (1 if l.get('origin')=='pdf' else 0))>=.92 for l in old):continue
                                    report['observations'].append(r)
                                except (ValueError,TypeError,IndexError,ArithmeticError):continue
            finally:
                if doc is not None:doc.close()
            report['accepted']=len(report['observations'])
        except Exception:
            report['errors'].append(traceback.format_exc())
        dest.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        return report['observations'],report
    return _MergedNamespace(**locals())
