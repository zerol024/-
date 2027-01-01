# -*- coding: utf-8 -*-
"""Final evidence-only bubble association. No reference file or dimension inference."""
import math,re,time
from collections import Counter
import numpy as np
from PIL import Image,ImageOps,ImageFilter

def box(x):
    b=x.get('bbox_px')
    return list(map(float,b)) if isinstance(b,(list,tuple)) and len(b)==4 and b[2]>b[0] and b[3]>b[1] else None

def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def size(b):return min(b[2]-b[0],b[3]-b[1])
def gap(a,b):return math.hypot(max(a[0]-b[2],b[0]-a[2],0),max(a[1]-b[3],b[1]-a[3],0))
def iou(a,b):
    q=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return q/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-q)
def num(x):
    s=str(x or '').strip()
    return str(int(s)) if re.fullmatch(r'[0-9]{1,4}',s) and int(s)>0 else None

def _red(a):
    r,g,b=np.moveaxis(a,-1,0)
    return (r.astype('int16')-g>35)&(r.astype('int16')-b>35)&(r>100)

def _red_rings(image):
    # Avoid a full-page mask on monochrome or non-red pages. scipy is already
    # used by the existing raster recovery modules.
    from scipy import ndimage as ndi
    a=np.asarray(image if image.mode=='RGB' else image.convert('RGB'))
    if np.count_nonzero(_red(a[::4,::4]))<10:return []
    stride=max(1,math.ceil(max(image.size)/5000))
    if stride>1:a=a[::stride,::stride]
    mask=_red(a)
    lab,n=ndi.label(mask,structure=np.ones((3,3),bool))
    candidates=[]
    for i,s in enumerate(ndi.find_objects(lab),1):
        if s is None:continue
        y,x=s;w=x.stop-x.start;h=y.stop-y.start
        if not (13<=min(w,h)<=min(200/stride,min(image.size)*.055/stride) and .72<w/h<1.39):continue
        m=lab[s]==i;filled=ndi.binary_fill_holes(m)
        if not (.50<filled.sum()/(w*h)<.94 and .045<m.sum()/(w*h)<.60):continue
        yy,xx=np.indices((h,w));rr=((xx-(w-1)/2)/(w*.5))**2+((yy-(h-1)/2)/(h*.5))**2
        if (m&(rr>.63)).sum()<.52*m.sum():continue
        # Require ink in every quadrant of the outer ring.
        if any((m&(rr>.63)&q).sum()<3 for q in [(xx<w/2)&(yy<h/2),(xx>=w/2)&(yy<h/2),(xx<w/2)&(yy>=h/2),(xx>=w/2)&(yy>=h/2)]):continue
        candidates.append({'bbox_px':[x.start*stride,y.start*stride,x.stop*stride,y.stop*stride],'color':'red'})
    # Isolated graphics/letters are not a family of inspection markers.
    return [m for m in candidates if sum(.73<size(q['bbox_px'])/size(m['bbox_px'])<1.37 for q in candidates)>=3]

def _crop(image,m):
    x,y,X,Y=map(round,m['bbox_px']);a=np.asarray(image.crop((x,y,X,Y)).convert('RGB'));h,w=a.shape[:2]
    if min(h,w)<10:return None
    yy,xx=np.indices((h,w));inner=((xx-(w-1)/2)/(w*.41))**2+((yy-(h-1)/2)/(h*.41))**2<1
    ink=(_red(a) if m['color']=='red' else a.max(2)<160)&inner
    ys,xs=np.where(ink)
    if len(xs)<5:return None
    return Image.fromarray((~ink).astype('uint8')*255).crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))

def _read_lines(m,lines):
    b=m['bbox_px'];h=size(b);x,y=center(b);votes={}
    for l in lines:
        q=box(l);n=num(l.get('text'))
        if not q or n is None:continue
        a,c=center(q)
        if not(abs(a-x)<.32*(b[2]-b[0]) and abs(c-y)<.32*(b[3]-b[1]) and size(q)<.90*h and max(q[2]-q[0],q[3]-q[1])<1.05*max(b[2]-b[0],b[3]-b[1])):continue
        try:conf=float(l.get('confidence',1) or 0)
        except (TypeError,ValueError):continue
        if conf>=.88: votes[n]=max(votes.get(n,0),conf)
    return next(iter(votes)) if len(votes)==1 else None

def _reader():
    from rapidocr_onnxruntime import RapidOCR
    engine=RapidOCR(text_score=.5,width_height_ratio=-1,min_height=1,det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,intra_op_num_threads=2,inter_op_num_threads=1)
    def read(im):
        raw,_=engine(im.convert('RGB'),use_det=False,use_cls=False,use_rec=True)
        return (str(raw[0][-2]),float(raw[0][-1])) if raw and len(raw)==1 else None
    return read

def _prep(im,angle):
    im=im.rotate(angle,expand=True)
    factor=max(2,round(48/max(1,im.height)))
    return ImageOps.expand(im.resize((im.width*factor,im.height*factor),Image.Resampling.LANCZOS),border=10,fill=255)

def page_number_start(page,page_count,base,explicit_start=None,items_count=0):
    """Single-page preview starts after original numbers; no thousand slots.
    Batch reconciles all completed pages once, without rerunning recognition.
    """
    return max(1,int(base or 1))


def _prep_alt(im,angle):
    # A second representation of the same isolated ink, not new evidence
    # from a neighbouring label. Preserve stroke aspect and use more margin.
    from scipy import ndimage as ndi
    im=im.rotate(angle,expand=True)
    ink=np.asarray(im)<128
    lab,n=ndi.label(ink,structure=np.ones((3,3),bool))
    areas=np.bincount(lab.ravel());keep=areas>=max(2,round(ink.sum()*.035));keep[0]=False
    if keep.any():
        clean=keep[lab];ys,xs=np.where(clean)
        im=Image.fromarray((~clean).astype('uint8')*255).crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
    factor=64/max(1,im.height)
    return ImageOps.expand(im.resize((max(1,round(im.width*factor)),64),Image.Resampling.NEAREST),border=18,fill=255)

def strip_roughness_ledge(im):
    """Remove a long upper surface-symbol shelf before text rereading.
    Only used to generate a review candidate, not to alter existing dimensions.
    """
    ink=np.asarray(im.convert('L'))<150;h,w=ink.shape
    line=[i for i in range(round(h*.12),round(h*.42)) if ink[i].sum()>.55*w]
    if not line:return im
    r=max(line,key=lambda i:ink[i].sum());xs=np.flatnonzero(ink[r]);bottom=max(line)+2
    if len(xs)<10 or h-bottom<15:return im
    return ImageOps.expand(im.crop((max(0,int(xs[0])-1),bottom,min(w,int(xs[-1])+4),h)),border=12,fill=255)

def read_marker_alt(im,angles,call):
    """Independent two-render read, with orientation disagreement rejected."""
    votes=[]
    for angle in angles:
        p=_prep_alt(im,angle)
        x=call(p)
        if not x or x[1]<.90:continue
        q=call(ImageOps.expand(p,border=9,fill=255))
        if q and q[0]==x[0] and q[1]>=.90:
            votes.append((x[0],min(x[1],q[1]),angle))
    if not votes or len({v[0] for v in votes})!=1:return None
    return max(votes,key=lambda v:v[1])

def _ink_shape(im,wh=(32,48)):
    a=np.asarray(im.convert('L'))<145
    y,x=np.where(a)
    if len(x)<8:return None
    b=a[y.min():y.max()+1,x.min():x.max()+1]
    return np.asarray(Image.fromarray(b.astype('uint8')*255).resize(wh,Image.Resampling.BILINEAR))>128

def _shape_score(a,b):
    if a is None or b is None:return 0.
    return max(float((a&np.roll(np.roll(b,x,1),y,0)).sum()/max(1,(a|np.roll(np.roll(b,x,1),y,0)).sum())) for x in (-1,0,1) for y in (-1,0,1))

def axis_marker_owner(m,r,pending):
    if m.get('color')!='black' or r not in pending:return False
    a=((r.get('evidence') or {}).get('raster_axis_finish') or {}).get('dimension_baseline')
    if not isinstance(a,(list,tuple)) or len(a)!=4:return False
    x,y=center(m['bbox_px']);h=size(m['bbox_px']);x0,y0,x1,y1=a
    if abs(x1-x0)<.12*max(1,abs(y1-y0)):
        return abs(x-x0)<.45*h and min(abs(y-y0),abs(y-y1))<2*h and (y<min(y0,y1) or y>max(y0,y1))
    if abs(y1-y0)<.12*max(1,abs(x1-x0)):
        return abs(y-y0)<.45*h and min(abs(x-x0),abs(x-x1))<2*h and (x<min(x0,x1) or x>max(x0,x1))
    return False

def read_black_axis_marker(image,marker,markers):
    """A font must correctly identify independently read same-page glyphs
    before it can suggest a new single digit. No sequence inference."""
    import os
    from PIL import ImageFont,ImageDraw
    path=os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts')
    fonts=['DejaVuSans.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
           *[os.path.join(path,x) for x in ('arial.ttf','segoeui.ttf','tahoma.ttf','calibri.ttf','verdana.ttf')]]
    known={}
    for m in markers:
        n=m.get('number')
        if not n or len(n)!=1 or m.get('color')!='black' or m.get('conflict') or n in known:continue
        if not .73<size(m['bbox_px'])/size(marker['bbox_px'])<1.37:continue
        im=_crop(image,m)
        if im is not None:known[n]=im
    if len(known)<5:return None
    source=_crop(image,marker)
    if source is None:return None
    accepted=[]
    for name in fonts:
        try:font=ImageFont.truetype(name,100)
        except OSError:continue
        templates={}
        for n in '0123456789':
            a=Image.new('L',(160,160),255);ImageDraw.Draw(a).text((10,0),n,font=font,fill=0);templates[n]=_ink_shape(a)
        def scores(im,angle):
            a=_ink_shape(im.rotate(angle,expand=True))
            return sorted([(_shape_score(a,b),n) for n,b in templates.items()],reverse=True)
        for angle in (0,90,180,270):
            ranks=[(n,scores(im,angle)) for n,im in known.items()]
            good=[r[0][0] for n,r in ranks if r[0][1]==n and r[0][0]-r[1][0]>=.07]
            if len(good)<5 or len(good)<len(known)-1 or float(np.median(good))<.74:continue
            r=scores(source,angle)
            if r[0][0]>=.78 and r[0][0]-r[1][0]>=.13 and r[0][1]!='0':
                accepted.append({'digit':r[0][1],'shape_score':round(r[0][0],4),'margin':round(r[0][0]-r[1][0],4),'calibration':len(good),'rotation':angle})
    if not accepted or len({v['digit'] for v in accepted})!=1:return None
    return max(accepted,key=lambda v:v['shape_score'])

def _rough_text_crop(image,b,angle):
    x,y,X,Y=map(round,b);pad=max(2,round(size(b)*.12))
    patch=image.crop((max(0,x-pad),max(0,y-pad),min(image.width,X+pad),min(image.height,Y+pad))).convert('L').rotate(angle,expand=True)
    a=ImageOps.expand(patch.resize((max(1,round(patch.width*48/max(1,patch.height))),48),Image.Resampling.LANCZOS),border=8,fill=255)
    out=strip_roughness_ledge(a)
    return out if out is not a else None

def _rough_glyphs(im):
    from scipy import ndimage as ndi
    if im is None:return []
    a=np.asarray(im)<145;lab,n=ndi.label(a,np.ones((3,3),bool))
    areas=np.bincount(lab.ravel());keep=areas>=max(4,round(a.sum()*.018));keep[0]=False;a=keep[lab]
    lab,n=ndi.label(a.any(0))
    glyphs=[]
    for i in range(1,n+1):
        b=a[:,lab==i]
        c=_ink_shape(Image.fromarray((~b).astype('uint8')*255),(24,40))
        if c is None:return []
        glyphs.append(c)
    return glyphs

def _parenthesis_pair(image,b,angle):
    """Check two tall curved bracket strokes flanking a roughness legend."""
    from scipy import ndimage as ndi
    x,y,X,Y=map(round,b);pad=round(size(b)*2.2)
    l,t,R,B=max(0,x-pad),max(0,y-pad),min(image.width,X+pad),min(image.height,Y+pad)
    crop=image.crop((l,t,R,B)).rotate(angle,expand=True).convert('L');a=np.asarray(crop)<150
    if angle==270:tx0,tx1=B-Y,B-y;ty0,ty1=x-l,X-l
    elif angle==90:tx0,tx1=y-t,Y-t;ty0,ty1=R-X,R-x
    elif angle==0:tx0,tx1=x-l,X-l;ty0,ty1=y-t,Y-t
    else:tx0,tx1=R-X,R-x;ty0,ty1=B-Y,B-y
    h0=ty1-ty0;cy=(ty0+ty1)/2;left=[];right=[]
    lab,n=ndi.label(a,np.ones((3,3),bool))
    for i,sl in enumerate(ndi.find_objects(lab),1):
        if sl is None:continue
        ys,xs=sl;w=xs.stop-xs.start;h=ys.stop-ys.start
        if not (1.35*h0<=h<=3.5*h0 and .06<w/h<.47 and abs((ys.start+ys.stop)/2-cy)<.75*h0):continue
        comp=lab[sl]==i
        thirds=[np.where(comp[int(h*u):int(h*v)])[1] for u,v in [(0,.25),(.35,.65),(.75,1)]]
        if any(len(q)==0 for q in thirds):continue
        top,mid,bot=[float(np.mean(q)) for q in thirds]
        delta=(top+bot)/2-mid
        if xs.stop<tx0 and tx0-xs.stop<2*h0 and delta>=.13*w:left.append((h,ys.start))
        if xs.start>tx1 and xs.start-tx1<2*h0 and delta<=-.13*w:right.append((h,ys.start))
    return any(.75<h/k<1.33 and abs(y-z)<.35*h0 for h,y in left for k,z in right)

def roughness_legend_match(image,old_box,new_box,text):
    n=len(re.sub(r'\s+','',text))
    if not 3<=n<=8:return None
    for angle in ((90,270) if old_box[3]-old_box[1]>1.3*(old_box[2]-old_box[0]) else (0,180)):
        if not _parenthesis_pair(image,old_box,angle):continue
        old=_rough_text_crop(image,old_box,angle);new=_rough_text_crop(image,new_box,angle)
        if old is None or new is None:continue
        aa,bb=_rough_glyphs(old),_rough_glyphs(new)
        if len(aa)!=n or len(bb)!=n:continue
        scores=[_shape_score(a,b) for a,b in zip(aa,bb)]
        if min(scores)>=.65 and float(np.mean(scores))>=.74:
            return {'glyph_scores':[round(x,4) for x in scores],'angle':angle,'legend_parentheses':True}
    return None

def relocate_unmatched_roughness(image,unmatched,markers,counts,allrows,pending,used,claimed):
    # A parenthesized legend may repeat the inspection callout. If the
    # independently read marker has an otherwise unassigned near-by text
    # fragment, all of its glyphs match the legend, and the legend is enclosed
    # by curved parentheses, relocate only that unnumbered legend-derived
    # row. Preserve the original pixels/evidence in the audit.
    relocations=[]
    for u in unmatched:
        m=next((q for q in markers if q.get('number')==u['number'] and q['bbox_px']==u['bbox_px']),None)
        if not m or m.get('method')!='独立环内数字局部复读' or (m.get('confidence') or 0)<.95 or counts[u['number']]!=1:continue
        possible=[]
        for frag in u['nearby_ocr'][:2]:
            b=frag['bbox_px']
            if frag['gap_in_marker_widths']>.9 or any(iou(b,box(r))>.20 for r in allrows):continue
            for r in pending:
                if r.get('source_number') or r.get('id') in claimed or r.get('human_confirmed') or r.get('inspection_confirmed') or r.get('manual_override'):continue
                p=r.get('parsed') or {}
                if p.get('type')!='表面粗糙度':continue
                text=str(p.get('value') or '')
                if not re.fullmatch(r'R[zaZA]\s*\d+(?:[.,]\d+)?',text):continue
                raw=str(p.get('raw_text') or '')
                if re.sub(r'\s+','',raw).upper()!=re.sub(r'\s+','',text).upper():continue
                if gap(box(r),b)<5*size(m['bbox_px']):continue
                ev=roughness_legend_match(image,box(r),b,text)
                if ev:possible.append((r,b,ev))
        if len(possible)!=1:continue
        r,b,ev=possible[0];n=u['number'];old=box(r)
        if n in used:continue
        used.add(n);claimed.add(r['id'])
        r.update(source_number=n,number=n,bbox_px=b,bbox_scope='whole_annotation')
        r.setdefault('evidence',{})['roughness_legend_relocation']={'previous_bbox_px':old,'new_bbox_px':b,'marker_bbox_px':m['bbox_px'],**ev}
        r['evidence']['numbering']={'number':n,'bbox_px':m['bbox_px'],'status':'proposed_link','number_status':'local_verified','method':'独立读号、括号说明与逐字字形互证'}
        r.setdefault('preview_warnings',[]).append('局部粗糙度与括号说明逐字互证，已更新定位；待人工复核')
        relocations.append({'id':r['id'],'number':n,'old_bbox_px':old,'new_bbox_px':b,**ev})
        u['relocated_id']=r['id']
    return relocations

def explicit_ring_owner(marker,rows,pending):
    """Use a recovered annotation's own stored ring rectangle, not a guessed nearest row."""
    b=marker.get('bbox_px')
    if not b or marker.get('method')!='独立环内数字局部复读' or (marker.get('confidence') or 0)<.88:
        return None
    owners=[]
    for r in rows:
        e=(r.get('evidence') or {}).get('native_small_radius_finish') or {}
        q=e.get('ring_bbox_px')
        if isinstance(q,(list,tuple)) and len(q)==4 and iou(b,q)>.75:
            owners.append(r)
    if len(owners)==1 and owners[0] in pending and not owners[0].get('source_number'):
        return owners[0]
    return None

def finish(data,image,geometry,numbering,lines=(),*,recognizer=None):
    """Only mutate number evidence/scope and description in a separate pass.
    Never modifies parsed measurement fields; an explicitly verified legend/callout relocation is separately audited."""
    rows=data.get('items',[]); used={num(r.get('source_number')) for r in rows if num(r.get('source_number'))}
    pending=[r for r in rows if not num(r.get('source_number')) and box(r) and not r.get('errors') and r.get('status') not in ('excluded','error')]
    audit={'colored_markers':0,'local_reads':0,'inherited':[],'released':[],'unresolved':[],'reserved':[]}
    if not pending:return audit
    links=numbering.get('original_links',[]); seeds=[m for m in links if box(m) and num(m.get('number'))]
    existing=[(r,box((r.get('evidence') or {}).get('numbering') or {})) for r in rows if num(r.get('source_number'))]
    markers=_red_rings(image);audit['colored_markers']=len(markers)
    # Monochrome contour candidates require a same-size family corroborated
    # by earlier numeric links; never scan arbitrary black circles as numbers.
    for g in geometry.get('markers',[]):
        b=box(g)
        if not b or g.get('kind') not in ('circle','double_circle','hexagon') or any(iou(b,m['bbox_px'])>.45 for m in markers):continue
        if sum(.73<size(s['bbox_px'])/size(b)<1.37 for s in seeds)<2:continue
        markers.append({'bbox_px':b,'color':'black'})
    # Preserve all existing numbered rows; record their contour identity.
    for m in markers:
        b=m['bbox_px'];known={num(s['number']) for s in seeds if iou(b,s['bbox_px'])>.42}
        known|={num(r['source_number']) for r,q in existing if q and iou(b,q)>.42}
        known.discard(None)
        text=_read_lines(m,lines)
        m['number']=next(iter(known)) if len(known)==1 else text if not known else None
        if text and m['number'] and text!=m['number']:m['conflict']=True
        m['method']='原轮廓数字/原文' if m['number'] else None
    # Infer rotation from several independently known marker glyphs. If
    # rotations disagree, a local read must be unambiguous by itself.
    duplicate_numbers=Counter(m.get('number') for m in markers if m.get('number'))
    todo=[m for m in markers if (not m.get('number') or duplicate_numbers[m.get('number')]>1) and not m.get('conflict') and min((gap(m['bbox_px'],box(r))/size(m['bbox_px']) for r in pending),default=99)<(7 if m['color']=='black' else 4)]
    todo=[m for m in todo if not any(q and iou(q,m['bbox_px'])>.55 and num(r.get('source_number'))==m.get('number') for r,q in existing)]
    if todo:
        if recognizer is None:
            try:recognizer=_reader()
            except (ImportError,RuntimeError):recognizer=None
        if recognizer:
            # Bounded to a single small local OCR bank per page.
            orientation={}; started=time.monotonic()
            def call(im):
                if audit['local_reads']>=120 or time.monotonic()-started>12:return None
                audit['local_reads']+=1
                try:
                    out=recognizer(im)
                    return (num(out[0]),float(out[1])) if out and num(out[0]) else None
                except Exception:return None
            for color in ('red','black'):
                vote=Counter()
                for m in [x for x in markers if x['color']==color and x.get('number') and duplicate_numbers[x['number']]==1 and not x.get('conflict')][:6]:
                    im=_crop(image,m)
                    if im is None:continue
                    hits=[]
                    for ang in (0,90,180,270):
                        x=call(_prep(im,ang))
                        if x and x[0]==m['number'] and x[1]>=.86:hits.append(ang)
                    if len(hits)==1:vote[hits[0]]+=1
                if vote and vote.most_common(1)[0][1]>=2 and (len(vote)==1 or vote.most_common(2)[0][1]>vote.most_common(2)[1][1]+1):orientation[color]=vote.most_common(1)[0][0]
            for m in todo:
                im=_crop(image,m)
                if im is None:continue
                opts=[]
                angles=(orientation[m['color']],) if m['color'] in orientation else (0,90,180,270)
                old=m.get('number')
                if old and duplicate_numbers[old]>1 and len(angles)==1:
                    alt=read_marker_alt(im,angles,call)
                    if alt and alt[1]>=.96 and alt[0]!=old and (alt[0].endswith(old) or alt[0].startswith(old)) and alt[0] not in used and alt[0] not in duplicate_numbers:
                        n,c,ang=alt
                        m.update(number=n,method='独立环内数字局部复读',confidence=c,rotation=ang,alternate_preprocess=True)
                        continue
                for ang in angles:
                    p=_prep(im,ang);x=call(p)
                    if x and x[1]>=.88:opts.append((x,ang,p))
                opts.sort(key=lambda q:-q[0][1])
                if not opts:
                    alt=read_marker_alt(im,angles,call)
                    if alt:
                        n,c,ang=alt
                        m.update(number=n,method='独立环内数字局部复读',confidence=c,rotation=ang,alternate_preprocess=True)
                    continue
                (n,c),ang,p=opts[0]
                if any(x[0]!=n and x[1]>=c-.10 for x,_,_ in opts[1:]):continue
                y=call(p.filter(ImageFilter.UnsharpMask(radius=1,percent=100,threshold=1)))
                if not y or y[0]!=n or y[1]<.88:
                    alt=read_marker_alt(im,angles,call)
                    if not alt or alt[0]!=n:continue
                    n,c,ang=alt
                    y=(n,c)
                m.update(number=n,method='独立环内数字局部复读',confidence=min(c,y[1]),rotation=ang)
            audit['local_read_seconds']=round(time.monotonic()-started,3)
    shape_candidates=[m for m in todo if m['color']=='black' and not m.get('number') and len([r for r in pending if axis_marker_owner(m,r,pending)])==1]
    if len(shape_candidates)==1:
        m=shape_candidates[0];r=read_black_axis_marker(image,m,markers)
        if r and r['digit'] not in used and not any(q.get('number')==r['digit'] for q in markers):
            m.update(number=r['digit'],method='同页校准字形复核',confidence=None,rotation=r['rotation'],shape_evidence=r)
    # Existing numbers may originate from markers that were not red/round.
    reserve={int(n) for v in numbering.get('reserved_numbers',[]) if (n:=num(v))}
    reserve.update(int(m['number']) for m in markers if m.get('number'))
    reserve.update(int(n) for n in used)
    audit['reserved']=sorted(reserve)
    audit['marker_reads']=[{k:m.get(k) for k in ('bbox_px','color','number','method','confidence','conflict','rotation','alternate_preprocess','shape_evidence')} for m in markers]
    counts=Counter(m.get('number') for m in markers if m.get('number'))
    gray=image.convert('L')
    def line_support(m,r):
        # Long distance allowed only along a real horizontal/vertical
        # dimension line. Sample a narrow strip between marker and text.
        a=m['bbox_px'];b=box(r);h=size(a);x,y=center(a);u,v=center(b)
        if m['color']!='black' or gap(a,b)>7*h:return False
        horizontal=(b[2]-b[0])>.85*(b[3]-b[1]) and abs(x-u)>2*abs(y-v)
        vertical=(b[3]-b[1])>.85*(b[2]-b[0]) and abs(y-v)>2*abs(x-u)
        if horizontal and abs(y-v)<.85*h and abs(x-u)>h:
            x0,x1=sorted((x,u));y0=max(0,round(min(y,v)-.40*h));y1=min(image.height,round(max(y,v)+.40*h))
            a0=max(0,round(x0+.45*h));a1=min(image.width,round(x1-.35*h))
            if a1-a0<h:return False
            ink=np.asarray(gray.crop((a0,y0,a1,y1)))<155
            return bool(ink.size and ink.mean(1).max()>.66)
        if vertical and abs(x-u)<.85*h and abs(y-v)>h:
            y0,y1=sorted((y,v));x0=max(0,round(min(x,u)-.40*h));x1=min(image.width,round(max(x,u)+.40*h))
            a0=max(0,round(y0+.45*h));a1=min(image.height,round(y1-.35*h))
            if a1-a0<h:return False
            ink=np.asarray(gray.crop((x0,a0,x1,a1)))<155
            return bool(ink.size and ink.mean(0).max()>.66)
        return False
    def axis_owner(m,r):return axis_marker_owner(m,r,pending)
    def score(m,r):
        a=m['bbox_px'];b=box(r);h=size(a);c,d=center(a),center(b)
        # Distance to actual annotation boundary and perpendicular alignment.
        raw=(gap(a,b)+.32*min(abs(c[0]-d[0]),abs(c[1]-d[1])))/h
        return min(raw,.75+.16*raw) if raw>1.5 and line_support(m,r) else raw
    proposals=[]
    allrows=[r for r in rows if box(r) and r.get('status') not in ('excluded','error')]
    for m in markers:
        n=m.get('number')
        if not n or n in used or m.get('conflict') or counts[n]!=1:continue
        owner=explicit_ring_owner(m,allrows,pending)
        if owner is not None:
            proposals.append((-1.0,n,owner,m));continue
        axis_candidates=[r for r in pending if axis_owner(m,r)]
        if len(axis_candidates)==1 and (m.get('method')=='独立环内数字局部复读' and (m.get('confidence') or 0)>=.90 or m.get('method')=='同页校准字形复核') and not any(q is not m and q.get('number') not in used and axis_owner(q,axis_candidates[0]) for q in markers):
            proposals.append((-.5,n,axis_candidates[0],m));continue
        if m.get('method')=='同页校准字形复核':continue
        ranks=sorted((score(m,r),ix,r) for ix,r in enumerate(allrows))
        # On a numbered monochrome drawing, a known occupied row may be
        # geometrically close to another marker; exclude it only when that
        # row's own marker is known, and a pending row has real line support
        # or is already the unambiguous nearest row.
        if m['color']=='black' and ranks and ranks[0][2] not in pending:
            direct=[t for t in ranks if t[2] in pending and line_support(m,t[2])]
            if direct:
                ranks=[t for t in ranks if t[2] in pending or not any(q.get('number')==num(t[2].get('source_number')) for q in markers)]
        if not ranks:continue
        v,_,r=ranks[0]
        audit.setdefault('association_candidates',[]).append({'number':n,'ranks':[{'id':rr['id'],'score':round(ss,3)} for ss,_,rr in ranks[:3]]})
        if r not in pending or v>2.0 or len(ranks)>1 and ranks[1][0]-v<.22:continue
        # Unique reciprocal marker association, including already assigned
        # markers, prevents assigning a nearby but wrong duplicate value.
        near=sorted((score(q,r),ix,q) for ix,q in enumerate(markers) if q is not m and q.get('number') not in used)
        if near and near[0][0]<v+.16:continue
        proposals.append((v,n,r,m))
    claimed=set()
    for v,n,r,m in sorted(proposals,key=lambda q:q[0]):
        if n in used or r['id'] in claimed:continue
        claimed.add(r['id']);used.add(n)
        r.update(source_number=n,number=n,bbox_scope='whole_annotation' if r.get('bbox_scope')=='unresolved_original_number' else r.get('bbox_scope'))
        r.setdefault('evidence',{})['numbering']={'number':n,'bbox_px':m['bbox_px'],'status':'proposed_link','number_status':'local_verified','ocr_numbers':[n],'pdf_numbers':[],'method':m['method'],'association_score':round(max(v,0),3),'association_basis':'原恢复标注明确记录的气泡轮廓与独立读号一致' if v==-1.0 else '已验证尺寸线轴向延伸与独立读号一致' if v<0 else '空间/引线关系'}
        r.setdefault('preview_warnings',[]).append('原图轮廓及数字局部复核，关联位置待核')
        audit['inherited'].append({'id':r['id'],'number':n,'marker':m['bbox_px'],'score':round(v,3)})
    # Explicitly expose unmatched numbered contour and adjacent OCR evidence.
    # Do not move or create a dimension just because the same value occurs
    # elsewhere (e.g. dimension callout vs a general surface-note legend).
    unmatched=[]
    for m in markers:
        n=m.get('number')
        if not n or n in used or m.get('conflict'):continue
        b=m['bbox_px'];h=size(b)
        near=[]
        for l in lines:
            q=box(l);t=str(l.get('text') or '').strip()
            if not q or not t or iou(b,q)>.15 or gap(b,q)>3.5*h:continue
            near.append({'text':t[:80],'bbox_px':q,'gap_in_marker_widths':round(gap(b,q)/max(h,1),2),'confidence':l.get('confidence')})
        near.sort(key=lambda x:x['gap_in_marker_widths'])
        unmatched.append({'number':n,'bbox_px':b,'read_method':m.get('method'),'nearby_ocr':near[:5],'reason':'已读原号但缺唯一尺寸关联；复核附近漏读或不同位置的同值标注'})
    # A bounded local reread for a nearby OCR fragment that has no emitted
    # dimension at that location. Only report new evidence: another identical
    # value can be a legitimate independent callout, not an automatic move.
    raw_calls=0;raw_start=time.monotonic()
    for u in unmatched:
        for frag in u['nearby_ocr'][:3]:
            if raw_calls>=8 or time.monotonic()-raw_start>2 or recognizer is None:break
            q=frag['bbox_px'];t=frag['text']
            if frag['gap_in_marker_widths']>2.5 or any(iou(q,box(r))>.20 for r in allrows):continue
            if not re.search(r'\d|R[zZaA]|[Ø±]',t):continue
            x,y,X,Y=map(round,q);pad=max(2,round(size(q)*.12));patch=image.crop((max(0,x-pad),max(0,y-pad),min(image.width,X+pad),min(image.height,Y+pad))).convert('L')
            angles=(90,270) if patch.height>1.3*patch.width else (0,180)
            hits=[]
            for angle in angles:
                if raw_calls+2>8 or time.monotonic()-raw_start>2:break
                a=patch.rotate(angle,expand=True)
                a=ImageOps.expand(a.resize((max(1,round(a.width*48/max(1,a.height))),48),Image.Resampling.LANCZOS),border=8,fill=255)
                a=strip_roughness_ledge(a)
                try:
                    raw_calls+=1;x=recognizer(a)
                    raw_calls+=1;y=recognizer(ImageOps.expand(a,border=7,fill=255))
                    if x and y:
                        nx=re.sub(r'\s+','',str(x[0])).upper();ny=re.sub(r'\s+','',str(y[0])).upper()
                        if nx==ny and min(float(x[1]),float(y[1]))>=.88 and re.fullmatch(r'R[ZA]\d+(?:[.,]\d+)?',nx):
                            hits.append((nx,min(float(x[1]),float(y[1]))))
                except Exception:continue
            if hits and len({x[0] for x in hits})==1:
                nx,c=max(hits,key=lambda v:v[1]);u.setdefault('local_reread',[]).append({'text':nx,'bbox_px':q,'confidence':c,'state':'待确认的局部粗糙度文字；不覆盖其它位置同值标注'})
    relocations=relocate_unmatched_roughness(image,unmatched,markers,counts,allrows,pending,used,claimed)
    audit['roughness_legend_relocations']=relocations
    audit['unmatched_marker_review']=unmatched
    audit['unmatched_marker_reread_calls']=raw_calls
    # Release only isolated independently located rows on numbered pages.
    # Unknown nearby markers remain protected. All contours are considered
    # for exclusion, including those rejected from the OCR family.
    blockers=[box(m) for m in geometry.get('markers',[]) if box(m)]+[m['bbox_px'] for m in markers]+[s['bbox_px'] for s in seeds]
    for r in pending:
        if r.get('source_number') or r.get('bbox_scope')!='unresolved_original_number':continue
        b=box(r);p=r.get('parsed') or {};e=r.get('evidence') or {}
        if not blockers or p.get('value') is None or p.get('type')=='待确认' or not any(e.get(k) for k in ('vector_numbered','numbered_extra','numbered_finish','fusion_group')):continue
        if any(iou(b,box(q))>.30 for q in allrows if q is not r):continue
        if any(gap(b,q)<max(3.5*size(q),1.4*size(b)) for q in blockers):continue
        # Do not remove the review flag or assert original-number absence;
        # new preview labels are reserved above all seen numbers.
        r['bbox_scope']='whole_annotation'
        r.setdefault('evidence',{})['number_finish_release']={'rule':'独立标注框且附近无任何原图气泡轮廓，允许新增预览号','original_scope':'unresolved_original_number'}
        audit['released'].append(r['id'])
    audit['released_h004']=release_independent(data,geometry,numbering,audit,lines)
    audit['unresolved']=[{'id':r.get('id'),'reason':'原号或定位证据不足'} for r in pending if r.get('bbox_scope')=='unresolved_original_number' and not r.get('source_number')]
    return audit


def release_independent(data, geometry, numbering, audit, lines=()):
    """Allow a new label only when the remaining nearby marker evidence is explained.
    The shape family is learned from already-linked markers on this page.
    Never infer an original number or change an annotation's bbox.
    """
    rows=data.get('items',[])
    def overlap_fraction(a,b):
        w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
        return w*h/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    linked=[(box((r.get('evidence') or {}).get('numbering') or {}),num(r.get('source_number'))) for r in rows if num(r.get('source_number'))]
    linked=[(b,n) for b,n in linked if b]
    shapes=[(box(m),m.get('kind')) for m in geometry.get('markers',[]) if box(m)]
    reads=[m for m in audit.get('marker_reads',[]) if box(m)]
    def owned(q):return any(iou(q,b)>.40 for b,n in linked)
    # Some vector-restored controls store the confirmed number but omit
    # its rectangle. Reconnect ONLY an independently read unique contour
    # to a unique already-numbered row with a directly adjacent box.
    read_counts=Counter(num(m.get('number')) for m in reads if num(m.get('number')))
    row_counts=Counter(num(r.get('source_number')) for r in rows if num(r.get('source_number')))
    for m in reads:
        n=num(m.get('number'));q=box(m)
        if not n or read_counts[n]!=1 or row_counts[n]!=1 or m.get('conflict') or owned(q):continue
        r=next(r for r in rows if num(r.get('source_number'))==n)
        b=box(r);e=(r.get('evidence') or {}).get('numbering') or {}
        if b and not box(e) and num(e.get('number'))==n and gap(b,q)<.30*size(q):
            linked.append((q,n))
    family=Counter(kind for q,kind in shapes if owned(q))
    known_boxes=[]
    for b,n in linked:
        if b and row_counts[n]==1 and not any(iou(b,q)>.45 for q in known_boxes):known_boxes.append(b)
    # A large unnumbered part contour can falsely block unrelated, explicitly
    # boxed/parenthesized dimensions hundreds of pixels away. Only distinguish
    # it from a proven same-page small-number family when no OCR/numbering
    # evidence exists inside it. All contours remain placement obstacles.
    def distant_non_marker(q):
        if len(known_boxes)<4:return False
        w,h=q[2]-q[0],q[3]-q[1];area=w*h
        ar=sorted((b[2]-b[0])*(b[3]-b[1]) for b in known_boxes)
        med=float(np.median(ar));similar=[b for b in known_boxes if .65*med<=(b[2]-b[0])*(b[3]-b[1])<=1.55*med]
        if len(similar)<4 or len(similar)<.7*len(known_boxes):return False
        if area<2.7*max((b[2]-b[0])*(b[3]-b[1]) for b in similar):return False
        if any(iou(q,box(m))>.15 for m in reads if box(m)):return False
        if any(iou(q,box(m))>.15 for m in numbering.get('original_links',[]) if box(m)):return False
        if any(iou(q,box(l))>.005 for l in lines if box(l) and str(l.get('text') or '').strip()):return False
        return True
    def possible(q,kind):
        if owned(q):return False
        if any(iou(q,box(m))>.40 and (m.get('color')=='red' or m.get('number') or m.get('conflict')) for m in reads):return True
        if sum(family.values())>=4 and kind not in family:return False
        return True
    blockers=[q for q,k in shapes if possible(q,k)]
    blockers += [box(m) for m in reads if not owned(box(m)) and (m.get('color')=='red' or m.get('number') or m.get('conflict'))]
    blockers += [box(m) for m in numbering.get('original_links',[]) if box(m) and not owned(box(m)) and num(m.get('number'))]
    all_markers=[q for q,k in shapes]+[box(m) for m in reads]+[b for b,n in linked]
    released=[]
    for r in rows:
        b=box(r);p=r.get('parsed') or {};e=r.get('evidence') or {}
        if not b or r.get('source_number') or r.get('bbox_scope')!='unresolved_original_number' or r.get('errors'):continue
        if r.get('status') in ('excluded','error') or p.get('value') is None or p.get('type')=='待确认':continue
        if (e.get('numbering') or {}).get('status') not in (None,'proposed_new'):continue
        if not (p.get('reference') or p.get('basic')):continue
        if not (e.get('vector_numbered') or (e.get('numbered_extra') and e.get('fusion_group'))):continue
        if any(overlap_fraction(b,box(q))>.20 for q in rows if q is not r and box(q)):continue
        nearby=[q for q in blockers if gap(b,q)<max(3.5*size(q),1.4*size(b))]
        extra=e.get('numbered_extra') or {};v=e.get('vector_numbered') or {}
        strong=(p.get('basic') and (extra.get('rule')=='basic' and str((extra.get('detail') or {}).get('normalized_text','')).startswith('[') or any('闭合理论正确尺寸框' in str(x) for x in v.get('rules',[])))) or (p.get('reference') and any('成对参考尺寸括号' in str(x) for x in v.get('rules',[])))
        if nearby and (not strong or not lines or any(not distant_non_marker(q) or gap(b,q)<1.5*size(b) for q in nearby)):continue
        r['bbox_scope']='whole_annotation'
        e['number_finish_h004']={'rule':'独立参考/基本标注，附近原气泡已归属或轮廓与已证实编号族不同','original_scope':'unresolved_original_number','marker_obstacles':all_markers,'oversize_non_marker_blockers':nearby}
        r['needs_human_review']=True
        released.append(r['id'])
    # Additional independent glyph/geometry proof for dense callouts.  No
    # original numbers are inferred; every contour remains a placement obstacle.
    def conf(l):
        try:return float(l.get('confidence') or 0)
        except (TypeError,ValueError):return 0.
    def rectpoly(q):return [(q[0],q[1]),(q[2],q[1]),(q[2],q[3]),(q[0],q[3])]
    def separated(poly,q):
        # Separating axis test, with a genuine pixel clearance.  A tilted
        # text's axis-aligned rectangle is not its actual occupied glyph area.
        a=np.asarray(poly,dtype=float);c=np.asarray(rectpoly(q),dtype=float)
        if a.shape!=(4,2) or not np.isfinite(a).all():return False
        for pts in (a,c):
            for v in np.roll(pts,-1,axis=0)-pts:
                norm=np.linalg.norm(v)
                if norm<1:continue
                axis=np.array([-v[1],v[0]])/norm
                x=a@axis;y=c@axis
                if max(y.min()-x.max(),x.min()-y.max())>2:return True
        return False
    def alphanumeric_ring(q):
        nearby_reads=[m for m in reads if iou(q,box(m))>.4]
        if not nearby_reads or any(m.get('number') or m.get('conflict') or m.get('color')!='black' for m in nearby_reads):return False
        inside=[]
        for l in lines:
            b=box(l)
            if not b:continue
            if q[0]<b[0]<b[2]<q[2] and q[1]<b[1]<b[3]<q[3]:
                inside.append(l)
        return bool(inside) and all(conf(l)>=.97 and re.fullmatch(r'[A-Z]{1,2}[0-9]{1,2}',str(l.get('text','')).strip()) for l in inside) and len({l['text'] for l in inside})==1
    for r in rows:
        b=box(r);p=r.get('parsed') or {};e=r.get('evidence') or {}
        if not b or r.get('source_number') or r.get('bbox_scope')!='unresolved_original_number' or r.get('errors') or r.get('inspection_confirmed') or r.get('status') in ('error','excluded'):continue
        if (e.get('numbering') or {}).get('status') not in (None,'proposed_new'):continue
        nf=e.get('numbered_finish') or {};v=e.get('vector_numbered') or {}
        text=''.join(str(p.get('normalized_text') or '').split())
        frame=bool(nf.get('detail',{}).get('frame_id') and '闭合公差框' in nf.get('reason','') and p.get('type') in ('圆度','圆柱度','平面度','直线度'))
        rotated=bool(p.get('basic') and any('扫描图独立闭合单格框' in str(x) for x in v.get('rules',[])) and re.fullmatch(r'R[0-9]+(?:\.[0-9]+)?',text))
        if not (frame or rotated):continue
        overlaps=[q for q in rows if q is not r and box(q) and overlap_fraction(b,box(q))>.20]
        close=[q for q in blockers if gap(b,q)<max(3.5*size(q),1.4*size(b))]
        exclusions=[];proof={}
        if frame:
            raw=[str(t).replace(' ','') for cell in nf['detail'].get('cells',[]) for t in cell if isinstance(t,str)]
            if overlaps or not raw or not any(conf(l)>=.97 and box(l) and iou(b,box(l))>.5 and str(l.get('text','')).replace(' ','') in raw for l in lines):continue
            close=[q for q in all_markers if not owned(q) and gap(b,q)<max(3.5*size(q),1.4*size(b))]
            if not close or any(not alphanumeric_ring(q) for q in close):continue
            exclusions=close;proof={'kind':'closed_control_frame_and_alphanumeric_nonnumber_ring'}
        else:
            polys=[l for l in lines if str(l.get('text','')).strip()==text and conf(l)>=.97 and box(l) and iou(b,box(l))>.8 and len(l.get('polygon_px') or [])==4 and any(abs(t[1]-l['polygon_px'][0][1])>.20*size(b) for t in l['polygon_px'][1:2])]
            if not polys:continue
            poly=polys[0]['polygon_px']
            if any(not (num(q.get('source_number')) and (q.get('evidence') or {}).get('targeted_rescue') and separated(poly,box(q))) for q in overlaps):continue
            # A previously recovered row may carry its original number but
            # not the marker rectangle. Require unique independently read red
            # ring plus confirmed local glyph and leader evidence for that row.
            for q in close:
                candidates=[m for m in reads if iou(q,box(m))>.4 and m.get('color')=='red' and num(m.get('number')) and not m.get('conflict')]
                if len(candidates)!=1:break
                n=num(candidates[0]['number'])
                if read_counts[n]!=1 or row_counts[n]!=1:break
                owner=next(x for x in rows if num(x.get('source_number'))==n)
                ob=box(owner);te=(owner.get('evidence') or {}).get('targeted_rescue') or {}
                if gap(ob,q)>.3*size(q) or not separated(poly,ob):break
                sp=(owner.get('evidence') or {}).get('raster_special_finish') or {}
                saved=sp.get('marker_bbox')
                if not (te.get('line_support',0)>=.65 and te.get('confidence',0)>=.8 or saved and len(saved)==4 and iou(saved,q)>.8 and '唯一相邻原编号' in sp.get('rule','')):break
                exclusions.append(q)
            if len(exclusions)!=len(close):continue
            proof={'kind':'closed_rotated_basic_frame_and_separated_original_glyphs','polygon_px':poly}
        r['bbox_scope']='whole_annotation'
        e['number_finish_h004']={'rule':'独立标注的真实文字与附近非编号/已归属气泡可区分','original_scope':'unresolved_original_number','marker_obstacles':all_markers,'excluded_marker_blockers':exclusions,'h008_proof':proof}
        r['needs_human_review']=True
        released.append(r['id'])
    return released


def detach_variable_number(data,geometry,numbering,lines,source,page=1):
    """Unlink a numeric reference from a proven, separately numbered Ø variable.
    Requires source PDF vector glyph topology and two-source letter evidence,
    or a weak OCR single-letter reading plus two distinct dimension axes.
    Preserve the original marker in the reserved/placement set. No new dimensions.
    """
    from pathlib import Path
    rows=data.get('items',[])
    if not source or Path(source).suffix.lower()!='.pdf':return []
    # A PDF letter and an OCR letter are independent evidence. Letter inside a
    # frame, adjacent numeric suffix or another dimension is not a pure variable.
    pdf=[l for l in lines if l.get('confidence') is None and box(l)]
    ocr=[l for l in lines if l.get('confidence') is not None and box(l)]
    counts=Counter(num(r.get('source_number')) for r in rows)
    candidates=[]
    for r in rows:
        p=r.get('parsed') or {};e=r.get('evidence') or {};n=num(r.get('source_number'))
        mark=e.get('numbering') or {};b=box(r);m=box(mark)
        if not n or counts[n]!=1 or not b or not m or r.get('errors') or any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        if not (p.get('type')=='直径' and p.get('reference') and re.fullmatch(r'\([ØΦ⌀]?\d+(?:\.\d+)?\)',re.sub(r'\s+','',str(p.get('normalized_text') or p.get('raw_text') or '')))):continue
        own=(e.get('c1239_diameter') or {}).get('bbox')
        if not isinstance(own,(list,tuple)) or len(own)!=4 or not (b[0]<=own[0]<own[2]<=b[2] and b[1]<=own[1]<own[3]<=b[3]):continue
        if mark.get('number_status')!='agree' or n not in [num(x) for x in mark.get('pdf_numbers',[])] or n not in [num(x) for x in mark.get('ocr_numbers',[])]:continue
        if mark.get('shape') not in ('hexagon','diamond','circle','double_circle'):continue
        h=size(m);mx,my=center(m);bx,by=center(b)
        if abs(by-my)<1.2*h or gap(m,b)>3*h:continue
        if any(q is not r and box(q) and iou(b,box(q))>.1 for q in rows):continue
        # Only a letter to the immediate right of the marker, on its baseline.
        # The intervening slot must be large enough for an independent Ø glyph.
        for l in pdf:
            t=str(l.get('text') or '').strip();q=box(l);qx,qy=center(q)
            if not re.fullmatch(r'[A-Z]',t) or not .65*h<q[3]-q[1]<1.65*h or not .55*h<q[0]-m[2]<1.7*h or abs(qy-my)>.22*h:continue
            nearby_ocr=[o for o in ocr if iou(q,box(o))>.22]
            agreed=any(str(o.get('text') or '').strip()==t and float(o.get('confidence') or 0)>=.5 for o in nearby_ocr)
            # Both sources still identify a single alphabetic variable. In
            # the weak OCR case, require extra independent geometry below.
            weak=(not agreed and bool(nearby_ocr) and all(re.fullmatch(r'[A-Z]',str(o.get('text') or '').strip()) and .25<=float(o.get('confidence') or 0)<.5 for o in nearby_ocr))
            if not (agreed or weak):continue
            # Exclude neighboring letters/digits, fit suffixes and other callouts.
            right=[q[2],q[1],q[2]+.8*h,q[3]]
            if any(z is not l and re.search(r'[A-Za-z0-9]',str(z.get('text') or '')) and iou(right,box(z))>.05 for z in pdf):continue
            if any(box(z) and iou(q,box(z))>.12 for z in rows):continue
            if any(box(z) and iou(q,box(z))>.12 for z in geometry.get('frames',[])):continue
            candidates.append((r,m,q,t,own,weak))
    if not candidates:return []
    import fitz
    out=[]
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return []
        W,H=data.get('image_size_px',(0,0));sx=W/pg.rect.width;sy=H/pg.rect.height
        if sx<=0 or sy<=0 or abs(sx/sy-1)>.02:return []
        # Match a true斜线＋闭合圆环 vector path; a simple circle is not Ø.
        def diameter(path):
            its=path.get('items',[]);rect=path['rect'];w,h=rect.width,rect.height
            if path.get('type')!='s' or not .48<w/max(h,.01)<.88 or len(its)<10 or any(x[0]!='l' for x in its):return False
            for j in (1,2,3):
                tail=its[j:]
                if len(tail)<8 or any(math.dist(tuple(a[2]),tuple(b[1]))>=.15 for a,b in zip(tail,tail[1:]+tail[:1])):continue
                if any(math.dist(tuple(a[2]),tuple(b[1]))>=.15 for a,b in zip(its[:j],its[1:j])):continue
                a,b=its[0][1],its[j-1][2]
                if abs(a.x-b.x)>.55*w and abs(a.y-b.y)>.85*h and (a.x-b.x)*(a.y-b.y)<0:return True
            return False
        symbols=[]
        for path in pg.get_drawings():
            z=path['rect'];s=[z.x0*sx,z.y0*sy,z.x1*sx,z.y1*sy]
            if not any(m[2]<=s[0]<s[2]<=q[0] and abs(center(s)[1]-center(m)[1])<.22*size(m) for _,m,q,_,_,_ in candidates):continue
            if diameter(path):symbols.append(s)
        weak_axes=None
        def axis_proof(symbol,letter,numeric,h):
            # A weak conflicting letter is not enough on its own: confirm the
            # actual vertical dimension line through Ø+letter AND a separate
            # paired vertical dimension line through the numeric annotation.
            nonlocal weak_axes
            from vector_dim import arrow_paths
            if weak_axes is None:
                seg,ar=arrow_paths(pg,list(pg.rect))
                weak_axes=([(np.array(v)*[sx,sy],np.array(d),float(z)*sy) for v,d,z in ar if abs(d[1])>.998],np.asarray(seg,dtype=float).reshape(-1,2,2)*[sx,sy])
            ar,seg=weak_axes
            if not len(seg):return None
            def paired(xlo,xhi,top,bottom,near_top,near_bottom):
                opts=[]
                for a,va,ah in ar:
                    if not (xlo<=a[0]<=xhi and top-6*h<a[1]<top-.15*h and va[1]<-.99 and .12*h<ah<.7*h):continue
                    for b,vb,bh in ar:
                        if not (xlo<=b[0]<=xhi and bottom+.15*h<b[1]<bottom+6*h and vb[1]>.99 and abs(a[0]-b[0])<.035*h and .8<ah/bh<1.25):continue
                        x=(a[0]+b[0])/2
                        # Actual straight strokes connect arrow bases to both
                        # sides of the printed annotation, not nearby axes.
                        mask=(abs(seg[:,:,0]-x).max(1)<.035*h)
                        spans=sorted((float(min(s[:,1])),float(max(s[:,1]))) for s in seg[mask])
                        def covered(l,u):
                            if u<=l:return False
                            parts=sorted((max(l,a),min(u,b)) for a,b in spans if b>l and a<u)
                            merged=[]
                            for a,b in parts:
                                if merged and a<=merged[-1][1]+.04*h:merged[-1][1]=max(merged[-1][1],b)
                                else:merged.append([a,b])
                            return sum(b-a for a,b in merged)>=.85*(u-l) and bool(merged) and merged[0][0]-l<.1*h and u-merged[-1][1]<.1*h
                        if covered(a[1]+ah,near_top) and covered(near_bottom,b[1]-bh):
                            opts.append((list(a),list(b)))
                return opts[0] if len(opts)==1 else None
            top=min(symbol[1],letter[1]);bottom=max(symbol[3],letter[3])
            # The line passes through the narrow slot at the right side of
            # the diameter glyph, not through a randomly nearby letter.
            va=paired(symbol[2]-.06*h,letter[0],top,bottom,top+.09*h,bottom-.05*h)
            nx,ny=center(numeric)
            na=paired(nx-.32*h,nx+.32*h,numeric[1],numeric[3],numeric[1]-.08*h,numeric[3]+.08*h)
            if not va or not na or abs(va[0][0]-na[0][0])<1.2*h:return None
            return {'variable_axis_arrow_tips_px':va,'numeric_axis_arrow_tips_px':na}
        for r,m,q,t,own,weak in candidates:
            h=size(m);e=r['evidence'];mark=e['numbering'];n=num(r['source_number'])
            hits=[s for s in symbols if 0<=s[0]-m[2]<.35*h and 0<=q[0]-s[2]<.40*h and .7*h<s[3]-s[1]<1.4*h and abs(center(s)[1]-center(q)[1])<.20*h]
            if len(hits)!=1 or sum(x[0] is r for x in candidates)!=1:continue
            s=hits[0];variable=[s[0],min(s[1],q[1]),q[2],max(s[3],q[3])]
            # No nearby numeric annotation directly on the variable baseline
            # between marker and variable. No reliance on number order/value.
            if any(z is not r and box(z) and iou(variable,box(z))>.04 for z in rows):continue
            axes=axis_proof(s,q,box(r),h) if weak else None
            if weak and not axes:continue
            proof={'original_number':n,'original_marker_bbox_px':m,'variable_text':'Ø'+t,'variable_bbox_px':variable,'symbol_bbox_px':s,'letter_bbox_px':q,'numeric_symbol_bbox_px':own,'previous_link':mark}
            if axes:proof['weak_ocr_axis_confirmation_h011']=axes
            e['number_variable_h009']=proof
            e['numbering']={'status':'proposed_new','bbox_px':m,'excluded_variable_original':n}
            e['number_finish_h004']={'rule':'纯变量原号与独立数值参考尺寸隔离','original_scope':r.get('bbox_scope'),'marker_obstacles':[box(z) for z in geometry.get('markers',[]) if box(z)]+[variable,m],'h009_proof':True}
            r.update(source_number=None,number=None,bbox_scope='whole_annotation',needs_human_review=True)
            r.setdefault('preview_warnings',[]).append('原号属于相邻纯变量尺寸，数值参考尺寸单独补号')
            out.append({'id':r['id'],**proof})
    return out

def append_preview_bubbles(items, boxes, gray, draw, radius, nxt, obstacles, used_lines, font):
    """Append only newly released previews; keep prior bubble positions and IDs.
    Local search aims at real annotation ink and avoids all original marker boxes.
    """
    import bubble
    W,H=gray.size
    for r in sorted(items,key=lambda i:((2 if ((i.get('evidence') or {}).get('number_finish_h004') or {}).get('h009_proof') else 1 if ((i.get('evidence') or {}).get('number_finish_h004') or {}).get('h008_proof') else 0), *((boxes[i['id']][1],boxes[i['id']][0]) if boxes[i['id']] else (H,W)))):
        e=(r.get('evidence') or {}).get('number_finish_h004')
        if not e or r.get('number_kind')!='pending' or r.get('source_number') or r.get('errors') or r.get('number_reason')!='独立标注补号等待追加绘制':continue
        b=boxes[r['id']]
        if not b:continue
        label=str(nxt);f=font(max(12,round(radius*1.2)));tb=draw.textbbox((0,0),label,font=f);rad=max(radius,math.ceil((tb[2]-tb[0])/2+4))
        protected=list(dict.fromkeys(obstacles+[tuple(q) for q in e.get('marker_obstacles',[])]))
        # Avoid the original text, other markers, and their leader lines.
        proof=e.get('h008_proof') or {}
        poly=proof.get('polygon_px')
        if poly:
            # Search small true-text interior windows rather than empty
            # corners of the rotated bounding box. Keep every other obstacle.
            a=np.asarray(poly,dtype=float);opts=[]
            axis=a[1]-a[0];side=a[3]-a[0]
            others=[q for q in protected if tuple(q)!=tuple(b)]
            for frac in (.18,.38,.62,.82):
                c=a[0]+frac*axis+.5*side
                half=max(3.,min(np.linalg.norm(side)*.24,np.linalg.norm(axis)*.07))
                t=(c[0]-half,c[1]-half,c[0]+half,c[1]+half)
                q=bubble.place(gray,t,rad,others,used_lines)
                if q and not bubble.overlap(q[-1],b):opts.append(q)
            choice=min(opts,key=lambda q:q[0]) if opts else None
        else:
            choice=bubble.place(gray,b,rad,protected,used_lines)
            if choice is None:choice=bubble._section_pale_bubble().place(gray,b,rad,protected,used_lines)
        if not choice:
            r['number_reason']='附近无安全气泡位置，保留暂不编号';continue
        _,x,y,a,end,pts,rect=choice
        # Verify that the leader really points to this independent annotation,
        # not just the adjacent text or another marker.
        point=[end[0],end[1],end[0]+1,end[1]+1]
        if gap(point,b)>5 or any(bubble.inside(end,q) for q in protected if tuple(q)!=tuple(b)):
            r['number_reason']='引线终点存在定位冲突';continue
        color=(195,28,34);stroke=max(2,round(rad*.075))
        draw.line([a,end],fill=color,width=stroke);draw.ellipse((x-rad,y-rad,x+rad,y+rad),fill='white',outline=color,width=stroke)
        draw.text((x-(tb[0]+tb[2])/2,y-(tb[1]+tb[3])/2),label,font=f,fill=color)
        r.update(display_number=label,number_kind='new_preview',bubble={'center_px':[x,y],'radius_px':rad,'leader_end_px':list(end),'leader_start_px':list(a)},draw_new=True,needs_human_review=True)
        r.pop('number_reason',None);e['placement']={'target_bbox_px':list(b),'leader_end_px':list(end),'marker_clear':True,'human_confirmed':False}
        nxt+=1;obstacles.append(rect);used_lines.update(pts)
    return nxt
