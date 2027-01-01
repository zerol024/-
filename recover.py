# -*- coding: utf-8 -*-
"""Local image + OCR evidence recovery. No drawing-name or answer lookup.
Run after description merge, before bubble numbering. Only unnumbered drawings.
Never treat recovered candidates as human-approved. Requires numpy/OpenCV (existing OCR environment).
"""
from pathlib import Path
from copy import deepcopy
import json, re, math
import cv2
import numpy as np

def _selection_ocr_bounds(root):
    p=Path(root)/'selection_ocr.json'
    if not p.is_file():return None
    b=json.loads(p.read_text(encoding='utf-8-sig')).get('bbox_px')
    if not isinstance(b,list) or len(b)!=4:raise ValueError('无效的选区OCR范围')
    return b

def _selection_seed_allowed(b,limits):
    return limits is None or (limits[0] <= (b[0]+b[2])/2 <= limits[2] and
                              limits[1] <= (b[1]+b[3])/2 <= limits[3])

VERSION = "C12.35"

def _rows(values, width, name):
    """Normalize OpenCV output across bindings: (N,1,W), (N,W), (1,N,W), (W,)."""
    if values is None:
        return np.empty((0, width), dtype=np.int32)
    a = np.asarray(values)
    if a.size == 0:
        return np.empty((0, width), dtype=np.int32)
    if a.ndim == 0 or a.shape[-1] != width:
        raise ValueError(f"{name}: unexpected OpenCV shape {a.shape}; expected last axis {width}")
    return a.reshape(-1, width)

NUM=r'\d+(?:[.,]\d+)?'
def norm(s):return str(s).strip().replace('−','-').replace(',','.')
def box(o):return tuple(map(float,o['bbox_px']))
def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def union(*bs):return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
def overlap(a,b):
    n=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return n/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
def crop(im,b):
    x,y,X,Y=map(round,b);x=max(0,x);y=max(0,y);X=min(im.shape[1],X);Y=min(im.shape[0],Y)
    return im[y:Y,x:X],x,y

def components(im,b):
    a,x,y=crop(im,b)
    if not a.size:return []
    n,lab,stats,_=cv2.connectedComponentsWithStats(a.astype('uint8'))
    return [(int(i+x),int(j+y),int(w),int(h),lab[j:j+h,i:i+w]==k) for k,(i,j,w,h,area) in enumerate(_rows(stats, 5, 'connectedComponentsWithStats')) if k and area>3]
def holes(mask):
    cs,hi=cv2.findContours(mask.astype('uint8'),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    hierarchy = _rows(hi, 4, "findContours hierarchy")
    return [cv2.contourArea(c) for k,c in enumerate(cs) if k<len(hierarchy) and hierarchy[k,3]>=0]
def diameter_glyph(im,b):
    x,y,X,Y=b;h=Y-y
    for a,c,w,t,m in components(im,(x-h*.4,y-h*.18,X+h*.08,Y+h*.15)):
        if not (.50*h<w<1.05*h and .72*h<t<1.35*h and .50<w/t<.95):continue
        hs=sorted(holes(m),reverse=True)
        if len(hs)>=2 and hs[1]>.10*w*t and hs[0]<2.4*hs[1]:
            # slash must extend beyond the ring at opposite ends
            top=np.where(m[:max(1,t//9)].any(axis=0))[0];bot=np.where(m[-max(1,t//9):].any(axis=0))[0]
            if len(top) and len(bot) and abs(float(top.mean()-bot.mean()))>.25*w:return [a,c,a+w,c+t]
    return None

def parentheses(im,b):
    x,y,X,Y=b;h=Y-y; sides=[]
    for left in (True,False):
        r=(x-.45*h,y-.30*h,x+.07*h,Y+.30*h) if left else (X-.07*h,y-.30*h,X+.6*h,Y+.30*h)
        found=None
        for a,c,w,t,m in components(im,r):
            if not (.65*h<t<1.65*h and .05*t<w<.36*t):continue
            ix=[np.where(m[i])[0].mean() if m[i].any() else np.nan for i in range(t)]
            ends=(np.nanmean(ix[:max(2,t//5)])+np.nanmean(ix[-max(2,t//5):]))/2
            mid=np.nanmean(ix[t//3:2*t//3]); delta=ends-mid
            if (delta if left else -delta)>max(1,.23*w):found=[a,c,a+w,c+t];break
        if found is None:return None
        sides.append(found)
    return union(b,*sides)

def lines(im,b,pad=4):
    x,y,X,Y=b;s=max(12,min(X-x,Y-y));p=pad*s
    a,ox,oy=crop(im,(x-p,y-p,X+p,Y+p))
    if not a.size:return []
    ls=cv2.HoughLinesP(a.astype('uint8')*255,1,np.pi/180,max(9,int(s*.30)),minLineLength=max(12,int(s*.58)),maxLineGap=max(2,int(s*.12)))
    if ls is None:return []
    return [(np.array([x+ox,y+oy],float),np.array([X+ox,Y+oy],float)) for x,y,X,Y in _rows(ls, 4, 'HoughLinesP')]

def roughness(im,b,vertical=False):
    s=max(12,min(b[2]-b[0],b[3]-b[1]));c=np.array(center(b));ls=lines(im,b,3.1)
    # Orient axes so the surface is horizontal. Try both opening directions.
    if vertical:ls=[(a[::-1],z[::-1]) for a,z in ls];c=c[::-1]
    diag=[]; surf=[]
    for a,z in ls:
        dx,dy=z-a; L=np.linalg.norm(z-a)
        if abs(dy)<.09*max(abs(dx),1) and L>1.35*s:surf.append((a,z))
        if .42<abs(dx)/max(abs(dy),.1)<.80 and L>.56*s:diag.append((a,z,L))
    for a,z,L in diag:
      for q,t,M in diag:
        if L<1.25*M or L<1.28*s:continue
        v=z-a;w=t-q; mat=np.column_stack((v,-w)); det=np.linalg.det(mat)
        if abs(det)<1:continue
        k,j=np.linalg.solve(mat,q-a)
        if not (-.22<k<1.22 and -.32<j<1.32):continue
        p=a+k*v; far=z if np.linalg.norm(z-p)>np.linalg.norm(a-p) else a; other=t if np.linalg.norm(t-p)>np.linalg.norm(q-p) else q
        if min(np.linalg.norm(a-p),np.linalg.norm(z-p))>.4*s or min(np.linalg.norm(q-p),np.linalg.norm(t-p))>.4*s:continue
        u=far-p; vv=other-p; dc=c-p
        if u[0]*vv[0]>=0 or u[1]*vv[1]<=0 or dc[1]*u[1]<=0:continue
        if not .42*s<abs(dc[1])<3.0*s or abs(dc[0])>1.0*s:continue
        if not any(abs(p[1]-a1[1])<.21*s and min(a1[0],z1[0])-.15*s<=p[0]<=max(a1[0],z1[0])+.15*s for a1,z1 in surf):continue
        # Value near the symbol, not a different annotation beyond its arms.
        if abs(dc[1])>abs(u[1])+0.55*s:continue
        return {'vertex':p[::-1].tolist() if vertical else p.tolist(),'orientation':'vertical' if vertical else 'horizontal'}
    return None

def arrow_evidence(im,b):
    """Long horizontal line just below numeric text, with two filled arrowhead ends."""
    x,y,X,Y=b;s=max(12,Y-y);cx=(x+X)/2
    # Hough segments may stop at the window; inspect full strip for actual ends.
    a,ox,oy=crop(im,(x-12*s,Y-.12*s,X+12*s,Y+.85*s))
    if not a.size:return None
    for yy in range(a.shape[0]):
        if not Y-.12*s<=oy+yy<=Y+.7*s:continue
        run=np.where(a[yy])[0]; gaps=np.where(np.diff(run)>max(2,int(s*.10)))[0]+1
        for rr in np.split(run,gaps):
            if len(rr)<2.4*s:continue
            l,r=int(rr[0]+ox),int(rr[-1]+ox);Y0=oy+yy
            if not l+.4*s<cx<r-.4*s or r-l<max(2.4*s,X-x):continue
            def wing(x0,side):
                # Filled triangular head gets thicker as one moves in from tip.
                d=[]
                for k in (.10,.35,.65,.95):
                    x1=round(x0+side*k*s)
                    q,_,_=crop(im,(x1-1,Y0-.32*s,x1+2,Y0+.32*s))
                    d.append(int(np.count_nonzero(q.any(axis=1))) if q.size else 0)
                return max(d)>max(5,.21*s) and d[1]+d[2]>d[0]*1.5
            if wing(l,1) and wing(r,-1):return {'axis':0,'line':[l,Y0,r,Y0]}
    return None

def local_stack(im,l,raw,vertical=False):
    """Require two separately observed deviations; zero may be OCR-confused U/O only with a closed glyph."""
    b=box(l); x,y,X,Y=b
    # local coords: rotate bottom-to-top text clockwise to horizontal
    def trans(bb):
        a,c,z,t=bb;return (-t,a,-c,z) if vertical else bb
    x,y,X,Y=trans(b);h=Y-y; cand=[]
    for o in raw:
        if o is l:continue
        bb=box(o);a,c,z,t=trans(bb);v=norm(o.get('text','')).replace(' ','')
        if not (-.4*h<=a-X<=1.7*h and y-.65*h<=(c+t)/2<=Y+.55*h and t-c<=1.05*h):continue
        if re.fullmatch(r'[+-]'+NUM,v) or v=='0':cand.append((v,bb,(c+t)/2,z-a,t-c))
        elif re.fullmatch('[UOuo]',v):
            for _,_,w,hh,m in components(im,(bb[0]-2,bb[1]-max(2,.35*(bb[3]-bb[1])),bb[2]+2,bb[3]+2)):
                hs=holes(m)
                if .40<w/hh<1.3 and hs and max(hs)>.20*w*hh:cand.append(('0',bb,(c+t)/2,z-a,t-c));break
    opts=[]
    for v,bb,cy,ww,hh in cand:
      for w,cc,cz,_,hh2 in cand:
        if cy>=cz or cz-cy<.14*h or cz-cy>.95*h:continue
        if v.startswith('-') or w.startswith('+') or v==w:continue
        if not (v.startswith('+') or w.startswith('-')):continue
        opts.append((abs((cy+cz)/2-(y+Y)/2),v,w,bb,cc))
    if not opts:return None
    _,hi,lo,a,c=min(opts,key=lambda t:t[0]);return hi,lo,union(b,a,c)

def item_text(row):return ' '.join(str(x) for x in row.get('raw_texts',[]))
def desc(row,prefix=None):
    p=row['parsed'];t=p['type'];v=str(p['value']);u=' '+p['unit'] if p.get('unit') and p['unit']!='°' else (p.get('unit') or '')
    name=prefix or t
    if t=='表面粗糙度':return (prefix or '该表面')+'的粗糙度Ra为'+v.removeprefix('Ra ')+' μm。'
    q=p.get('quantity') or 1
    text=(f'共{q}处，' if q>1 else '')+name+'为'+v+u
    if p.get('upper_deviation') is not None:text+='，上偏差为'+str(p['upper_deviation'])+u
    if p.get('lower_deviation') is not None:text+='，下偏差为'+str(p['lower_deviation'])+u
    return text+'。'

def recover(d,image,ocr,region=None):
    # Avoid altering any existing-number drawing or manually approved row.
    if any(i.get('source_number') is not None or i.get('inspection_confirmed') or i.get('bbox_scope')=='unresolved_original_number' for i in d['items']):return {'skipped':'existing-number/approved drawing'}
    a=np.asarray(image.convert('L') if hasattr(image,'convert') else image)
    if a.ndim==3:a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    im=a<150;raw=ocr.get('lines',[])
    if list(ocr.get('image_size_px',[]))!=[im.shape[1],im.shape[0]]:raise ValueError('OCR/图像坐标系不一致')
    if not raw:return {'skipped':'no OCR lines'}
    items=d['items'];report=[]; used=set()
    units={i['parsed'].get('unit') for i in items if i['parsed'].get('unit') in ('mm','in')}
    unit=next(iter(units)) if len(units)==1 else None
    forbidden=set()
    for g in (region or {}).get('groups',[]):
        if g.get('routing')=='metadata' or g.get('region_type') in ('title_revision','sheet_border','title_block','drawing_frame'):
            forbidden.update(g.get('source_line_ids',[]))
    raw_sorted=sorted([l for l in raw if l.get('line_id') not in forbidden],key=lambda l:(float(l.get('confidence',0)),len(l.get('text',''))),reverse=True)
    def existing(b):return [i for i in items if overlap(box(i),b)>.62]
    def set_item(l,typ,value,*,bb=None,quantity=1,hi=None,lo=None,ref=False,why='',prefix=None,geometry=None):
        nonlocal items
        b=box(l);matches=existing(b);row=next((i for i in matches if norm(i['parsed'].get('value'))==str(value)),None)
        if row is None and matches:
            # Never replace a different recognized dimension just because the boxes touch.
            if typ!='表面粗糙度' and not any(str(i['parsed'].get('value'))==str(value) for i in matches):return
            row=matches[0]
        if row is not None and (row.get('source_number') is not None or row.get('review_suggestion') or row.get('errors') or row['parsed'].get('basic') or row['parsed'].get('fit') or row['parsed'].get('limit_mode') or row['parsed'].get('components')):return
        if row is None:
            row={'id':'REC-OCR-'+str(l['line_id']),'number':None,'source_number':None,'suggested_new_number':None,'evidence':{},'original_parsed':{},'review_suggestion':None,'errors':[],'reasons':[],'preview_warnings':[]};items.append(row)
        before=deepcopy(row.get('parsed',{}));p=deepcopy(before)
        p.update(type=typ,value=str(value),quantity=quantity,unit='μm' if typ=='表面粗糙度' else (unit or p.get('unit')),upper_deviation=hi,lower_deviation=lo,reference=ref,basic=False,limit_mode=None,upper_limit=None,lower_limit=None,fit=None,datums=[],modifiers=[],through=False,feature=None,display_value=None,context='roughness' if typ=='表面粗糙度' else 'dimension',status='parsed')
        row.update(parsed=p,bbox_px=list(bb or b),bbox_scope='whole_annotation',raw_texts=[l['text']],status='review',inspection_role='reference' if ref else 'candidate',inspection_confirmed=False,draw_new=False,needs_human_review=True,preview_rule_status='review',review_state='局部证据恢复待复核')
        row.setdefault('recovery_before',before);row.setdefault('evidence',{});row['evidence'].setdefault('source_fragments',[{'line_id':l['line_id'],'text':l['text'],'bbox_px':list(b),'confidence':l.get('confidence')}]);row['recovery_evidence']={'rule':why,'ocr_line_id':l['line_id'],'ocr_text':l['text'],'bbox_px':list(b),'geometry':geometry}
        row['preview_warnings']=list(dict.fromkeys((row.get('preview_warnings') or [])+[why+'；需核对原图']));row['description']=desc(row,prefix);p['description']=row['description'];used.add(l['line_id']);report.append({'id':row['id'],'type':typ,'value':value,'rule':why})
        return row
    # Rotated full decimal supersedes an overlapping fragmented integer (not a different location).
    for l in raw_sorted:
        v=norm(l['text']);b=box(l)
        if not re.fullmatch(r'\d+\.\d+',v) or b[3]-b[1]<1.12*(b[2]-b[0]):continue
        matches=existing(b);good=next((i for i in matches if norm(i['parsed'].get('value'))==v),None)
        if good is None:continue
        dup=[i for i in matches if i is not good and re.fullmatch(r'\d+',str(i['parsed'].get('value'))) and str(i['parsed']['value'])==v.replace('.','') and (i.get('evidence') or {}).get('kind')=='vertical_stack' and not i.get('review_suggestion')]
        if not dup:continue
        for i in dup:items.remove(i);report.append({'id':i['id'],'rule':'旋转整词小数优先于重叠的拆字符拼接','removed':True})
        tol=local_stack(im,l,raw,True)
        if tol:set_item(l,'长度',v,bb=tol[2],hi=tol[0],lo=tol[1],why='旋转小数及同向上下偏差',prefix='两尺寸界线之间的距离')
    # Recover diameter only when actual slashed-ring glyph is present. D and missing Ø alone are insufficient.
    for l in raw_sorted:
        v=norm(l['text']);m=re.fullmatch(r'(?:(\d+)\s*[xX×]\s*)?(?:[DØø⌀Φφ]\s*)?('+NUM+r')',v)
        if not m or not (m[1] or re.match('[DØø⌀Φφ]',v)):continue
        b=box(l);glyph=diameter_glyph(im,b)
        if glyph is None:continue
        if any(i['parsed'].get('type')=='直径' for i in existing(b)):continue
        tol=local_stack(im,l,raw)
        set_item(l,'直径',m[2],bb=union(b,glyph,*( [tol[2]] if tol else [])),quantity=int(m[1] or 1),hi=tol[0] if tol else None,lo=tol[1] if tol else None,why='斜线圆环直径符号及局部偏差证据',prefix='圆柱面直径',geometry={'diameter_glyph':glyph})
    # Surface roughness numeral requires an actual asymmetric V attached to a surface line.
    for l in raw_sorted:
        v=norm(l['text']);b=box(l)
        if not re.fullmatch(r'\d+\.\d+',v) or float(l.get('confidence',0))<.65 or existing(b):continue
        g=roughness(im,b,False) or roughness(im,b,True)
        if g:
            cx,cy=center(b);vx,vy=g['vertex']; label=('左侧' if vx<cx else '右侧') if g['orientation']=='vertical' else ('上侧' if vy<cy else '下侧')
            set_item(l,'表面粗糙度','Ra '+v,why='与表面相接的非对称粗糙度符号',geometry=g,prefix=label+'表面')
    # Restore visual parentheses lost by OCR (do not turn plain decimals into references).
    for l in raw_sorted:
        v=norm(l['text']);b=box(l)
        if not re.fullmatch(NUM,v) or l['line_id'] in used:continue
        if not existing(b):continue
        pb=parentheses(im,b)
        if pb:set_item(l,'距离',v,bb=pb,ref=True,prefix='参考距离',why='数值两侧独立成对括号')
    # Missing integer with both actual arrowheads and a dimension line. No naked-number promotion.
    for l in raw_sorted:
        v=norm(l['text']);b=box(l)
        if not re.fullmatch(r'[1-9]\d*',v) or float(l.get('confidence',0))<.88 or existing(b):continue
        if b[3]-b[1]<14 or b[2]-b[0]<.6*(b[3]-b[1]):continue
        g=arrow_evidence(im,b)
        if g:set_item(l,'长度',v,why='独立尺寸线及两端箭头',prefix='两尺寸界线之间的距离',geometry=g)
    # Conservative descriptions: never infer hole depth from plain integer tokens alone.
    for i in items:
        p=i['parsed'];s=i.get('description','');ev=i.get('evidence') or {}
        if p.get('type')=='深度' and re.fullmatch(NUM,norm(item_text(i))) and not i.get('review_suggestion') and not i.get('semantic_geometry') and '孔段深度' in s:
            i.setdefault('recovery_before',deepcopy(p));p['type']='距离';i['description']=desc(i,'两尺寸界线之间的距离');p['description']=i['description'];report.append({'id':i['id'],'rule':'无孔深证据，不推断孔深'})
    # Audit: retain every original OCR fragment; don't delete other_evidence from audit.
    d['recovery_report']=report;d['counts']['total']=len(items);d['counts']['reference']=sum(i.get('inspection_role')=='reference' for i in items)
    from collections import Counter
    oldstates=set(d['counts'])-{'total','reference','source_numbers','other_evidence','non_dimension_suggestions'}
    for state in oldstates:
        if state in ('未复核','建议修正预览','建议保留预览','建议未合并','待人工判别','局部证据恢复待复核'):d['counts'].pop(state,None)
    d['counts'].update(Counter(i.get('review_state','未复核') for i in items))
    return {'total':len(items),'changes':report}

def refine_profile(data,image,ocr):
    """Geometry-gated semantics for axially grooved, internally threaded parts.
    No use of filename, annotation IDs/numbers, fixed coordinates or nominal values.
    A failed geometric match leaves the previous result unchanged.
    """
    rows=data['items']; raw=ocr.get('lines',[])
    if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('review_suggestion') for r in rows):return []
    im=np.asarray(image.convert('L'))<150
    def typ(r):return r['parsed'].get('type')
    def val(r):
        try:return float(r['parsed']['value'])
        except (TypeError,ValueError):return None
    def bb(r):return (r.get('recovery_evidence') or {}).get('bbox_px') or r['bbox_px']
    def xy(r):return center(bb(r))
    def arrow(r):
        g=arrow_evidence(im,bb(r))
        return g['line'] if g else None
    def near(a,b,t):return abs(a-b)<=t
    def between(x,a,b,pad=0):return a-pad<=x<=b+pad
    heights=[min(b[2]-b[0],b[3]-b[1]) for r in rows if (b:=bb(r)) and min(b[2]-b[0],b[3]-b[1])>10]
    if not heights:return []
    s=float(np.median(heights));k=max(12,round(s)); a=im.astype('uint8')
    def segs(vertical):
        mask=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,k) if vertical else (k,1)))
        _,_,st,_=cv2.connectedComponentsWithStats(mask)
        return [(x+w/2,y,y+h) if vertical else (y+h/2,x,x+w) for x,y,w,h,_ in _rows(st,5,'profile segments')[1:] if (h if vertical else w)>=k]
    H,V=segs(False),segs(True)
    def v_at(x,y1,y2,tol=.22*s):return any(near(c,x,tol) and l<=y1+tol and h>=y2-tol for c,l,h in V)
    def h_at(y,x1,x2,tol=.22*s):return any(near(c,y,tol) and l<=x1+tol and h>=x2-tol for c,l,h in H)
    diam=[(r,arrow(r)) for r in rows if typ(r)=='直径' and val(r) and val(r)>0]
    diam=[(r,g) for r,g in diam if g]; options=[]
    for ri,gi in diam:
      for ro,go in diam:
        l,y,h,_=gi; L,Y,R,_=go; width=R-L
        if not (L+.25*s<l<h<R-.25*s and near((l+h)/2,(L+R)/2,.35*s) and y<Y and Y-y<4*s):continue
        scale=width/val(ro)
        if abs((h-l)/scale-val(ri))>max(.06*val(ri),.15):continue
        # Opposed short neck walls bracketed by continuous outer silhouettes.
        for xx,yy,zz in V:
          if not near(xx,l,.30*s) or not .5*s<zz-yy<4*s or zz>=y:continue
          for XX,YY,ZZ in V:
            if not near(XX,h,.30*s) or not near(YY,yy,.35*s) or not near(ZZ,zz,.35*s):continue
            if not all(any(near(c,x,.3*s) and (end<=yy+.3*s and end>=yy-.3*s or start<=zz+.3*s and start>=zz-.3*s) and end-start>2*s for c,start,end in V) for x in (L,R)):continue
            options.append((ri,ro,L,R,l,h,(yy+YY)/2,(zz+ZZ)/2,scale,y))
    # Unique geometric match (reject genuinely different profiles).
    if not options:return []
    ri,ro,L,R,l,h,gy1,gy2,scale,dy=options[0]
    if any(o[0] is not ri or o[1] is not ro or not near(o[6],gy1,.4*s) or not near(o[7],gy2,.4*s) for o in options):return []
    # Find axial datum dimension line to either side of this cylindrical view.
    chain=[]
    for x,top,bottom in V:
        if not (R+.6*s<x<R+6*s and top<gy1-s and bottom>gy2+s and bottom<dy):continue
        if not h_at(top,R+.2*s,x-.2*s) or not h_at(bottom,R+.2*s,x-.2*s):continue
        found=[]
        for target,kind in ((gy1,'upper'),(gy2,'lower'),(bottom,'total')):
            z=[r for r in rows if typ(r) in ('长度','距离','高度','深度') and val(r) is not None and x<xy(r)[0]<x+4*s and abs(xy(r)[1]-target)<2*s and abs(val(r)-(target-top)/scale)<max(.045*val(r),.22)]
            if len(z)!=1:break
            found.append(z[0])
        if len(found)==3 and len({id(r) for r in found})==3:chain.append((found,top,bottom))
    if len(chain)!=1:return []
    (upper,lower,total),top,bottom=chain[0]
    if not upper['parsed'].get('reference'):return []
    # Groove detail: three actual roughness vertices at the two faces and bottom.
    rough=[(r,(r.get('recovery_evidence') or {}).get('geometry') or {}) for r in rows if typ(r)=='表面粗糙度']
    details=[]
    for ra,ga in rough:
      for rb,gb in rough:
        if ga.get('orientation')!='horizontal' or gb.get('orientation')!='horizontal':continue
        ax,ay=ga['vertex'];bx,by=gb['vertex']
        if not (by-ay>3*s and near(ax,bx,2*s)):continue
        for rc,gc in rough:
          if gc.get('orientation')!='vertical':continue
          cx,cy=gc['vertex'];span=by-ay
          if not (ay+s<cy<by-s and cx<min(ax,bx)-s and v_at(cx,ay+s,by-s) and h_at(ay,cx+s,ax) and h_at(by,cx+s,bx)):continue
          for width in rows:
            if typ(width) not in ('长度','距离','宽度') or val(width) is None:continue
            wx,wy=xy(width)
            if not (wx>max(ax,bx)+s and ay<wy<by and abs(val(width)-(val(lower)-val(upper)))<.025):continue
            if not any(near(x,wx,1.7*s) and near(y,ay,.5*s) and near(z,by,.5*s) for x,y,z in V):continue
            details.append((ra,rb,rc,width,cx,ay,by))
    if len(details)!=1:return []
    ra,rb,rc,width,cx,ay,by=details[0]
    # Actual view label from the scale annotation, no assumed letter.
    labels=[]
    for t in raw:
        if not re.fullmatch(r'\s*\d+\s*:\s*\d+\s*',t['text']):continue
        tx,ty=center(box(t))
        if not (cx<tx<xy(width)[0] and by<ty<by+10*s):continue
        for z in raw:
            zx,zy=center(box(z))
            if re.fullmatch('[A-Z]',z['text'].strip()) and near(zx,tx,s) and 0<ty-zy<3*s:labels.append(z['text'].strip())
    detail='局部放大图'+labels[0]+'中' if len(set(labels))==1 else '局部放大图中'
    # Unit policy: explicit existing unit first; ISO 2768 general tolerances and metric thread
    # jointly support metric convention. Never override explicit inch or a mixed unit drawing.
    units={r['parsed'].get('unit') for r in rows if r['parsed'].get('unit') in ('mm','in')}
    metric=any(re.search(r'ISO\s*2768',t['text'],re.I) for t in raw) and any(typ(r)=='螺纹' and re.match(r'^M\d',str(r['parsed'].get('value'))) for r in rows)
    unit=next(iter(units)) if len(units)==1 else ('mm' if not units and metric else None)
    if unit!='mm':return []
    changes=[]
    def edit(r,kind,subject,evidence,*,quantity=False,rough=False,thread=False):
        if r.get('errors') or r.get('review_suggestion') or r.get('inspection_confirmed'):return
        p=r['parsed'];old=deepcopy(p);before=r.get('description');p['type']=kind
        if rough: out=subject+('，其表面粗糙度Ra为' if subject.startswith('未单独标注') else '的表面粗糙度Ra为')+re.sub(r'^Ra\s*','',str(p['value']))+' μm。'
        elif thread:out=subject+'设有一处'+str(p['value'])+'螺纹盲孔。'
        else:
            if p.get('unit') is None and kind!='角度':p['unit']=unit
            if p.get('reference') and not p.get('display_value'):p['display_value']='('+str(p['value'])+')'
            u=p.get('unit') or '';u=u if u=='°' else (' '+u if u else '')
            out=subject+('均为' if quantity else '为')+str(p['value'])+u
            for key,label in [('upper_deviation','上偏差'),('lower_deviation','下偏差')]:
                if p.get(key) is not None:out+='，'+label+'为'+str(p[key])+(u if str(p[key])!='0' else '')
            out+='。'
        r['description']=p['description']=out
        r['profile_semantics']={'rule':evidence,'original_description':before,'original_type':old.get('type'),'original_unit':old.get('unit'),'unit_basis':'原有单位或ISO 2768与公制螺纹的联合证据','review_preserved':True}
        changes.append(r['id'])
    edit(ri,'直径','环形槽底部直径','同轴内缩轮廓与内径尺寸界线匹配')
    edit(ro,'直径','环形槽上下两段圆柱的外径' if ro['parsed'].get('quantity')==2 else '环形槽外侧圆柱面直径','同轴外轮廓与外径尺寸界线匹配',quantity=(ro['parsed'].get('quantity')==2))
    edit(upper,'距离','零件上端面至环形槽上侧面的参考距离','共同基准线、括号和槽上缘相符')
    edit(lower,'距离','零件上端面至环形槽下侧面的距离','共同基准线、槽下缘相符')
    edit(total,'长度','零件的轴向总长','共同基准线与端面相符')
    edit(width,'宽度',detail+'环形槽的宽度','放大图尺寸线两端对齐槽面且与主视图尺寸差一致')
    for r,sub in ((ra,'环形槽上侧面'),(rb,'环形槽下侧面'),(rc,'环形槽底面')):edit(r,'表面粗糙度',sub,'粗糙度符号顶点与槽的三条边相接',rough=True)
    # Radius leaders must terminate near a groove corner, not simply near its text.
    for r in rows:
        if typ(r)!='半径' or r['parsed'].get('quantity')!=2:continue
        x,y,X,Y=bb(r)
        if not (cx<x<xy(width)[0] and ay-s<y<by+s):continue
        diag=lines(im,bb(r),4.5); candidates=[]
        for a1,b1 in diag:
            dx,dy1=b1-a1
            if abs(dx)<.55*s or abs(dy1)<.55*s:continue
            for a2,b2 in ((a1,b1),(b1,a1)):
                if not (x-2*s<b2[0]<X+s and abs(b2[1]-Y)<.65*s):continue
                if min(abs(a2[1]-ay),abs(a2[1]-by))>.8*s:continue
                if abs(a2[0]-cx)<1.2*s:candidates.append('槽底')
                elif a2[0]>cx+3*s and a2[0]<xy(width)[0]-s:candidates.append('槽口')
        if len(set(candidates))==1:edit(r,'半径',detail+candidates[0]+'两处圆角的半径','半径引线指向槽口或槽底圆角',quantity=True)
    # Sectional bore: two horizontal axial dimensions with same right end; distinct
    # extension lines connect to the thread termination and cylindrical bore end.
    for th in rows:
        if typ(th)!='螺纹' or not re.fullmatch(r'M\d+(?:[.,]\d+)?',str(th['parsed'].get('value'))):continue
        tx,ty=xy(th); pairs=[]
        for short in rows:
            if typ(short) not in ('长度','距离','深度') or val(short) is None:continue
            a1=arrow(short)
            if not a1:continue
            for long in rows:
                if typ(long) not in ('长度','距离','深度') or val(long) is None or val(long)<=val(short):continue
                a2=arrow(long)
                if not a2:continue
                ls,ys,rs,_=a1;ll,yl,rl,_=a2
                if not (ll+s<ls and near(rs,rl,.35*s) and ys<yl<ys+5*s and rs<tx<rs+5*s and ty<ys and near((rs-ls)/val(short),(rl-ll)/val(long),.09*scale)):continue
                # Find paired interior bore edges, and the thread end cutting through both.
                for cy,x1,x2 in H:
                  if not (ll-s<x1<ll+s and near(x2,rs,.4*s) and cy<ty):continue
                  for CY,X1,X2 in H:
                    if not (cy+1.5*s<CY<cy+6*s and near(X1,ll,.4*s) and near(X2,rs,.4*s) and CY<ys and v_at(ll,cy,CY) and v_at(ls,cy,CY) and v_at(rs,cy,ys)):continue
                    # Section label underneath the nested dimensions.
                    sec=[t['text'].strip() for t in raw if re.fullmatch(r'[A-Z]\s*-\s*[A-Z]',t['text'].strip()) and ll<center(box(t))[0]<rs and yl<center(box(t))[1]<yl+5*s]
                    if len(sec)!=1:continue
                    # Actual thread major-diameter edges extend from thread termination.
                    if not any(near(c,cy,.6*s) and near(u,ls,.35*s) and near(v,rs,.4*s) for c,u,v in H):continue
                    # Verify the actual closed drill-point V, not simply two nested dimensions.
                    roi,ox,oy=crop(im,(ll-2*s,cy-.3*s,ll+.4*s,CY+.3*s))
                    if not roi.size:continue
                    arr=cv2.HoughLinesP(roi.astype('uint8')*255,1,np.pi/180,max(10,round(.4*s)),minLineLength=max(10,round(.7*s)),maxLineGap=max(2,round(.15*s)))
                    ends=[[],[]]
                    for a0,b0,c0,d0 in _rows(arr,4,'drill point segments'):
                        aa=np.array([a0+ox,b0+oy],float);zz=np.array([c0+ox,d0+oy],float)
                        if aa[0]>zz[0]:aa,zz=zz,aa
                        if not (aa[0]<ll-.35*s and abs(zz[0]-ll)<.35*s and abs(aa[1]-(cy+CY)/2)<.4*s):continue
                        if abs(zz[1]-cy)<.35*s:ends[0].append(aa)
                        if abs(zz[1]-CY)<.35*s:ends[1].append(aa)
                    if not any(np.linalg.norm(a-b)<.35*s for a in ends[0] for b in ends[1]):continue
                    pairs.append((short,long,ls,ll,rs,cy,CY,ys,sec[0]))
        if not pairs or len({(id(q[0]),id(q[1])) for q in pairs})!=1:continue
        short,long,ls,ll,rs,cy,CY,ys,sec=pairs[0];label=sec+'剖视图中'
        edit(th,'螺纹',label+'零件右端中心','剖视图内螺纹标记与封闭底孔的尺寸界线匹配',thread=True)
        edit(short,'深度',str(th['parsed']['value'])+'螺纹段的标注深度','短轴向尺寸与螺纹终止线对齐')
        edit(long,'深度',str(th['parsed']['value'])+'螺纹底孔圆柱段的深度','长轴向尺寸与底孔圆柱段终止线对齐')
        if long.get('profile_semantics'):
            long['description']=long['parsed']['description']=long['description'].rstrip('。')+'，不含钻尖。'
        # Chamfer pair at left section end: dimension extensions above outline and
        # actual sloped line terminating at the same upper-left contour.
        angs=[r for r in rows if typ(r)=='角度' and xy(r)[0]<ll and cy-8*s<xy(r)[1]<cy]
        for ang in angs:
            for dim in rows:
                if typ(dim) not in ('长度','距离') or val(dim) is None or dim['id'] in changes:continue
                dx,dy=xy(dim)
                if not (xy(ang)[0]<dx<ll+s and dy<xy(ang)[1] and xy(ang)[1]-dy<6*s):continue
                for vx,vy1,vy2 in V:
                    if not (dx-5*s<vx<dx and dy<vy1+1.5*s and vy2>dy+2*s):continue
                    for VX,VY1,VY2 in V:
                        if not (vx+.25*s<VX<vx+2*s and near(VY1,vy1,.5*s) and VY2>dy+s and near((VX-vx)/val(dim),scale,.15*scale)):continue
                        if not any(near(y,vy1,.5*s) and u<vx and v>VX for y,u,v in H):continue
                        ok=False
                        for aa,zz in lines(im,bb(ang),5):
                            u,v=zz-aa;theta=math.degrees(math.atan2(abs(v),abs(u)))
                            if near(theta,val(ang),4) and min(abs(aa[0]-vx),abs(zz[0]-vx))<s and max(aa[0],zz[0])-min(aa[0],zz[0])>2*s:ok=True
                        if ok:
                            edit(dim,'长度',label+'零件左端倒角的轴向长度','倒角尺寸界线与斜面角度匹配')
                            edit(ang,'角度',label+'零件左端倒角斜面与轴线的夹角','剖视图左端斜线方向与角度标注匹配')
                        if ok:break
                    else:continue
                    break
    # Title general finish: require header directly above and overlapping its cell.
    for r in rows:
        if typ(r)!='表面粗糙度' or r in (ra,rb,rc):continue
        x,y=xy(r)
        if any(re.search(r'general\s*surface\s*finish|generell\s*ytstruktur|一般.*粗糙度|通用.*粗糙度',t['text'],re.I) and box(t)[0]-s<x<box(t)[2]+s and 0<y-center(box(t))[1]<4*s for t in raw):edit(r,'表面粗糙度','未单独标注粗糙度的表面','标题栏通用表面粗糙度字段',rough=True)
    # Any residual known length unit may be added only for this matched metric view,
    # not to unrelated sheets or GD&T/thread values. Keep review reasons intact.
    for r in rows:
        if r['id'] in changes or typ(r) not in ('长度','距离','宽度','高度','深度','厚度','直径','半径') or r['parsed'].get('unit') is not None or r.get('errors'):continue
        r['parsed']['unit']=unit
        # Avoid regenerating already meaningful descriptions; add units only to bare numeric clauses.
        old=r.get('description',''); new=re.sub(r'(?<=\d)(?=[，。])',' mm',old)
        r['description']=r['parsed']['description']=new
    data['profile_semantic_report']={'changed_ids':changes,'unit':unit,'review_preserved':True}
    return changes

def resolve_profile_review(data,image,ocr):
    """Clear only obsolete review flags whose evidence was resolved this run.
    White means local rule pass, never human approval. Retain original audit data.
    """
    from decimal import Decimal, InvalidOperation
    from collections import Counter
    UNIT='图纸单位尚未确认，不自动填充'
    OCR='来源OCR已标记待复核'
    TEXT='需先确认文字属于尺寸标注，而非编号、标题栏或其他文本'
    INTEGER='整数尺寸依据邻近尺寸线提升为候选，仍需核对原图'
    integer_flags={UNIT,OCR,TEXT,INTEGER}
    # Rules refer to geometry relationships, not samples, values or item numbers.
    specs={
        '半径引线指向槽口或槽底圆角':('半径',{UNIT},None),
        '共同基准线、括号和槽上缘相符':('距离',{UNIT},'数值两侧独立成对括号'),
        '共同基准线、槽下缘相符':('距离',integer_flags,None),
        '共同基准线与端面相符':('长度',integer_flags,None),
        '放大图尺寸线两端对齐槽面且与主视图尺寸差一致':('宽度',{UNIT},'旋转小数及同向上下偏差'),
        '同轴内缩轮廓与内径尺寸界线匹配':('直径',set(),'斜线圆环直径符号及局部偏差证据'),
        '同轴外轮廓与外径尺寸界线匹配':('直径',set(),'斜线圆环直径符号及局部偏差证据'),
        '粗糙度符号顶点与槽的三条边相接':('表面粗糙度',set(),'与表面相接的非对称粗糙度符号'),
        '短轴向尺寸与螺纹终止线对齐':('深度',set(),'独立尺寸线及两端箭头'),
        '长轴向尺寸与底孔圆柱段终止线对齐':('深度',integer_flags,None),
        '倒角尺寸界线与斜面角度匹配':('长度',integer_flags,None),
    }
    def dec(v):
        try:
            d=Decimal(norm(v));return d if d.is_finite() else None
        except (InvalidOperation,ValueError,TypeError):return None
    def flags(r):
        result=set()
        for obj,key in ((r,'reasons'),(r,'preview_warnings'),(r['parsed'],'review_reasons'),(r.get('original_parsed') or {},'review_reasons'),(r.get('evidence') or {},'review_reasons')):
            values=obj.get(key) or []
            if not isinstance(values,list) or any(not isinstance(v,str) for v in values):return None
            result.update(values)
        return result
    report=data.get('profile_semantic_report') or {}
    if report.get('unit')!='mm':return []
    changed=set(report.get('changed_ids') or [])
    raw=ocr.get('lines') or [];by_id={v['line_id']:v for v in raw}
    a=np.asarray(image.convert('L') if hasattr(image,'convert') else image)
    if a.ndim==3:a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    im=a<150
    if list(ocr.get('image_size_px',[]))!=[im.shape[1],im.shape[0]]:return []
    resolved=[]
    for r in data.get('items',[]):
        p=r['parsed'];s=r.get('profile_semantics') or {};e=r.get('recovery_evidence') or {};rule=s.get('rule');spec=specs.get(rule)
        if not spec or r.get('id') not in changed:continue
        typ,allowed,rec_rule=spec
        if (r.get('status')!='review' or r.get('preview_rule_status')!='review' or r.get('errors') or r.get('review_suggestion') or r.get('inspection_confirmed') or r.get('source_number') is not None or r.get('number_kind') in ('pending','original_conflict','excluded') or r.get('bbox_scope')!='whole_annotation' or p.get('type')!=typ or p.get('basic') or p.get('fit') or p.get('limit_mode') or p.get('datums') or p.get('modifiers') or p.get('components')):continue
        if p.get('unit') not in (('μm','µm') if typ=='表面粗糙度' else ('mm',)):continue
        old_flags=flags(r)
        if not old_flags:continue
        allowed=set(allowed)
        if rec_rule:
            if e.get('rule')!=rec_rule:continue
            allowed.add(rec_rule+'；需核对原图')
            line=by_id.get(e.get('ocr_line_id'))
        else:
            if e:continue
            fs=(r.get('evidence') or {}).get('source_fragments') or []
            if len(fs)!=1:continue
            line=by_id.get(fs[0].get('line_id'))
            if line is None:
                candidates=[l for l in raw if l.get('text')==fs[0].get('text') and overlap(box(l),box(r))>.5]
                line=candidates[0] if len(candidates)==1 else None
        if old_flags-allowed or not line:continue
        desc_text=r.get('description') or ''
        if re.search(r'疑似|可能|待确认|待复核|无法|冲突|不完整',desc_text):continue
        confidence=float(line.get('confidence',0))
        # Lowish confidence for a single integer is accepted only with the
        # independent chamfer angle/scale check already performed by refine_profile.
        if confidence < (.70 if rule=='倒角尺寸界线与斜面角度匹配' else .85):continue
        t=norm(line['text']);m=re.fullmatch(r'(?:(\d+)\s*[xX×]\s*)?(?:[RrDØø⌀Φφ]\s*)?('+NUM+r')',t)
        if not m:continue
        v=dec(str(p.get('value')).removeprefix('Ra '))
        if v is None or dec(m[2])!=v or p.get('quantity')!=int(m[1] or 1):continue
        if typ=='半径' and not re.search(r'[Rr]',t):continue
        if bool(p.get('reference'))!=(rec_rule=='数值两侧独立成对括号'):continue
        if p.get('reference') and not parentheses(im,box(line)):continue
        hi,lo=p.get('upper_deviation'),p.get('lower_deviation')
        if rec_rule in ('旋转小数及同向上下偏差','斜线圆环直径符号及局部偏差证据'):
            if typ=='直径' and diameter_glyph(im,box(line)) is None:continue
            tol=local_stack(im,line,raw,rec_rule=='旋转小数及同向上下偏差')
            if not tol or dec(hi) is None or dec(lo) is None or dec(hi)<dec(lo) or dec(hi)!=dec(tol[0]) or dec(lo)!=dec(tol[1]):continue
            p['upper_limit']=str(v+dec(hi));p['lower_limit']=str(v+dec(lo))
        elif hi is not None or lo is not None:continue
        if typ=='表面粗糙度' and not (roughness(im,box(line),False) or roughness(im,box(line),True)):continue
        if rec_rule=='独立尺寸线及两端箭头' and not arrow_evidence(im,box(line)):continue
        r['resolved_profile_review']={'rule':rule,'previous_status':r.get('status'),'previous_review_state':r.get('review_state'),'previous_preview_rule_status':r.get('preview_rule_status'),'reasons':deepcopy(r.get('reasons') or []),'preview_warnings':deepcopy(r.get('preview_warnings') or []),'parsed_review_reasons':deepcopy(p.get('review_reasons') or []),'ocr_line_id':line['line_id'],'ocr_confidence':confidence,'human_confirmed':False}
        r.update(status='rule_pass',preview_rule_status='rule_pass',review_state='规则通过',needs_human_review=False,reasons=[],preview_warnings=[])
        p['status']='parsed'
        if 'review_reasons' in p:p['review_reasons']=[]
        s['review_preserved']=False
        resolved.append(r['id'])
    if resolved:
        states=Counter(r.get('review_state','未复核') for r in data['items'])
        for key in ('未复核','建议修正预览','建议保留预览','建议未合并','待人工判别','局部证据恢复待复核','规则通过'):
            data['counts'].pop(key,None)
        data['counts'].update(states)
    data['profile_review_report']={'resolved_ids':resolved,'human_confirmed':False,'meaning':'仅解除已有独立证据支持的旧复核提示'}
    return resolved


def refine_stepped_bore(data,image,ocr):
    """Restore a depth only when section walls, diameter and dimension lines agree.
    Generic upright stepped bore, with a horizontal diameter above the opening.
    Never use image name, row number, annotation ID, fixed coordinates or nominal value.
    """
    from decimal import Decimal, InvalidOperation
    from collections import Counter
    rows=data['items']; raw=ocr.get('lines',[])
    im=np.asarray(image.convert('L'))<150
    if list(ocr.get('image_size_px',[]))!=[im.shape[1],im.shape[0]]:return []
    def val(p):
        try:
            v=float(p.get('value'));return v if math.isfinite(v) and v>0 else None
        except (ValueError,TypeError):return None
    def center_of(r):return center(box(r))
    def safe(r):
        return not (r.get('errors') or r.get('inspection_confirmed') or r.get('review_suggestion') or r.get('source_number') is not None or r.get('bbox_scope')!='whole_annotation' or r.get('number_kind') in ('pending','original_conflict','excluded'))
    def segment(vertical,k):
        mask=cv2.morphologyEx(im.astype('uint8'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,k) if vertical else (k,1)))
        _,_,st,_=cv2.connectedComponentsWithStats(mask)
        return [(float(x+w/2),float(y),float(y+h),float(w)) if vertical else (float(y+h/2),float(x),float(x+w),float(h)) for x,y,w,h,_ in _rows(st,5,'stepped bore segments')[1:] if (h if vertical else w)>=k]
    changed=[]
    allowed={'需先确认文字属于尺寸标注，而非编号、标题栏或其他文本','整数尺寸依据邻近尺寸线提升为候选，仍需核对原图','来源OCR已标记待复核','原始OCR标记待复核；语法可解析，保留为尺寸候选'}
    for r in rows:
        p=r['parsed']; old=r.get('recovery_before') or r.get('original_parsed') or {}; geom=p.get('geometry_evidence') or {}
        # Only reconsider the previous depth -> distance fallback; never promote unrelated integers.
        if not safe(r) or p.get('type')!='距离' or old.get('type')!='深度' or p.get('unit')!='mm' or old.get('unit')!='mm' or val(p) is None or val(p)!=val(old) or p.get('reference') or p.get('basic') or p.get('fit') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None or p.get('limit_mode') or p.get('datums') or p.get('modifiers'):continue
        if geom.get('kind')!='nearby_axis_line' or geom.get('orientation')!='vertical_dimension_line':continue
        b=box(r);cx,cy=center(b);sz=min(b[2]-b[0],b[3]-b[1])
        if sz<10:continue
        fs=(r.get('evidence') or {}).get('source_fragments') or []
        if len(fs)!=1:continue
        tokens=[l for l in raw if l.get('text')==fs[0].get('text') and overlap(box(l),b)>.8 and float(l.get('confidence',0))>=.90]
        if len(tokens)!=1:continue
        try:
            if Decimal(norm(tokens[0]['text']))!=Decimal(norm(p['value'])):continue
        except (InvalidOperation,ValueError):continue
        k=max(12,round(.6*sz)); H=segment(False,k); V=segment(True,k)
        tol=max(3,.17*sz)
        def near(a,b,t=tol):return abs(a-b)<=t
        def covers(seq,c,l,h):
            return any(near(x,c) and lo<=l+tol and hi>=h-tol for x,lo,hi,_ in seq)
        matches=[]
        for x,t,u,th in V:
            if not (abs(x-cx)<2*sz and t<cy<u and abs((t+u)/2-cy)<sz and .8*sz<u-t<12*sz):continue
            # Existing nearby-line evidence must locate this actual dimension line.
            rel=geom.get('line_relative_px')
            if not isinstance(rel,(list,tuple)) or len(rel)!=4:continue
            if not near(x,b[0]+rel[0],2*tol) or not near(t,b[1]+rel[1],2*tol) or not near(u-t,rel[3],2*tol):continue
            for dia in rows:
                dp=dia['parsed']; dv=val(dp)
                if dia is r or dia.get('errors') or dia.get('bbox_scope')!='whole_annotation' or dp.get('type')!='直径' or dp.get('unit')!='mm' or not dv or dp.get('reference') or dp.get('basic'):continue
                # The upper diameter label must be above the opening, centered on its axis.
                dx,dy=center_of(dia)
                if not (dy<t and dx>x+sz and t-dy<12*sz):continue
                for yy,L,R,_ in H:
                    if not (dy<yy<t-tol and L<dx<R and abs((L+R)/2-dx)<1.5*sz and L>x+sz):continue
                    scale=(R-L)/dv
                    if abs((u-t)/scale-val(p))>max(.04*val(p),.15):continue
                    if not (covers(V,L,yy,t) and covers(V,R,yy,t) and covers(V,L,t,u) and covers(V,R,t,u)):continue
                    # Both horizontal depth witness lines reach the adjacent solid.
                    if not (covers(H,t,x,L-.35*sz) and covers(H,u,x,L-.35*sz)):continue
                    # Two narrower concentric bore walls start at the shoulder.
                    for l,top,bottom,_ in V:
                        if not (L+tol<l<dx-tol and near(top,u) and bottom>u+sz):continue
                        for rr,top2,bottom2,_ in V:
                            if not (dx+tol<rr<R-tol and near(top2,u) and near(bottom,bottom2,sz) and near((l+rr)/2,(L+R)/2,2*tol)):continue
                            if not (covers(H,u,L,l) and covers(H,u,rr,R)):continue
                            for inner in rows:
                                ip=inner['parsed']; iv=val(ip)
                                if inner in (r,dia) or inner.get('errors') or inner.get('bbox_scope')!='whole_annotation' or ip.get('type')!='直径' or ip.get('unit')!='mm' or ip.get('reference') or not iv or iv>=dv:continue
                                ix,iy=center_of(inner)
                                if not (iy>u and abs((rr-l)/scale-iv)<max(.04*iv,.15)):continue
                                if not any(iy-2*sz<y<iy+4*sz and a<=l+tol and b2>=rr-tol and y>u+sz for y,a,b2,_ in H):continue
                                # Section label under the same axial profile, sourced from OCR.
                                secs=[q['text'].strip() for q in raw if re.fullmatch(r'[A-Z]\s*-\s*[A-Z]',q['text'].strip()) and L<center(box(q))[0]<R and bottom<center(box(q))[1]<bottom+15*sz]
                                if len(set(secs))!=1:continue
                                # Require actual section hatching on both sides of the opening.
                                def hatch(x1,x2):
                                    roi,_,_=crop(im,(x1,t+tol,x2,u-tol))
                                    if roi.shape[0]<10 or roi.shape[1]<5:return False
                                    ed=cv2.HoughLinesP(roi.astype('uint8')*255,1,np.pi/180,max(6,round(.18*sz)),minLineLength=max(7,round(.22*sz)),maxLineGap=3)
                                    return any(abs(a-c)>=3 and abs(b-d)>=3 and .45<abs((b-d)/(a-c))<2.2 for a,b,c,d in _rows(ed,4,'section hatch'))
                                # Narrow wall bands outside the bore; avoid text/arrow regions.
                                if not (hatch(L-.5*sz,L-2) and hatch(R+2,R+.5*sz)):continue
                                matches.append((dia,inner,secs[0],x,t,u,L,R,l,rr,scale))
        if len({(id(q[0]),id(q[1]),q[2]) for q in matches})!=1:continue
        dia,inner,sec,x,t,u,L,R,l,rr,scale=matches[0]
        dp=dia['parsed'];label=re.sub(r'\s+','',sec)+'剖视图中'
        subject=label+'上部直径为'+str(dp['value'])+' mm'
        if dp.get('fit'):subject+='、采用'+str(dp['fit'])+'公差带'
        subject+='的孔，其深度为'
        oldflags=set()
        for obj,key in ((r,'reasons'),(r,'preview_warnings'),(p,'review_reasons'),(old,'review_reasons'),(r.get('evidence') or {},'review_reasons')):
            oldflags.update(obj.get(key) or [])
        if oldflags-allowed:continue
        r['stepped_bore_evidence']={'rule':'轴向深度线与开口、孔底台肩及两级同轴孔径匹配','previous_parsed':deepcopy(p),'previous_description':r.get('description'),'previous_reasons':sorted(oldflags),'dimension_line_px':[x,t,x,u],'outer_bore_walls_px':[L,R],'inner_bore_walls_px':[l,rr],'pixel_per_mm':scale,'ocr_line_id':tokens[0]['line_id'],'human_confirmed':False}
        p.update(type='深度',feature=label+'上部孔深度',description=subject+str(p['value'])+' mm。',status='parsed',review_reasons=[])
        r.update(description=p['description'],status='rule_pass',preview_rule_status='rule_pass',review_state='规则通过',needs_human_review=False,reasons=[],preview_warnings=[])
        changed.append(r['id'])
    if changed:
        for key in ('未复核','建议修正预览','建议保留预览','建议未合并','待人工判别','局部证据恢复待复核','规则通过'):
            data['counts'].pop(key,None)
        data['counts'].update(Counter(r.get('review_state','未复核') for r in rows))
    return changed


def _run_previous(data,image,root,excluded_regions=None):
    print(VERSION + " recover.py 启动；OpenCV " + cv2.__version__, flush=True)
    paths=list((Path(root)/'ocr').glob('*/ocr_result.json'))
    if len(paths)!=1:return {'skipped':'OCR result not unique'}
    region_path=Path(root)/'region'/'ocr'/'result.json'
    if not region_path.is_file():return {'skipped':'OCR region evidence unavailable'}
    # Transactional: do not leave a half-modified result if a rule fails.
    candidate=deepcopy(data)
    try:
        ocr=json.loads(paths[0].read_text(encoding='utf-8-sig'))
        semantic_ocr=deepcopy(ocr)
        if excluded_regions:
            from region_classifier import _section_table_regions; in_table = _section_table_regions().in_table
            ocr['lines']=[l for l in ocr.get('lines',[]) if not in_table(l,excluded_regions)]
        report=recover(candidate,image,ocr,json.loads(region_path.read_text(encoding='utf-8-sig')))
        # Semantic refinement is transactional independently of successful recovery.
        semantic_candidate=deepcopy(candidate)
        try:
            changed=refine_profile(semantic_candidate,image,semantic_ocr)
            passed=resolve_profile_review(semantic_candidate,image,semantic_ocr)
            stepped=refine_stepped_bore(semantic_candidate,image,semantic_ocr)
            changed+=stepped
            passed+=stepped
            report["resolved_review"]=len(passed)
            print(VERSION + " 解除已解决的复核提示：" + str(len(passed)),flush=True)
            candidate=semantic_candidate
            report["semantic_changes"]=len(changed)
            print(VERSION + " 几何语义修正：" + str(len(changed)),flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
            print(VERSION + " 语义整理失败；保留已恢复的候选",flush=True)
    except Exception:
        import traceback
        traceback.print_exc()  # Preserve the exact failing line in run.log.
        raise
    json.dumps(candidate,ensure_ascii=False,allow_nan=False)
    data.clear();data.update(candidate)
    print(VERSION + " 恢复执行完成：候选 " + str(report.get("total", len(data["items"]))), flush=True)
    return report


def _explicit_dimensions(data, root, regions):
    """Recover only fully explicit strings in non-table areas. Do not guess naked integers.
    Keep original textual evidence, mark recovered rows yellow for verification.
    """
    from region_classifier import _section_table_regions; in_table = _section_table_regions().in_table
    from collections import Counter
    source=[]
    for kind,paths in [('pdf',[Path(root)/'pdf'/'text_layer.json']),('ocr',list((Path(root)/'ocr').glob('*/ocr_result.json')))]:
        for path in paths:
            if not path.is_file():continue
            raw=json.loads(path.read_text(encoding='utf-8-sig'))
            if list(raw.get('image_size_px',[]))!=list(data.get('image_size_px',[])):continue
            for l in raw.get('lines',[]):
                if not in_table(l,regions) and (kind=='pdf' or float(l.get('confidence') or 0)>=.80):source.append((kind,l))
    changes=[]
    # Restrict to explicit engineering callouts, not general numbers/part identifiers.
    for kind,l in source:
        t=norm(l.get('text',''))
        from region_classifier import _section_table_regions; _safe_bbox = _section_table_regions().bbox
        b=_safe_bbox(l)
        if b is None:continue
        m=re.fullmatch(r'(?P<label>[\u4e00-\u9fff]{1,18}(?:外径|内径|直径))\s*[:：]\s*[ØΦφ⌀]\s*(?P<v>'+NUM+r')',t)
        q=re.fullmatch(r'(?P<sign>[≤≥])\s*(?P<v>'+NUM+r')\s*[（(](?P<n>[一二三四五六七八九十\d]+)处[）)]',t)
        if not m and not q:continue
        if any(overlap(box(r),b)>.35 for r in data['items'] if r.get('bbox_px')):continue
        if m:
            typ='直径';v=m['v'];qty=1;description=m['label']+'为'+v+'。';limit=None
        else:
            typ='长度';v=q['v'];qty=int(q['n']) if q['n'].isdigit() else dict(zip('一二三四五六七八九十',range(1,11))).get(q['n']);limit='max' if q['sign']=='≤' else 'min'
            if not qty or qty<1:continue
            description=f'共{qty}处，标注长度'+('不得大于' if limit=='max' else '不得小于')+v+'。'
        # Known unit only, never assume a unit from a bare string.
        units={r['parsed'].get('unit') for r in data['items'] if r.get('parsed',{}).get('unit') in ('mm','in')};unit=next(iter(units)) if len(units)==1 else None
        if unit:description=description[:-1]+' '+unit+'。'
        p=dict(type=typ,value=v,unit=unit,quantity=qty,upper_deviation=None,lower_deviation=None,reference=False,basic=False,fit=None,datums=[],modifiers=[],status='parsed',context='dimension',limit_mode=limit,upper_limit=v if limit=='max' else None,lower_limit=v if limit=='min' else None,display_value=None,description=description)
        id=f'C1219-{kind}-{l.get("line_id")}'
        row=dict(id=id,number=None,source_number=None,suggested_new_number=None,evidence={'source_fragments':[l]},original_parsed={},review_suggestion=None,errors=[],reasons=[],preview_warnings=['明确文字标注恢复，需核对定位及单位'],parsed=p,bbox_px=list(b),bbox_scope='whole_annotation',raw_texts=[l['text']],status='review',inspection_role='candidate',inspection_confirmed=False,draw_new=False,needs_human_review=True,preview_rule_status='review',review_state='局部证据恢复待复核',description=description)
        data['items'].append(row);changes.append({'id':id,'text':l['text'],'type':typ,'value':v,'source':kind})
    return changes


def run(data,image,root,source=None):
    from region_classifier import _section_table_regions; find_tables = _section_table_regions().find_tables; filter_rows = _section_table_regions().filter_rows
    import traceback
    candidate=deepcopy(data)
    header_lines=[]
    for path in list((Path(root)/'ocr').glob('*/ocr_result.json'))+[Path(root)/'pdf'/'text_layer.json']:
        if path.is_file():
            raw=json.loads(path.read_text(encoding='utf-8-sig'))
            if list(raw.get('image_size_px',[]))==list(candidate.get('image_size_px',[])):header_lines.extend(raw.get('lines',[]))
    regions=find_tables(image,header_lines)
    n=filter_rows(candidate,regions)
    removed=deepcopy(candidate.get('table_exclusions',[]))
    print(f'{VERSION} 表格区域：{len(regions)} 个单元格；排除 {n} 项候选',flush=True)
    result=_run_previous(candidate,image,root,regions)
    # Explicit textual rescue is enabled only on unnumbered drawings containing
    # identified ruled tables. Other drawings retain the prior algorithms.
    added=[]
    if regions and not any(r.get('source_number') is not None or r.get('bbox_scope')=='unresolved_original_number' or r.get('inspection_confirmed') for r in candidate['items']):
        added=_explicit_dimensions(candidate,root,regions)
    n2=filter_rows(candidate,regions)
    candidate['table_exclusions']=removed+candidate.get('table_exclusions',[])
    report={'version':VERSION,'total':len(candidate['items']),'table_cells':len(regions),'excluded':n+n2,'explicit_recovered':added,'legacy':result}
    candidate['c1219_report']=deepcopy(report)
    # Keep the prior C12.19 result if any new evidence rule fails.
    _industrial_refine = _section_industrial().refine
    industrial_candidate=deepcopy(candidate)
    try:
        industrial_report=_industrial_refine(industrial_candidate,image,root,regions)
        json.dumps(industrial_candidate,ensure_ascii=False,allow_nan=False)
        candidate=industrial_candidate
    except Exception:
        traceback.print_exc()
        industrial_report={'failed':True,'reason':'C12.20 工业标注整理异常，保留原结果'}
    report['industrial']=industrial_report
    candidate, report['additional']=finish_worksheet(candidate,image,root,regions,source)
    from collections import Counter
    counts=candidate.setdefault('counts',{})
    counts['total']=len(candidate['items']); counts['reference']=sum(r.get('inspection_role')=='reference' for r in candidate['items'])
    for key in ('未复核','建议修正预览','建议保留预览','建议未合并','待人工判别','局部证据恢复待复核'):
        counts.pop(key,None)
    counts.update(Counter(r.get('review_state','未复核') for r in candidate['items']))
    report['total']=len(candidate['items'])
    candidate['c1220_report']=report
    print(f'{VERSION} 工业恢复：{industrial_report.get("added",0)} 项；最终候选 {report["total"]}',flush=True)
    json.dumps(candidate,ensure_ascii=False,allow_nan=False)
    data.clear();data.update(candidate)
    print(f'{VERSION} 完成：候选 {len(data["items"])}，排除 {n+n2}，明确标注恢复 {len(added)}',flush=True)
    return report


def finish_worksheet(data,image,root,regions,source=None):
    """Each independent new stage is transactional; a failure cannot damage earlier results."""
    import traceback
    worksheet_extra = _section_worksheet_extra(); from vector_dim import _section_vector_weld; vector_weld = _section_vector_weld(); from validate import _section_semantic_finish; semantic_finish = _section_semantic_finish(); from vector_dim import _section_vector_check; vector_check = _section_vector_check(); from vector_dim import _section_frame_read; frame_read = _section_frame_read()
    report={}
    for name,fn in [('scope',lambda d: semantic_finish.exclude_outside(d,root)),('worksheet',lambda d: worksheet_extra.refine(d,image,root,regions)),('vector',lambda d: vector_weld.refine(d,image,root,regions,source)),('vector_check',lambda d: vector_check.refine(d,image,root,regions,source)),('frame_read',lambda d: frame_read.refine(d,image,root,regions,source))]:
        trial=deepcopy(data)
        try:
            r=fn(trial); json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data=trial; report[name]=r
        except Exception as exc:
            traceback.print_exc();report[name]={'failed':True,'reason':str(exc)}
    return data,report


# C12.25 mandatory final scope gate
_run_before_c1225 = run
def run(data,image,root,source=None):
    result = _run_before_c1225(data,image,root,source=source)
    from region_classifier import _section_output_scope; _apply_scope25 = _section_output_scope().apply
    removed = _apply_scope25(data,image,root)
    audit = {'version':'C12.25','removed':len(removed),'remaining':len(data.get('items',[]))}
    data['c1225_scope'] = audit
    if isinstance(result,dict):
        result['scope_final']=audit
        result['total']=audit['remaining']
    print('C12.25 最终输出范围校验：排除',audit['removed'],'项；保留',audit['remaining'],'项',flush=True)
    return result


# C12.26 numbered evidence supplement
_run_before_c1226 = run
def run(data,image,root,source=None):
    result = _run_before_c1226(data,image,root,source=source)
    from copy import deepcopy as _deepcopy26
    from numbering import _section_numbered_extra; _numbered_apply26 = _section_numbered_extra().apply
    import json as _json26
    trial = _deepcopy26(data)
    report = _numbered_apply26(trial,image,root)
    _json26.dumps(trial,ensure_ascii=False,allow_nan=False)
    scope = trial.get('c1225_scope')
    if not isinstance(scope,dict) or scope.get('version') != 'C12.25':
        raise RuntimeError('C12.25 范围校验记录缺失，不能继续')
    scope['remaining'] = len(trial.get('items',[]))
    scope['supplement_removed'] = len(report.get('scope_removed',[]))
    data.clear(); data.update(trial)
    if isinstance(result,dict):
        result['numbered_extra'] = report
        result['total'] = len(data.get('items',[]))
        result['scope_final'] = data['c1225_scope']
    return result

# C12.27 vector numbered evidence gate
_run_before_c1227 = run
def run(data,image,root,source=None):
    result = _run_before_c1227(data,image,root,source=source)
    import copy as _copy27, json as _json27
    from vector_dim import _section_vector_numbered; _vector27 = _section_vector_numbered().apply
    trial = _copy27.deepcopy(data)
    report = _vector27(trial,image,root,source)
    _json27.dumps(trial,ensure_ascii=False,allow_nan=False)
    if (trial.get('c1225_scope') or {}).get('version')!='C12.25' or (trial.get('c1226_numbered') or {}).get('version')!='C12.26':
        raise RuntimeError('C12.25/C12.26 累计规则记录缺失')
    trial['c1225_scope']['remaining']=len(trial.get('items',[]))
    trial['c1225_scope']['vector_supplement_removed']=len(report.get('scope_removed',[]))
    data.clear();data.update(trial)
    if isinstance(result,dict):
        result['version']=VERSION
        result['vector_numbered']=report
        result['total']=len(data.get('items',[]))
        result['scope_final']=data['c1225_scope']
    return result

# C12.28 conservative recovery and engineering wording
_run_before_c1228 = run
def run(data,image,root,source=None):
    result = _run_before_c1228(data,image,root,source=source)
    import copy as _copy28, json as _json28
    from validate import _section_finish_review; _finish28 = _section_finish_review().apply
    trial=_copy28.deepcopy(data)
    audit=_finish28(trial,root,source)
    _json28.dumps(trial,ensure_ascii=False,allow_nan=False)
    if (trial.get('c1227_vector') or {}).get('version')!='C12.27' or (trial.get('c1225_scope') or {}).get('version')!='C12.25':
        raise RuntimeError('累计范围或原编号校验记录缺失')
    trial['c1225_scope']['remaining']=len(trial['items'])
    trial['c1225_scope']['finish_removed']=len(audit['excluded'])
    data.clear();data.update(trial)
    if isinstance(result,dict):
        result['version']=VERSION;result['total']=len(data['items']);result['c1228_finish']=audit;result['scope_final']=data['c1225_scope']
    print('C12.28 语义及范围整理：修正',len(audit['changes']),'排除',len(audit['excluded']),'保守区域恢复',audit['fallback'],flush=True)
    return result

# C12.29 numbered geometry evidence supplement
_run_before_c1229 = run
def run(data,image,root,source=None):
    result=_run_before_c1229(data,image,root,source=source)
    import copy as _copy29, json as _json29
    from numbering import _section_numbered_finish; _nf29 = _section_numbered_finish().apply
    from region_classifier import _section_output_scope; _scope29 = _section_output_scope().apply
    trial=_copy29.deepcopy(data)
    audit=_nf29(trial,image,root,source=source,scope=_scope29)
    _json29.dumps(trial,ensure_ascii=False,allow_nan=False)
    trial['c1225_scope']['remaining']=len(trial['items'])
    data.clear();data.update(trial)
    if isinstance(result,dict):
        result['version']=VERSION;result['total']=len(data['items']);result['c1229_numbered']=audit;result['scope_final']=data['c1225_scope']
    print('C12.29 原编号及完整标注恢复：修正',len(audit['changed']),'新增',len(audit['added']),flush=True)
    return result

# C12.30 full-set evidence refinement
_run_before_c1230 = run
def run(data,image,root,source=None):
    result=_run_before_c1230(data,image,root,source=source)
    import copy as _copy30,json as _json30,traceback as _trace30
    _refine30 = _section_full_refine().apply
    trial=_copy30.deepcopy(data)
    try:
        audit=_refine30(trial,image,root,source=source)
        _json30.dumps(trial,ensure_ascii=False,allow_nan=False)
        trial['c1225_scope']['remaining']=len(trial['items'])
        data.clear();data.update(trial)
    except Exception:
        audit={'version':'C12.30','error':_trace30.format_exc(),'preserved_previous':True}
        data['c1230_finish']=audit
        print('C12.30 新增模块异常；保留前版结果，需核对日志：',audit['error'],flush=True)
    if isinstance(result,dict):
        result['version']=VERSION;result['total']=len(data['items']);result['c1230_finish']=audit;result['scope_final']=data.get('c1225_scope')
    print('C12.30 全集证据校验：', '回退' if audit.get('error') else '完成',flush=True)
    return result

# C12.31 vector axis proof
_run_before_c1231 = run
def run(data,image,root,source=None):
    result=_run_before_c1231(data,image,root,source=source)
    import copy as _copy31,json as _json31,traceback as _trace31
    from vector_dim import _section_axis_finish; _axis31 = _section_axis_finish().apply
    trial=_copy31.deepcopy(data)
    try:
        audit=_axis31(trial,image,root,source=source)
        _json31.dumps(trial,ensure_ascii=False,allow_nan=False)
        trial['c1225_scope']['remaining']=len(trial['items'])
        data.clear();data.update(trial)
    except Exception:
        audit={'version':'C12.31','error':_trace31.format_exc(),'preserved_previous':True}
        data['c1231_axis']=audit
        print('C12.31 矢量尺寸补充异常，保留前版：',audit['error'],flush=True)
    if isinstance(result,dict):
        result['version']=VERSION;result['total']=len(data['items']);result['c1231_axis']=audit;result['scope_final']=data.get('c1225_scope')
    print('C12.31 矢量尺寸：新增',len(audit.get('added',[])),'独立核实',len(audit.get('verified',[])),'冲突拒绝',len(audit.get('rejected',[])),flush=True)
    return result

# C12.32 independent engineering evidence
_run_before_c1232 = run
def run(data,image,root,source=None):
    result=_run_before_c1232(data,image,root,source=source)
    import copy as _copy32,json as _json32,traceback as _trace32
    from validate import _section_evidence_finish; _finish32 = _section_evidence_finish().apply
    trial=_copy32.deepcopy(data)
    try:
        audit=_finish32(trial,image,root,source=source)
        _json32.dumps(trial,ensure_ascii=False,allow_nan=False)
        if 'c1225_scope' in trial:trial['c1225_scope']['remaining']=len(trial['items'])
        data.clear();data.update(trial)
    except Exception:
        audit={'version':'C12.32','error':_trace32.format_exc(),'preserved_previous':True}
        data['c1232_evidence']=audit
        print('C12.32 证据合并异常，保留原结果：',audit['error'],flush=True)
    if isinstance(result,dict):
        result['version']=VERSION;result['total']=len(data['items']);result['c1232_evidence']=audit;result['scope_final']=data.get('c1225_scope')
    print('C12.32：新增',len(audit.get('added',[])),'排除',len(audit.get('removed',[])),'原号关联',len(audit.get('linked',[])),'描述优化',len(audit.get('wording',[])),flush=True)
    return result

# C12.33 independent angle verification
_run_before_c1233 = run
def run(data,image,root,source=None):
    result=_run_before_c1233(data,image,root,source=source)
    import copy as _copy33,json as _json33,traceback as _trace33
    try:
        from vector_dim import _section_angle_finish; _angles33 = _section_angle_finish().apply
        trial=_copy33.deepcopy(data)
        audit=_angles33(trial,root,source)
        _json33.dumps(trial,ensure_ascii=False,allow_nan=False)
        data.clear();data.update(trial)
    except Exception:
        audit={'version':'C12.33','error':_trace33.format_exc(),'preserved_previous':True}
        data['c1233_angles']=audit
        print('C12.33 角度校验异常：',audit['error'],flush=True)
    if isinstance(result,dict):result['version']=VERSION;result['c1233_angles']=audit;result['total']=len(data['items'])
    print('C12.33 独立角度校验：',len(audit.get('changed',[])),flush=True)
    return result

# C12.34 final independent proof
_run_before_c1234=run
def run(data,image,root,source=None):
    result=_run_before_c1234(data,image,root,source=source)
    import copy,json,traceback
    try:
        from validate import _section_final_check; apply = _section_final_check().apply
        trial=copy.deepcopy(data);audit=apply(trial,image,root,source)
        json.dumps(trial,ensure_ascii=False,allow_nan=False)
        if 'c1225_scope' in trial:trial['c1225_scope']['remaining']=len(trial['items'])
        data.clear();data.update(trial)
    except Exception:
        audit={'version':'C12.34','error':traceback.format_exc(),'preserved_previous':True};data['c1234_final']=audit
        print('C12.34 校验失败，保留原结果：',audit['error'],flush=True)
    if isinstance(result,dict):result.update(version=VERSION,total=len(data['items']),c1234_final=audit,scope_final=data.get('c1225_scope'))
    print('C12.34：新增',len(audit.get('added',[])),'修正',len(audit.get('changed',[])),'排除',len(audit.get('removed',[])),'描述',len(audit.get('wording',[])),flush=True)
    return result


# C12.35 local multi-evidence accuracy
_run_before_c1235=run
def run(data,image,root,source=None):
    result=_run_before_c1235(data,image,root,source=source)
    import copy,json,traceback
    try:
        _finish35 = _section_accuracy_finish().apply
        trial=copy.deepcopy(data)
        audit=_finish35(trial,image,root,source=source)
        json.dumps(trial,ensure_ascii=False,allow_nan=False)
        if 'c1225_scope' in trial:
            trial['c1225_scope']['remaining']=len(trial['items'])
        data.clear()
        data.update(trial)
    except Exception:
        audit={'version':'C12.35','error':traceback.format_exc(),'preserved_previous':True}
        data['c1235_accuracy']=audit
        print('C12.35 准确率校验异常，保留原结果：',audit['error'],flush=True)
    if isinstance(result,dict):
        result.update(version=VERSION,total=len(data['items']),c1235_accuracy=audit,scope_final=data.get('c1225_scope'))
    print('C12.35：补检',len(audit.get('added',[])),'修正',len(audit.get('changed',[])),'去重',len(audit.get('removed',[])),'原号恢复',len(audit.get('linked',[])),'未决原号',len(audit.get('unresolved',[])),flush=True)
    return result


# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 industrial.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_industrial():
    """C12.20: conservative engineering-callout recovery for ruled work sheets.
Uses observed OCR/PDF strings and local image geometry. No drawing IDs, answers,
reference files or fixed page coordinates. Retains review flags for new evidence.
"""
    from collections import Counter
    from copy import deepcopy
    from pathlib import Path
    import json, re, math
    import cv2
    import numpy as np
    from region_classifier import _section_table_regions; in_table = _section_table_regions().in_table; bbox = _section_table_regions().bbox; filter_rows = _section_table_regions().filter_rows

    VERSION='C12.20'
    N=r'\d+(?:[.,]\d+)?'
    D='ØøΦφ∅⌀Ф'
    def norm(t):return str(t).strip().replace('−','-').replace('–','-').replace('，',',').replace('：',':').replace('×','x')
    def val(t):return str(t).replace(',','.')
    def mid(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def union(*bs):return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def groups(x,gap=2):
        return [g for g in np.split(x,np.where(np.diff(x)>gap)[0]+1) if len(g)]
    def crop(g,b):
        h,w=g.shape;x,y,X,Y=map(round,b);x=max(0,x);y=max(0,y);X=min(w,X);Y=min(h,Y)
        return g[y:Y,x:X],x,y

    def axis_dimension(g,b,vertical=False):
        """Thin gray line plus two thick arrow heads, not a text-only inference.
    Allows short dimensions with outward-facing arrows and long span dimensions.
    """
        if vertical:
            h=g.shape[0];q=axis_dimension(np.rot90(g,k=3),(h-b[3],b[0],h-b[1],b[2]))
            if q:
                q['orientation']='vertical';q['line_px']=[q['line_px'][1],h-q['line_px'][0],q['line_px'][3],h-q['line_px'][2]]
            return q
        x,y,X,Y=b;s=max(8,Y-y);cx=(x+X)/2
        if X-x>8*s:return None
        h,w=g.shape
        # Text may touch the baseline; include a small overlap. The search is bounded in y.
        for yy in sorted(range(max(4,round(Y-.16*s)),min(h-4,round(Y+.65*s)+1)),key=lambda v:abs(v-Y)):
            for run in groups(np.flatnonzero(g[yy]<230),3):
                if len(run)<max(14,1.7*s):continue
                L,R=int(run[0]),int(run[-1]);span=R-L
                if not L-1.2*s<=cx<=R+1.2*s or span> .85*w:continue
                if len(run)/max(1,span)<.78:continue
                rad=max(2,min(5,round(.17*s)))
                lo=max(0,L-2);hi=min(w,R+3)
                dark=(g[yy-rad:yy+rad+1,lo:hi]<165).sum(0)
                peaks=[p+lo for p in groups(np.flatnonzero(dark>=3),2) if max(3,round(.11*s))<=len(p)<=1.1*s]
                # Both arrowheads must lie on the same line and have ink on both sides.
                heads=[]
                for p in peaks:
                    p0,p1=int(p[0]),int(p[-1]);patch=g[yy-rad:yy+rad+1,p0:p1+1]<165
                    if patch[:rad].sum()<2 or patch[rad+1:].sum()<2:continue
                    heads.append((p0,p1))
                opts=[]
                for i,a in enumerate(heads):
                    for c in heads[i+1:]:
                        if c[0]-a[1]<.35*s:continue
                        left=(a[0]+a[1])/2;right=(c[0]+c[1])/2
                        if left-.0*s<=cx<=right+.0*s:score=abs((left+right)/2-cx)/max(s,right-left)
                        elif min(abs(cx-left),abs(cx-right))<2.8*s:score=1+min(abs(cx-left),abs(cx-right))/s
                        else:continue
                        # Dimension ends have witness lines (one or both). Reject arbitrary text underlines.
                        def witness(head):
                            p0,p1=head
                            for xx in range(max(0,p0-round(.65*s)),min(w,p1+round(.65*s)+1)):
                                for z in (g[max(0,yy-round(2.0*s)):yy-2,xx],g[yy+3:min(h,yy+round(2.0*s)),xx]):
                                    if len(z)>=max(6,.65*s) and np.count_nonzero(z<230)>=.65*len(z):return True
                            return False
                        if not (witness(a) and witness(c)):continue
                        opts.append((score,left,right))
                if opts:
                    _,l,r=min(opts);return {'orientation':'horizontal','line_px':[L,yy,R,yy],'arrow_centers':[l,r]}
        return None

    def weld_triangle(g,b):
        """Find a right-triangle weld sign to the left of quantity × length."""
        x,y,X,Y=b;s=max(8,Y-y)
        a,ox,oy=crop(g,(x-2.3*s,y-.4*s,x+.2*s,Y+.8*s))
        if not a.size:return None
        ls=cv2.HoughLinesP((a<225).astype('uint8')*255,1,np.pi/180, max(5,round(.20*s)),minLineLength=max(5,round(.32*s)),maxLineGap=4)
        if ls is None:return None
        seg=np.asarray(ls).reshape(-1,4).astype(float);seg[:,[0,2]]+=ox;seg[:,[1,3]]+=oy
        # A vertical leg, a descending diagonal and a horizontal baseline share corners.
        for u,v,U,V in seg:
            if abs(U-u)>.18*s or abs(V-v)<.35*s:continue
            top=np.array([(u+U)/2,min(v,V)]);bottom=np.array([(u+U)/2,max(v,V)])
            if not x-2*s<top[0]<x-.12*s:continue
            for c,d,C,E in seg:
                if C<c:c,d,C,E=C,E,c,d
                if not .45< (E-d)/max(.1,C-c)<1.8 or C-c<.25*s:continue
                if np.linalg.norm(np.array([c,d])-top)>.25*s or abs(E-bottom[1])>.25*s:continue
                for i,j,I,J in seg:
                    if abs(j-J)<.14*s and abs((j+J)/2-bottom[1])<.22*s:
                        L,R=round(bottom[0]),round(C); yy=round(bottom[1]); strip=g[max(0,yy-2):yy+3,L:R+1]
                        if strip.size and np.mean((strip<230).any(axis=0))>=.80:
                            return [float(top[0]),float(top[1]),float(C),float(E)]
        # Thin/anti-aliased vector triangles sometimes split the diagonal into short
        # Hough segments. Check pixel support along the complete expected triangle.
        ink=(a<233).astype('uint8'); dil=cv2.dilate(ink,np.ones((3,3),np.uint8));
        for xx in range(a.shape[1]):
            if not x-2*s < xx+ox < x-.10*s:continue
            for rr in groups(np.flatnonzero(ink[:,xx]),2):
                if not .35*s<=len(rr)<=1.10*s:continue
                t0,t1=int(rr[0]),int(rr[-1]);height=t1-t0
                if height<5:continue
                for width in range(max(4,round(.68*height)),round(1.4*height)+1):
                    if xx+width>=a.shape[1]:continue
                    if not .0<=x-(ox+xx+width)<=1.3*s:continue
                    xp=np.arange(xx,xx+width+1);yp=np.rint(t0+(xp-xx)*height/width).astype(int)
                    if dil[yp,xp].mean()<.88 or dil[t1,xp].mean()<.88:continue
                    # The triangle interior is empty, unlike a thick leader arrow.
                    interior=[]
                    for i in range(xx+3,xx+width-2):
                        y0=round(t0+(i-xx)*height/width)+3
                        if y0<t1-2:interior.extend(ink[y0:t1-2,i].tolist())
                    if interior and np.mean(interior)<.20:return [float(xx+ox),float(t0+oy),float(xx+width+ox),float(t1+oy)]
        return None

    def concentric_frame(g,b):
        """Only repair O...A when two nested round outlines and the frame are visible."""
        x,y,X,Y=b;s=Y-y
        a,ox,oy=crop(g,(x-.25*s,y-.25*s,x+1.25*s,Y+.25*s))
        if not a.size:return False
        contours,hier=cv2.findContours((a<220).astype('uint8'),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:return False
        circles=[]
        for c in contours:
            xx,yy,w,h=cv2.boundingRect(c);area=cv2.contourArea(c);per=cv2.arcLength(c,True)
            if .30*s<w<1.05*s and .30*s<h<1.05*s and .75<w/h<1.3 and per and 4*math.pi*area/(per*per)>.66:
                circles.append((xx+w/2,yy+h/2,w,h))
        return any(abs(p[0]-q[0])<.10*s and abs(p[1]-q[1])<.10*s and 1.4<p[2]/q[2]<2.8 for p in circles for q in circles)

    def diameter_prefix(g,b):
        """0/Ø ambiguity: first glyph must have two enclosed halves or diagonal slash evidence."""
        x,y,X,Y=b;s=Y-y
        a,ox,oy=crop(g,(x-.12*s,y-.1*s,x+.95*s,Y+.12*s))
        if not a.size:return False
        for thr in (170,210,235):
            m=(a<thr).astype('uint8');cs,hi=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            if hi is not None:
                for i,c in enumerate(cs):
                    xx,yy,w,h=cv2.boundingRect(c)
                    if not (.28*s<w<.95*s and .5*s<h<1.2*s):continue
                    holes=[cv2.contourArea(z) for k,z in enumerate(cs) if hi[0,k,3]==i]
                    if len([z for z in holes if z>max(3,.025*s*s)])>=2:return True
            # Some vector fonts render slash disconnected from ring: independent steep stroke in glyph.
            ls=cv2.HoughLinesP(m*255,1,np.pi/180,max(5,round(s*.25)),minLineLength=max(7,round(s*.6)),maxLineGap=2)
            if ls is not None:
                for u,v,U,V in np.asarray(ls).reshape(-1,4):
                    if .18*s<abs(U-u)<.7*s and abs(V-v)>.52*s and (U-u)*(V-v)<0 and max(u,U)<.85*s:return True
        return False

    def read_sources(root,size):
        rows=[]
        for kind,paths in [('ocr',list((Path(root)/'ocr').glob('*/ocr_result.json'))),('pdf',[Path(root)/'pdf'/'text_layer.json'])]:
            for path in paths:
                if not path.is_file():continue
                obj=json.loads(path.read_text(encoding='utf-8-sig'))
                if list(obj.get('image_size_px',[]))!=list(size):continue
                for l in obj.get('lines',[]):
                    if bbox(l):rows.append((kind,l))
        return rows

    def worksheet_zone(rows):
        # Detect semantic headers, not filenames/page percentages. If absent, leave existing pipeline untouched.
        def find(label):return [bbox(l) for _,l in rows if label in str(l.get('text',''))]
        top=find('总时间');bottom=find('主要组成件');right=find('本工作单元表还适')
        if not find('工作单元表') or not top or not bottom or not right:return None
        a=max(b[3] for b in top);z=min(b[1] for b in bottom);r=min(b[0] for b in right)
        return (0,a,r,z) if z>a and r>0 else None

    def refine(data,image,root,regions):
        rows=read_sources(root,data.get('image_size_px',[]));zone=worksheet_zone(rows)
        if not zone:return {'skipped':'no work-sheet header evidence','added':0,'changed':0}
        if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('bbox_scope')=='unresolved_original_number' for r in data.get('items',[])):return {'skipped':'numbered or confirmed drawing','added':0,'changed':0}
        g=np.asarray(image.convert('L'));x,y,X,Y=zone
        def inside(b):return x<=mid(b)[0]<=X and y<=mid(b)[1]<=Y
        raw=[(k,l) for k,l in rows if inside(bbox(l)) and not in_table(l,regions) and (k=='pdf' or float(l.get('confidence') or 0)>=.80)]
        raw.sort(key=lambda q:(q[0]!='pdf',-float(q[1].get('confidence',1))))
        items=data['items'];changes=[];added=0
        units={r.get('parsed',{}).get('unit') for r in items if r.get('parsed',{}).get('unit') in ('mm','in')}
        unit=next(iter(units)) if len(units)==1 else None
        # User's engineering default is mm; mark as assumed, never auto-confirm a row on that basis.
        assumed=unit is None and not units;unit=unit or ('mm' if assumed else None);u=(' '+unit) if unit else ''
        def update(k,l,typ,value,description,why,*,geom=None,bb=None,extra=None,allow=(),only_new=False):
            nonlocal added
            b=bbox(l);bb=bb or b
            if not inside(b) or in_table({'bbox_px':bb,'text':l['text']},regions):return
            ms=[r for r in items if bbox(r) and ov(b,bbox(r))>.50]
            if len(ms)>1:return
            row=ms[0] if ms else None
            if row is not None:
                if only_new or row.get('inspection_confirmed') or row.get('source_number') is not None or row.get('review_suggestion') or row.get('errors'):return
                old=row['parsed']
                if old.get('basic') or old.get('reference') or old.get('components') or old.get('datums') or old.get('modifiers'):return
                if str(old.get('value')) not in (str(value),*map(str,allow)):return
                if old.get('type')==typ and row.get('description')==description:return
                before=deepcopy(old)
            else:
                before={};row={'id':f'C1220-{k}-{l.get("line_id")}', 'number':None,'source_number':None,'suggested_new_number':None,'evidence':{},'original_parsed':{},'review_suggestion':None,'errors':[],'reasons':[],'preview_warnings':[]};items.append(row);added+=1
            p=deepcopy(before) if before else dict(upper_deviation=None,lower_deviation=None,lower_limit=None,upper_limit=None,limit_mode=None,reference=False,basic=False,fit=None,datums=[],modifiers=[],through=False,feature=None,quantity=1)
            p.update(type=typ,value=str(value),unit=unit,context='dimension',status='parsed',display_value=None,description=description)
            if extra:p.update(extra)
            row.setdefault('c1220_before',before);row.setdefault('evidence',{});row['evidence']['industrial_fragment']={'source':k,'line_id':l.get('line_id'),'text':l['text'],'bbox_px':list(b),'geometry':geom};row['evidence'].setdefault('source_fragments',[{'source':k,'line_id':l.get('line_id'),'text':l['text'],'bbox_px':list(b),'confidence':l.get('confidence')}])
            row.update(parsed=p,bbox_px=list(bb if not before else union(bb,bbox(row))),bbox_scope='whole_annotation',raw_texts=list(dict.fromkeys(row.get('raw_texts',[])+[l['text']])),description=description,status='review',inspection_role='candidate',preview_rule_status='review',review_state='局部证据恢复待复核',needs_human_review=True,inspection_confirmed=False)
            row['preview_warnings']=list(dict.fromkeys((row.get('preview_warnings') or [])+[why+'；需核对原图']+(['按项目默认毫米显示，单位待核对'] if assumed else [])))
            changes.append({'id':row['id'],'type':typ,'value':str(value),'reason':why,'source':k})
        for k,l in raw:
            t=norm(l['text']);b=bbox(l)
            # Named evaluation area and limit are one geometric tolerance, not separate diameter.
            m=re.fullmatch(r'['+D+r']\s*('+N+r')\s*(.{1,18}?)平面度\s*:\s*[≤≦]\s*('+N+r')',t)
            if m:
                area,label,v=map(val,m.groups());update(k,l,'平面度',v,f'{label}在直径{area}{u}范围内的平面度不得超过{v}{u}。','文字明确给出评价范围及平面度上限',extra={'limit_mode':'max','upper_limit':v,'evaluation_diameter':area});continue
            m=re.fullmatch(r'([\u4e00-\u9fff]{1,20}(?:宽度|长度|外径|内径|直径))\s*:\s*(?:['+D+r']\s*)?('+N+r')(?:\s*-\s*('+N+r'))?',t)
            if m:
                label,a,z=m.groups();a=val(a);z=val(z) if z else None
                # A nominal diameter is not rescued when glyph or trailing tolerance is ambiguous.
                if label.endswith(('外径','内径','直径')) and not re.search('['+D+']',t):continue
                typ='宽度' if label.endswith('宽度') else ('长度' if label.endswith('长度') else '直径');v=a+'–'+z if z else a
                natural=label[:-2]+'的'+label[-2:]
                update(k,l,typ,v,f'{natural}为{a}{"～"+z if z else ""}{u}。','图形区中文工程标注',extra={'limit_mode':'range','lower_limit':a,'upper_limit':z} if z else None);continue
            m=re.fullmatch(r'(\d+)\s*[xX]\s*('+N+r')',t)
            if m:
                tri=weld_triangle(g,b)
                if tri:
                    n,v=m.groups();v=val(v);update(k,l,'焊缝长度',v,f'图示{n}处角焊缝的单处标注长度为{v}{u}。','角焊缝三角符号与数量×长度组合',bb=union(b,tri),geom={'weld_triangle':tri},extra={'quantity':int(n),'fit':None,'feature':'角焊缝'},allow=(n,))
                continue
            m=re.fullmatch(r'[O0○]\s*('+N+r')\s*([A-Z])',t)
            if m and concentric_frame(g,b):
                v,a=m.groups();v=val(v);update(k,l,'同心度',v,f'图示圆形轮廓相对于基准{a}的同心度公差为{v}{u}。','同心圆符号与数值、基准组合',extra={'datums':[a],'context':'gdt'});continue
            m=re.fullmatch(r'0([1-9]\d*(?:[.,]\d+)?)',t)
            if m and diameter_prefix(g,b):
                geom=axis_dimension(g,b)
                if geom:
                    v=val(m[1]);update(k,l,'直径',v,f'图示圆形轮廓的直径为{v}{u}。','直径斜线圆环及尺寸线证据',geom=geom);continue
            # Internal spaces between digits are a common OCR segmentation artifact.
            # Require line evidence even for clean text; no inference from a bare number.
            s=re.sub(r'(?<=\d)\s+(?=\d)','',t)
            if not re.fullmatch(r'(?:[1-9]\d+|[1-9]\d*[.,]\d+)',s):continue
            geom=axis_dimension(g,b) or (axis_dimension(g,b,True) if b[3]-b[1]>b[2]-b[0] else None)
            if geom:
                v=val(s);update(k,l,'距离',v,f'图示位置的定位距离为{v}{u}。','尺寸线与成对箭头、尺寸界线一致',geom=geom,only_new=True)
        # Use observed drawing titles to describe placement. Do not parse the excluded table's values.
        headings=[]
        for k,l in raw:
            t=norm(l['text']);b=bbox(l)
            if '打磨' in t and '焊缝尺寸' in t and len(t)>12:headings.append(b)
        # A title may be OCR-truncated; only associate it to its own following view.
        for k,l in raw:
            if '打磨' in l['text'] and '焊尺寸' in l['text'] and len(l['text'])>12:headings.append(bbox(l))
        if headings:
            headings.sort(key=lambda b:b[1]);views=[]
            for b in headings:
                if not views or abs(mid(b)[1]-mid(views[-1])[1])>max(12,b[3]-b[1]):views.append(b)
            for j,hb in enumerate(views):
                lo=hb[3];hi=views[j+1][1] if j+1<len(views) else zone[3]
                local=[r for r in items if bbox(r) and lo<mid(bbox(r))[1]<hi]
                lines=[]
                for r in local:
                    p=r['parsed'];b=bbox(r);text=norm(' '.join(r.get('raw_texts',[])))
                    if p.get('type') not in ('长度','距离') or r.get('inspection_confirmed') or r.get('review_suggestion') or r.get('errors') or not re.fullmatch(N+r'(?:±'+N+r')?',text.replace(' ','')):continue
                    e=(r.get('evidence') or {}).get('industrial_fragment') or {};ev=e.get('geometry') or axis_dimension(g,b)
                    if ev and ev.get('orientation')=='horizontal':
                        a,c=ev['arrow_centers'];lines.append((r,a,c))
                if not lines:continue
                # The widest dimension spanning the other measured regions is a total-length candidate.
                widest=max(lines,key=lambda z:z[2]-z[1]);r,a,c=widest
                has_total=len(lines)>=3 and all(a<=q[1]+20 and c>=q[2]-20 for q in lines) and c-a>1.5*max((q[2]-q[1] for q in lines if q[0] is not r),default=1)
                tag=('上方视图' if j==0 else '下方视图') if len(views)==2 else '图示视图'
                for r,a,c in lines:
                    p=r['parsed'];v=str(p['value']);old=r.get('description','')
                    if has_total and r is widest[0]:p['type']='长度';new=f'{tag}中跨越其余尺寸区段的总长度为{v}{u}。'
                    else:
                        p['type']='距离';new=f'{tag}中焊缝打磨位置的定位距离为{v}{u}'
                        if p.get('upper_deviation') is not None:new+=f'，上偏差为{p["upper_deviation"]}{u}'
                        if p.get('lower_deviation') is not None:new+=f'，下偏差为{p["lower_deviation"]}{u}'
                        new+='。'
                    if new!=old:r['description']=p['description']=new;changes.append({'id':r['id'],'reason':'图形区工序标题及尺寸线关联'})
        # Nearby explicit noun in the graphic area supports a more natural description.
        for r in items:
            p=r['parsed'];b=bbox(r)
            if r.get('review_suggestion') or r.get('errors') or not b or p.get('type')!='长度' or p.get('limit_mode')!='range' or not p.get('lower_limit') or not p.get('upper_limit'):continue
            for k,l in raw:
                q=bbox(l);s=norm(l['text']).rstrip(',')
                if re.fullmatch(r'[\u4e00-\u9fff]{2,12}内腔',s) and ov(b,q)>.10:
                    r['description']=p['description']=f'{s}的标注长度为{p["lower_limit"]}～{p["upper_limit"]}{u}。';changes.append({'id':r['id'],'reason':'邻近图面内腔说明'});break
        # Improve only generic descriptions where exact callout supplies all fields.
        for r in items:
            if not bbox(r) or not inside(bbox(r)) or r.get('inspection_confirmed') or r.get('source_number') is not None or r.get('errors') or r.get('review_suggestion'):continue
            p=r['parsed'];s=r.get('description','');v=str(p.get('value',''));q=p.get('quantity') or 1
            if p.get('type')=='长度' and p.get('limit_mode') in ('min','max') and q>1 and re.search(r'共\d+处，标注长度',s):
                new=f'图示{q}处长度均不得'+('超过' if p['limit_mode']=='max' else '小于')+v+u+'。'
            elif p.get('type')=='长度' and p.get('limit_mode')=='range' and p.get('lower_limit') and p.get('upper_limit') and s.startswith('长度应在'):
                new=f'图示长度为{p["lower_limit"]}～{p["upper_limit"]}{u}。'
            elif p.get('type')=='长度' and p.get('upper_deviation') is not None and p.get('lower_deviation') is not None and s.startswith('长度为'):
                new=f'图示定位长度为{v}{u}，上偏差为{p["upper_deviation"]}{u}，下偏差为{p["lower_deviation"]}{u}。'
            elif p.get('type')=='直径' and s.startswith('直径为'):
                new=f'图示圆形轮廓的直径为{v}{u}'
                if p.get('upper_deviation') is not None:new+=f'，上偏差为{p["upper_deviation"]}{u}'
                if p.get('lower_deviation') is not None:new+=f'，下偏差为{p["lower_deviation"]}{u}'
                new+='。'
            else:continue
            if new!=s:
                r['description']=p['description']=new
                if assumed:r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+['按项目默认毫米显示，单位待核对']))
                changes.append({'id':r['id'],'reason':'保守描述自然化'})
        if assumed:
            changed_ids={c['id'] for c in changes}
            for r in items:
                if r['id'] in changed_ids:
                    r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+['按项目默认毫米显示，单位待核对']));r['preview_rule_status']='review';r['needs_human_review']=True
        removed_before=deepcopy(data.get('table_exclusions',[]));removed=filter_rows(data,regions);data['table_exclusions']=removed_before+data.get('table_exclusions',[])
        return {'added':added,'changed':len(changes)-added,'changes':changes,'excluded':removed,'total':len(data['items'])}
    return _MergedNamespace(**locals())


# ===== 原 worksheet_extra.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_worksheet_extra():
    """C12.21: recover explicit worksheet dimension strings with location evidence.
Only semantic worksheet headers activate these rules. No filename or reference lookup.
Keep unresolved OCR, unknown tolerances, and provisional geometry yellow.
"""
    from copy import deepcopy
    from pathlib import Path
    from decimal import Decimal, InvalidOperation
    import re, json, math
    import numpy as np
    import cv2
    read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone; axis_dimension = _section_industrial().axis_dimension; bbox = _section_industrial().bbox; mid = _section_industrial().mid; union = _section_industrial().union; ov = _section_industrial().ov; weld_triangle = _section_industrial().weld_triangle; norm = _section_industrial().norm; val = _section_industrial().val; N = _section_industrial().N
    from region_classifier import _section_table_regions; in_table = _section_table_regions().in_table
    VERSION='C12.21'


    def canonical(t):
        return re.sub(r'\s+', '', norm(t)).replace('（','(').replace('）',')').replace('−','-').replace('º','°').replace('′',"'")


    def geom(g,b):
        # A rotated text box has to agree with the actual direction of the dimension.
        x,y,X,Y=b
        vertical=Y-y>1.3*(X-x)
        a=axis_dimension(g,b,vertical)
        if a:return a
        # Thin gray CAD vectors may have little dark ink; increase contrast only for
        # the geometry check, never modify the original image/coordinates.
        g2=np.clip(255-3*(255-g.astype(np.int16)),0,255).astype('uint8')
        return axis_dimension(g2,b,vertical)


    def symbol_to_right(g,b):
        """Right-triangle adjacent to a weld size, sharing its reference baseline.
    Do not infer a weld from just a small number or a leader line.
    """
        x,y,X,Y=b;s=max(8,Y-y)
        for off in (.65,1.,1.35,1.7,2.1):
            f=(X+off*s,y,X+(off+1)*s,Y)
            tri=weld_triangle(g,f)
            if tri and X-.15*s<tri[0]<X+1.2*s and abs(tri[3]-Y)<.55*s:
                return tri
        return None


    def parsed(t):
        """Only closed, unambiguous syntaxes. Never convert + to ± or guess missing digits."""
        t=canonical(t)
        m=re.fullmatch(r'中心线([上下]):('+N+r')±('+N+r')',t)
        if m:
            side,a,b=m.groups();return {'kind':'距离','value':val(a),'tol':val(b),'subject':'标注位置至中心线'+('上方' if side=='上' else '下方')+'的竖直距离','explicit':True}
        m=re.fullmatch(r'([\u4e00-\u9fff]{2,14})的包角([>≥<≤])('+N+r')°',t)
        if m:
            label,sign,a=m.groups();return {'kind':'角度','value':val(a),'sign':sign,'subject':label+'的包角','explicit':True,'unit':'°'}
        m=re.fullmatch(r'(?:(缓冲座|弹簧座|弹簧板座|弹座):|:)?('+N+r')(°)?±('+N+r')(°|\')?',t)
        if m:
            label,a,degree,b,tunit=m.groups();kind='角度' if degree else '距离';unit='°' if degree else 'mm'
            if tunit and not degree:return None
            # Truncated nouns are not silently reconstructed as a specific component.
            if label=='弹座':label=None
            return {'kind':kind,'value':val(a),'tol':val(b),'tol_unit':tunit or unit,'unit':unit,'subject':(label+'的角度' if degree else label+'的定位尺寸') if label else ('图示标注的角度' if degree else '图示位置的定位距离'),'explicit':bool(label and degree),'named':bool(label)}
        m=re.fullmatch(r'\(('+N+r')(?:-('+N+r'))?\)',t)
        if m:
            a,b=m.groups();return {'kind':'距离','value':val(a)+('–'+val(b) if b else ''),'reference':True,'range':(val(a),val(b)) if b else None,'subject':'图示位置的参考距离','explicit':bool(b)}
        m=re.fullmatch(r'('+N+r')-('+N+r')',t)
        if m:
            a,b=m.groups()
            if Decimal(val(a))<Decimal(val(b)):return {'kind':'距离','value':val(a)+'–'+val(b),'range':(val(a),val(b)),'subject':'图示位置的距离'}
        m=re.fullmatch(r'\(?([LM]\d?)\)?',t)
        if m and t.count('(')==t.count(')'):
            return {'kind':'长度','value':m[1],'variable':True,'reference':t.startswith('('),'subject':'图示长度变量'}
        return None


    def model_pair(t):
        # Model numbers themselves are not values. Require the paired reference on the same dimension line.
        t=norm(t).strip().replace('（','(').replace('）',')')
        m=re.fullmatch(r'[\[(]\s*(\d{2,5}\s*/\s*\d{2,5})\s*(?::\s*|\s+)('+N+r')\s*[\])]',t)
        return (m[1].replace(' ',''),val(m[2])) if m else None


    def refine(data,image,root,regions,extra_rows=()):
        rows=read_sources(root,data.get('image_size_px',[]));zone=worksheet_zone(rows)
        if not zone:return {'skipped':'no worksheet headers','added':0,'changes':[]}
        if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('bbox_scope')=='unresolved_original_number' for r in data.get('items',[])):return {'skipped':'numbered/confirmed drawing','added':0,'changes':[]}
        g=np.asarray(image.convert('L')); x,y,X,Y=zone
        def inside(b):
            # Allow a label which straddles the header boundary, but never text within a ruled cell.
            cx,cy=mid(b);return x<=cx<=X and y-max(5,.65*(b[3]-b[1]))<=cy<=Y
        raw=[]
        for k,l in rows+list(extra_rows):
            b=bbox(l)
            if not b or not inside(b) or in_table(l,regions):continue
            if k!='pdf' and float(l.get('confidence') or 0)<.80:continue
            raw.append((k,l))
        raw.sort(key=lambda q:(q[0]!='pdf',-float(q[1].get('confidence') or 0)))
        # Do not silently choose one of two high-confidence readings that disagree at the same location.
        def conflict(l,spec):
            for k,o in raw:
                if o is l or ov(bbox(l),bbox(o))<.80:continue
                v=parsed(o.get('text',''))
                if v and (v['value']!=spec['value'] or v.get('tol')!=spec.get('tol')):
                    if not (v.get('variable') and spec.get('variable')):return True
            return False
        changes=[]; added=0;items=data['items']
        def setrow(k,l,spec,why,geometry=None,b=None,fragments=None):
            nonlocal added
            b=b or bbox(l);p0=spec
            if not b or not inside(b) or in_table({'bbox_px':b,'text':l['text']},regions):return
            matches=[r for r in items if bbox(r) and ov(b,bbox(r))>.55]
            if len(matches)>1:return
            r=matches[0] if matches else None
            if r:
                p=r['parsed'];old=str(p.get('value',''))
                if r.get('errors') or r.get('review_suggestion') or r.get('inspection_confirmed') or r.get('source_number') is not None or p.get('basic') or p.get('fit') or p.get('datums') or p.get('modifiers') or p.get('components'):return
                if old!=str(spec['value']):
                    # Existing OCR may strip parentheses or contain the lower limit of a range;
                    # no arbitrary replacement of a conflicting nominal value.
                    if not (spec.get('variable') and canonical(old)==canonical(spec['value']) or spec.get('range') and old in spec['range'] or spec.get('model_pair') and old in spec['model_pair']):return
                if spec.get('tol') is not None:
                    t=Decimal(spec['tol'])
                    for field,sign in [('upper_deviation',1),('lower_deviation',-1)]:
                        if p.get(field) is not None:
                            try:
                                if Decimal(str(p[field]).replace('°','').replace("'",''))!=sign*t:return
                            except InvalidOperation:return
                if r.get('profile_semantics') or r.get('stepped_bore_semantics'):return
                # Preserve specific, existing descriptions and correct quantities.
                if not spec.get('variable') and not spec.get('reference') and not spec.get('model_pair') and not spec.get('weld') and not spec.get('explicit') and p.get('type') not in ('长度','距离','高度','宽度','待确认'):return
                if not spec.get('variable') and not spec.get('reference') and not spec.get('model_pair') and not spec.get('weld') and not spec.get('explicit') and not spec.get('named') and not r.get('description','').startswith(('长度','距离','高度','图示','两尺寸','共1处')):return
                # A new generic distance must not replace a specific width/height, or a weld callout.
                if not any(spec.get(q) for q in ('variable','reference','model_pair','weld','explicit','named')) and p.get('type') not in ('长度','距离','待确认'):return
                if p.get('reference') and not spec.get('reference'):return
                oldp=deepcopy(p)
            else:
                oldp={};r=dict(id=f'C1221-{k}-{l.get("line_id")}',number=None,source_number=None,suggested_new_number=None,evidence={},original_parsed={},review_suggestion=None,errors=[],reasons=[],preview_warnings=[]);items.append(r);added+=1
            p=deepcopy(oldp) if oldp else dict(quantity=1,upper_deviation=None,lower_deviation=None,lower_limit=None,upper_limit=None,limit_mode=None,reference=False,basic=False,fit=None,datums=[],modifiers=[],through=False,feature=None)
            v=str(spec['value']);kind=spec['kind'];unit=spec.get('unit','mm');u='°' if unit=='°' else ' mm';subject=spec['subject'];reference=bool(spec.get('reference'))
            if spec.get('variable'):
                desc=subject+'为'+v+'，图中未给出具体数值。';unit=None
            elif spec.get('model_pair'):
                desc='图示位置的参考距离：'+ '；'.join(f'适用型号{model}时为{value} mm' for model,value in spec['pairs'])+'。'
            elif spec.get('sign'):
                desc=subject+{'>' :'大于','≥':'不小于','<':'小于','≤':'不超过'}[spec['sign']]+v+u+'。'
            else:
                desc=subject+'为'+v.replace('–','～')+u
                if spec.get('tol') is not None:
                    tu=spec.get('tol_unit',unit);du='°' if tu=='°' else ('′' if tu=="'" else ' mm');desc+='，公差为±'+spec['tol']+du
                desc+='。'
            if spec.get('weld') and spec.get('quantity'):
                desc=f'图示{spec["quantity"]}处角焊缝的焊脚尺寸均为{v} mm。'
            p.update(type=kind,value=v,unit=unit,context='dimension',status='parsed',reference=reference,description=desc,display_value='('+v+')' if reference else None)
            if spec.get('tol') is not None:
                tol=spec['tol'];suffix='°' if spec.get('tol_unit')=='°' else ('′' if spec.get('tol_unit')=="'" else '')
                p.update(upper_deviation='+'+tol+suffix,lower_deviation='-'+tol+suffix,limit_mode=None)
                if not suffix:
                    p['lower_limit']=str(Decimal(v)-Decimal(tol));p['upper_limit']=str(Decimal(v)+Decimal(tol))
            if spec.get('range'):
                a,c=spec['range'];p.update(limit_mode='range',lower_limit=a,upper_limit=c)
            if spec.get('sign'):
                p.update(limit_mode='min' if spec['sign'] in ('>','≥') else 'max',lower_limit=v if spec['sign'] in ('>','≥') else None,upper_limit=v if spec['sign'] in ('<','≤') else None)
                p['display_value']=spec['sign']+v
            if spec.get('variable'):p.update(fit=None,upper_deviation=None,lower_deviation=None,lower_limit=None,upper_limit=None,limit_mode=None)
            if spec.get('quantity'):p['quantity']=spec['quantity']
            if spec.get('weld'):p['feature']='角焊缝'
            if spec.get('model_pair'):p['model_dimensions']=[{'models':m,'value':v} for m,v in spec['pairs']]
            # Don't keep a stale comparison bound when a variable has replaced a wrongly parsed thread.
            desc_before=r.get('description');
            if oldp and oldp==p and desc_before==desc:return
            r.setdefault('c1221_before',oldp);r.setdefault('evidence',{})['worksheet_evidence']={'source':k,'rule':why,'geometry':geometry,'fragments':fragments or [l]}
            r['evidence'].setdefault('source_fragments',fragments or [l]);r.update(parsed=p,bbox_px=list(b if not oldp else union(b,bbox(r))),bbox_scope='whole_annotation',raw_texts=list(dict.fromkeys(r.get('raw_texts',[])+[t['text'] for t in (fragments or [l])])),description=desc,status='review',inspection_role='reference' if reference else 'candidate',preview_rule_status='review',review_state='局部证据恢复待复核',needs_human_review=True,inspection_confirmed=False)
            r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+[why+'；需核对原图']))
            changes.append({'id':r['id'],'type':kind,'value':v,'before':desc_before,'after':desc,'rule':why,'new':not bool(oldp)})
        # Explicit complete symmetric tolerances, references and dimensions.
        for k,l in raw:
            spec=parsed(l['text']); b=bbox(l)
            if not spec or conflict(l,spec):continue
            a=geom(g,b)
            # A complete named text is a separate engineering callout; a bare ± label
            # still needs reliable OCR, position, and (unless already a candidate) local lines.
            existing=any(bbox(r) and ov(b,bbox(r))>.55 for r in items)
            score=1.0 if k=='pdf' else float(l.get('confidence') or 0)
            # A tolerance with full grammar on a graphic-only worksheet is strong evidence;
            # prevent ambiguous OCR split tokens and keep low-confidence recovery yellow.
            if spec.get('variable'):
                if not a:continue
            elif spec.get('reference') and spec.get('range'):
                if score<.94:continue
            elif spec.get('explicit'):
                if score<.90:continue
            elif spec.get('named') and spec.get('tol'):
                if score<.90 and not a:continue
            elif not (a or existing or spec.get('tol') and score>=.94):continue
            # A new range without reference or explicit grammar still needs two arrows.
            if spec.get('range') and not spec.get('reference') and not (a or existing):continue
            if spec.get('variable'):spec['subject']='图示长度变量'
            setrow(k,l,spec,'图形区域完整尺寸语法'+('与尺寸线相符' if a else '，保留文字证据'),a)
        # Complete two-line model-dependent references, only when aligned and both values observed.
        candidates=[(k,l,model_pair(l['text'])) for k,l in raw];candidates=[z for z in candidates if z[2]]
        used=set()
        for k,l,pair in candidates:
            if l['line_id'] in used:continue
            b=bbox(l);h=b[3]-b[1];opts=[]
            for K,L,P in candidates:
                if L is l or P[0]==pair[0]:continue
                c=bbox(L);dy=mid(c)[1]-mid(b)[1];dx=abs(mid(c)[0]-mid(b)[0])
                if .55*h<dy<2.2*h and dx<1.2*h and min(b[2],c[2])-max(b[0],c[0])>.55*min(b[2]-b[0],c[2]-c[0]):opts.append((K,L,P))
            if len(opts)!=1:continue
            K,L,P=opts[0];values=[pair[1],P[1]];spec={'kind':'距离','value':'/'.join(values),'model_pair':values,'pairs':[pair,P],'reference':True,'subject':'图示位置的参考距离'}
            setrow(k,l,spec,'同一标注位置的两组型号参考尺寸',b=union(b,bbox(L)),fragments=[l,L]);used.update((l['line_id'],L['line_id']))
        # Numeric weld size to the left of an actual triangle. Tail counts require an
        # independently read integer aligned to the fork. Never count a part balloon.
        for k,l in raw:
            t=canonical(l['text']);b=bbox(l)
            if not re.fullmatch(N,t) or not 0 < Decimal(val(t)) <= 100:continue
            if any(o is not l and ov(b,bbox(o))>.65 and len(canonical(o.get('text','')))>len(t)+2 and not re.fullmatch(N,canonical(o.get('text',''))) for _,o in raw):continue
            tri=symbol_to_right(g,b)
            if not tri:continue
            s=max(8,b[3]-b[1]);tails=[]
            for K,L in raw:
                if L is l or not re.fullmatch(r'[1-9]\d?',canonical(L['text'])):continue
                q=bbox(L);cx,cy=mid(q)
                if tri[2]+s<cx<tri[2]+5*s and abs(cy-tri[3])<1.2*s:tails.append((K,L))
            # Do not guess count if tail OCR absent. A weld size remains useful alone.
            spec={'kind':'焊脚尺寸','value':val(t),'weld':True,'subject':'图示角焊缝的焊脚尺寸'}
            setrow(k,l,spec,'数值与相邻角焊缝三角符号及基线相符',{'triangle':tri},b=union(b,tri))
        data['worksheet21_report']={'added':added,'changes':changes,'total':len(items)}
        return data['worksheet21_report']
    return _MergedNamespace(**locals())


# ===== 原 full_refine.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_full_refine():
    """C12.30: conservative full-dataset engineering evidence refinement.
No reference files, source-specific values or drawing-name rules are used at runtime.
"""
    import copy,json,math,re,os
    from pathlib import Path
    from collections import Counter
    from decimal import Decimal
    import numpy as np
    from numbering import _section_numbered_finish; box = _section_numbered_finish().box; center = _section_numbered_finish().center; overlap = _section_numbered_finish().overlap; gap = _section_numbered_finish().gap; union = _section_numbered_finish().union; dec = _section_numbered_finish().dec; parsed = _section_numbered_finish().parsed; update = _section_numbered_finish().update; describe = _section_numbered_finish().describe; compact = _section_numbered_finish().compact; raw_rows = _section_numbered_finish().raw_rows; parse_token = _section_numbered_finish().parse_token; frame_candidates = _section_numbered_finish().frame_candidates; char_lines = _section_numbered_finish().char_lines; get = _section_numbered_finish().get
    from region_classifier import _section_table_regions; find_tables = _section_table_regions().find_tables; contains = _section_table_regions().contains
    from region_classifier import _section_output_scope; table_hit = _section_output_scope().table_hit
    from validate import _section_finish_review; protected = _section_finish_review().protected; view_labels = _section_finish_review().view_labels; get_view = _section_finish_review().get_view; tolerance = _section_finish_review().tolerance
    read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone
    VERSION='C12.30'
    N=r'\d+(?:\.\d+)?'

    def protected_page(data):
        rows=data.get('items',[])
        return bool(rows) and all(protected(r) for r in rows)

    def all_texts(raw):
        for l in raw:
            yield l
            for a in l.get('ocr_alternatives',[]):
                if box(a) and overlap(box(l),box(a))>.50:yield dict(a,origin='ocr',parent_text=l.get('text'))

    def is_same(a,b):return a.get('type')==b.get('type') and all(a.get(k)==b.get(k) for k in ('value','upper_deviation','lower_deviation','fit','limit_mode','reference','basic'))

    def actual_arrow_pairs(page,zone):
        from vector_dim import arrow_paths
        seg,arr=arrow_paths(page,zone);out=[]
        if not len(seg):return out
        for i,(x,d,h) in enumerate(arr):
            if max(abs(d))<.998:continue
            u=np.array([1.,0.]) if abs(d[0])>.998 else np.array([0.,-1.]);v=np.array([-u[1],u[0]])
            for y,e,k in arr[i+1:]:
                if np.dot(d,e)>-.995 or not .8<h/k<1.25 or abs(np.dot(y-x,v))>.09*h:continue
                a,b=sorted((0.,float(np.dot(y-x,u))));H=(h+k)/2
                if b-a<.7*H or b-a>450:continue
                if any(a+.2*H<np.dot(z-x,u)<b-.2*H and abs(np.dot(z-x,v))<.12*H for z,_,_ in arr):continue
                tr=(seg-x)@np.stack([u,v],axis=1);lo=tr.min(axis=1);hi=tr.max(axis=1)
                mask=(np.abs(tr[:,:,1]).max(axis=1)<.12*H)&((hi-lo)[:,0]>.2*H)
                intervals=sorted((max(a,l),min(b,r)) for l,r in zip(lo[mask,0],hi[mask,0]) if r>a and l<b)
                end=a;covered=0.
                for l,r in intervals:
                    if r>end:covered+=max(0,r-max(end,l));end=max(end,r)
                if covered/(b-a)<.74:continue
                out.append((x,u,v,a,b,H))
        return out

    def arrow_match(b,pairs,scale):
        a=np.asarray(b)/scale;x,y,X,Y=a;corners=np.array([[x,y],[x,Y],[X,y],[X,Y]]);opts=[]
        for origin,u,v,L,R,H in pairs:
            pts=(corners-origin)@np.stack([u,v],axis=1);lo=pts.min(axis=0);hi=pts.max(axis=0);w,h=hi-lo;c=(lo+hi)/2
            if not .55*H<h<5.5*H or w<.18*h or w>20*h:continue
            if not -.15*h<=-hi[1]<=1.8*h or lo[1]>-.25*h:continue
            if not (L-.22*h<=c[0]<=R+.22*h or R-L<5*h and min(abs(c[0]-L),abs(c[0]-R))<3.0*h):continue
            if w>R-L+6*h:continue
            score=abs(c[0]-(L+R)/2)/max(R-L,h)+.15*abs(hi[1])/h
            opts.append((score,'水平' if abs(u[0])>.9 else '竖直',origin.tolist(),(origin+R*u).tolist(),(origin+L*u).tolist()))
        if not opts:return None
        opts.sort(key=lambda q:q[0]);return opts[0]

    def worksheet_apply(data,root,source,regions,raw):
        report={'added':[],'changed':[]};zone=worksheet_zone(read_sources(root,data['image_size_px']))
        if not zone or not source or Path(source).suffix.lower()!='.pdf' or any(r.get('source_number') is not None for r in data['items']):return report
        import fitz
        meta=Path(root)/'pdf'/'text_layer.json'
        if not meta.is_file():return report
        with fitz.open(source) as doc:
            page=doc[int(get(meta).get('page_number',1))-1];w,h=data['image_size_px'];sx,sy=w/page.rect.width,h/page.rect.height
            if page.rotation or abs(sx/sy-1)>.015:return report
            scale=np.array([sx,sy,sx,sy]);pairs=actual_arrow_pairs(page,np.array(zone)/scale)
        if not pairs:return report
        candidates=[]
        for l in all_texts(raw):
            b=box(l);s=compact(l.get('text',''));conf=float(l.get('confidence') or (1 if l.get('origin')=='pdf' else 0));x,y=center(b)
            if not zone[0]<x<zone[2] or not zone[1]<y<zone[3] or table_hit(b,regions) or conf<.92:continue
            m=re.fullmatch(r'('+N+r')±('+N+r')',s);ref=re.fullmatch(r'\(('+N+r')(?:-('+N+r'))?\)',s);var=re.fullmatch(r'[LM]\d?',s);single=re.fullmatch(N,s)
            if not any((m,ref,var,single)):continue
            evidence=arrow_match(b,pairs,scale)
            if not evidence:continue
            if single and len(s)<2:continue
            # A scalar must not be a truncated token in the same region as a longer or contradictory annotation.
            p=parsed('距离',m[1] if m else ref[1] if ref else s,unit='mm')
            if m:
                p.update(upper_deviation='+'+m[2],lower_deviation='-'+m[2],upper_limit=str(Decimal(m[1])+Decimal(m[2])),lower_limit=str(Decimal(m[1])-Decimal(m[2])))
            if ref:
                if ref[2]:p.update(value=ref[1]+'–'+ref[2],limit_mode='range',lower_limit=ref[1],upper_limit=ref[2])
                p.update(reference=True,display_value='('+str(p['value'])+')')
            if var:p.update(type='长度',unit=None,display_value=s)
            if any(overlap(b,box(o))>.55 for o in data['items'] if box(o)):continue
            if any(re.search(r'[A-KN-Z]|[°ØR]',compact(o.get('text','')),re.I) and overlap(b,box(o))>.6 and len(compact(o.get('text','')))>len(s) for o in raw if box(o)):continue
            # Bare number and variable require an observed whole line, not just an OCR alternative.
            if (single or var) and l.get('parent_text') is not None and compact(l['parent_text'])!=s:continue
            candidates.append(dict(p=p,b=b,raw=[l['text']],reason='完整OCR文字＋PDF尺寸线及成对箭头',quality=3 if m or ref else 2,detail={'arrow':evidence,'confidence':conf}))
        # Deduplicate overlapping readings and reject unresolved competing values, preferring explicit tolerances only over same nominal value.
        for c in sorted(candidates,key=lambda q:-q['quality']):
            b,p=c['b'],c['p'];others=[o for o in candidates if o is not c and overlap(b,o['b'])>.60]
            if any(o['p']['value']!=p['value'] or o['p'].get('upper_deviation')!=p.get('upper_deviation') and o['quality']>=c['quality'] for o in others):continue
            if any(box(r) and overlap(b,box(r))>.45 for r in data['items']):continue
            r=update(None,None,c);r['id']='C1230-W-'+str(round(b[0]))+'-'+str(round(b[1]));r['bbox_scope']='whole_annotation';r['evidence']['axis_dimension']=c['detail'];r['parsed']['reference']=p['reference']
            subject='图中'+c['detail']['arrow'][1]+'方向的'
            if re.fullmatch(r'[LM]\d?',str(p['value'])):s=subject+'尺寸以变量'+str(p['value'])+'表示，图中未给出具体数值。'
            else:s=subject+('参考距离' if p['reference'] else '距离')+'为'+str(p['value']).replace('–','～')+' mm'+tolerance(p,' mm')+'。'
            r['description']=r['parsed']['description']=s;data['items'].append(r);report['added'].append({'id':r['id'],'value':p['value'],'description':s,'bbox':b})
        return report

    def explicit_spec(t):
        s=compact(t);m=re.fullmatch(r'(?:(\d+)[xX×])?([ØR])?('+N+r')(?:([+-]'+N+r'))?\(?([Hh]\d+)\)?',s)
        if m:
            q,pre,val,tol,fit=m.groups();p=parsed('直径',val,quantity=int(q or 1),fit=fit,display_value='Ø'+val+' '+fit)
            if tol and (fit.startswith('h') and tol.startswith('-') or fit.startswith('H') and tol.startswith('+')):
                p.update(upper_deviation=tol if fit[0]=='H' else '0',lower_deviation=tol if fit[0]=='h' else '0')
            return p,not bool(pre)
        m=re.fullmatch(r'([Ø])?('+N+r')([Hh]\d+)\(([+-]'+N+r')\)?',s)
        if m:
            pre,val,fit,tol=m.groups()
            if (fit[0]=='H' and tol[0]=='+') or (fit[0]=='h' and tol[0]=='-'):
                return parsed('直径',val,fit=fit,upper_deviation=tol if fit[0]=='H' else '0',lower_deviation=tol if fit[0]=='h' else '0',display_value='Ø'+val+' '+fit),not bool(pre)
        m=re.fullmatch(r'([ØR])?('+N+r')(?:MM)?',s,re.I)
        if m and (m[1] or s.upper().endswith('MM')):
            return parsed('直径' if m[1]=='Ø' else '半径' if m[1] else '长度',m[2],display_value=(m[1] or '')+m[2]),False
        return None

    def strict_dia(image,b):
        # Closed slashed circle must be visible at the start of the annotation,
        # allowing OCR to omit the leading glyph. Test both text directions.
        import cv2
        a=np.asarray(image.convert('L'));x,y,X,Y=map(round,b)
        def check(g,bb):
            x,y,X,Y=map(int,bb);h=Y-y
            if h<8:return False
            c=g[max(0,y-int(.15*h)):min(g.shape[0],Y+int(.15*h)),max(0,x-int(.9*h)):min(g.shape[1],x+int(.42*h))]
            if not c.size:return False
            ink=(c<180).astype('uint8');cs,hi=cv2.findContours(ink,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            if hi is None:return False
            for i,z in enumerate(cs):
                xx,yy,w,hh=cv2.boundingRect(z)
                if not .26*h<w<1.2*h or not .43*h<hh<1.25*h:continue
                holes=[cv2.contourArea(t) for j,t in enumerate(cs) if hi[0,j,3]==i]
                if len([v for v in holes if v>max(2,.018*h*h)])>=2:return True
            return False
        if Y-y>1.4*(X-x):
            # text can run from bottom to top or top to bottom
            g=np.rot90(a,k=3);hh=a.shape[0];return check(g,[hh-Y,x,hh-y,X]) or check(np.rot90(a),[y,a.shape[1]-X,Y,a.shape[1]-x])
        return check(a,[x,y,X,Y])

    def numbered_apply(data,image,root,regions,raw):
        out={'added':[],'changed':[]};npth=Path(root)/'number'/'result.json'
        if not npth.is_file():return out
        links=[m for m in get(npth).get('original_links',[]) if m.get('number') is not None and box(m)];rows=data['items']
        if not links:return out
        cands=[]
        for l in all_texts(raw):
            b=box(l);s=compact(l.get('text',''));conf=float(l.get('confidence') or (1 if l.get('origin')=='pdf' else 0))
            if conf<.90 or table_hit(b,regions) or any(overlap(b,box(m))>.7 for m in links):continue
            spec=explicit_spec(l['text']);priority=4
            if spec:
                p,need=spec
                if need and not strict_dia(image,b):continue
            else:
                r=parse_token(l['text']);priority=3
                if not r:continue
                p,_=r
                if p['type'] in ('长度','距离') and (s.startswith('.') or p.get('limit_mode') and not p.get('reference') or not p.get('upper_deviation') and not p.get('reference')):continue
            if p.get('fit') and p.get('upper_deviation') is not None and p.get('lower_deviation') is not None:
                v=dec(p['value']);p.update(upper_limit=str(v+dec(p['upper_deviation'])),lower_limit=str(v+dec(p['lower_deviation'])))
            cands.append(dict(p=p,b=b,raw=[l['text']],reason='完整尺寸语法、独立编号轮廓及局部空间匹配',quality=priority,detail={'confidence':conf}))
        for m in links:
            num=str(m['number']).lstrip('0');mb=box(m);h=mb[3]-mb[1]
            if len([l for l in links if str(l['number']).lstrip('0')==num])!=1:continue
            olds=[r for r in rows if r.get('source_number') is not None and str(r['source_number']).lstrip('0')==num]
            if len(olds)>1 or any(protected(r) for r in olds):continue
            old=olds[0] if olds else None;opts=[]
            for c in cands:
                b,p=c['b'],c['p'];g=gap(mb,b)/h
                if g>1.65 or overlap(mb,b)>.3:continue
                if any(o is not m and gap(box(o),b)/(box(o)[3]-box(o)[1])+.16<g for o in links):continue
                if any(r is not old and box(r) and overlap(box(r),b)>.62 for r in rows):continue
                if old:
                    q=old['parsed']
                    if q.get('datums') or q.get('modifiers') or q.get('components') or q.get('fit') or q.get('basic') or q.get('type') not in ('长度','距离','高度','宽度','厚度','深度','直径','半径','角度','待确认'):continue
                    if q.get('limit_mode') and q.get('limit_mode')!=p.get('limit_mode') or bool(q.get('reference'))!=bool(p.get('reference')) or int(q.get('quantity') or 1)>int(p.get('quantity') or 1):continue
                    if any(q.get(k) is not None and q.get(k)!=p.get(k) for k in ('upper_deviation','lower_deviation')):continue
                    if p.get('type') in ('长度','距离') and q.get('type') not in ('长度','距离','待确认'):continue
                    if is_same(p,q) or p.get('type') in ('长度','距离') and q.get('type') in ('长度','距离') and all(p.get(k)==q.get(k) for k in ('value','upper_deviation','lower_deviation','reference','limit_mode')):continue
                    if overlap(b,box(old))<.55:continue
                    if q.get('value')!=p.get('value') and not(p.get('fit') and p.get('upper_deviation') is not None and q.get('type')=='长度' and not q.get('upper_deviation')):continue
                    if q.get('upper_deviation') is not None and p.get('upper_deviation') is None:continue
                score=g-.18*c['quality']+.1*abs(center(mb)[0]-center(b)[0])/max(h,b[2]-b[0],1)
                opts.append((score,c))
            unique=[]
            for sc,c in sorted(opts,key=lambda z:z[0]):
                if any(is_same(c['p'],v['p']) and overlap(c['b'],v['b'])>.65 for _,v in unique):continue
                unique.append((sc,c))
            if not unique or len(unique)>1 and unique[1][0]-unique[0][0]<.28:continue
            c=unique[0][1];p=c['p'];r=update(old,m,c)
            if p.get('fit'):
                r['description']=r['parsed']['description']='所指圆柱面的直径为'+str(p['value'])+' mm，公差带代号为'+p['fit']+tolerance(p,' mm')+'。'
            if old:
                rows[rows.index(old)]=r;out['changed'].append({'number':m['number'],'before':old['parsed'],'after':r['parsed']})
            else:
                if any(x['id']==r['id'] for x in rows):continue
                rows.append(r);out['added'].append({'number':m['number'],'parsed':r['parsed'],'bbox':r['bbox_px']})
        return out

    def wording_finish(data,raw):
        labels=view_labels(raw);changes=[]
        for r in data['items']:
            if protected(r):continue
            p=r['parsed'];s=r.get('description','');before=s
            # Replace only ambiguity wording and tautological plural constructions;
            # preserve specific engineering descriptions and all numeric fields.
            s=s.replace('疑似圆孔','圆形轮廓')
            s=re.sub(r'(\d+)处所指圆弧半径均为',r'所指\1处圆弧的半径均为',s)
            s=s.replace('图示位置的定位距离','图中标注的定位距离')
            s=re.sub(r'共1处，','',s)
            s=s.replace('两尺寸界线之间的距离','所标注的距离')
            if s.startswith(('图中所标注的','图中标注的','所标注的','所指','该处')):
                v=get_view(box(r),labels,data['image_size_px'])
                if v:s=re.sub(r'^(?:图中|该处)?(?=所标注|标注|所指|被测)',v,s,count=1)
            if p.get('type')=='角度' and p.get('upper_deviation') and p.get('lower_deviation'):
                a,b=dec(p['upper_deviation']),dec(p['lower_deviation'])
                if a is not None and b is not None and a==-b and a>0 and '上下偏差的绝对值均为' in s:s=re.sub(r'上下偏差的绝对值均为[^。；，]+','公差为±'+str(p['upper_deviation']).lstrip('+').rstrip('°')+'°',s)
            if before!=s:
                r['description']=p['description']=s;changes.append({'id':r['id'],'before':before,'after':s})
        return changes

    def apply(data,image,root,source=None):
        root=Path(root);report={'version':VERSION,'worksheet':{'added':[],'changed':[]},'numbered':{'added':[],'changed':[]},'wording':[],'excluded':[]}
        data['c1230_finish']=report
        if protected_page(data):report['protected_page']=True;return report
        raw=raw_rows(root,data['image_size_px']);regions=find_tables(image,raw)
        if os.getenv('CAD_DEEP_OCR','0')=='1' and not any(r.get('source_number') is not None for r in data['items']):
            zone=worksheet_zone(read_sources(root,data['image_size_px']))
            limits=_selection_ocr_bounds(root)
            if zone and limits:
                zone=[max(zone[0],limits[0]),max(zone[1],limits[1]),min(zone[2],limits[2]),min(zone[3],limits[3])]
                if zone[2]-zone[0]<20 or zone[3]-zone[1]<20:zone=None
            if zone:
                from ocr_engine import _section_deep_scan; scan = _section_deep_scan().scan
                meta=root/'pdf'/'text_layer.json'
                page_number=int(get(meta).get('page_number',1)) if meta.is_file() else 1
                extra,audit=scan(image,zone,raw,root,source,page_number)
                raw.extend(extra);report['deep_scan']={k:v for k,v in audit.items() if k!='observations'}
                print('C12.30 局部补扫：',audit['passes'],'轮，独立新读数',audit['accepted'],'，异常',len(audit['errors']),flush=True)

        # Exclude explicit marking text or dimensions contained in marking instruction lines;
        # retain ordinary geometry dimensions, surface texture symbols and context notes.
        marking=re.compile(r'字符(?:高度|深度)|字(?:高|深)|刻字|标识字符|character\s+height|character\s+depth|schrifth[oö]he|schrift(?:tiefe|zeichen)|\b(?:marking|lettering)\b',re.I)
        keep=[]
        for r in data['items']:
            if protected(r):keep.append(r);continue
            p=r['parsed'];b=box(r);s=' '.join(str(t) for t in r.get('raw_texts',[]))+' '+r.get('description','')
            if b and (table_hit(b,regions) or p.get('type') in ('字符高度','字符深度','凹入深度','凸出高度') and marking.search(s) or any(box(l) and contains(box(l),b) and marking.search(str(l.get('text',''))) for l in raw)):
                report['excluded'].append({'id':r['id'],'item':copy.deepcopy(r),'reason':'表格或字符标识加工说明不输出'});continue
            keep.append(r)
        data['items']=keep
        report['worksheet']=worksheet_apply(data,root,source,regions,raw)
        report['numbered']=numbered_apply(data,image,root,regions,raw)
        report['wording']=wording_finish(data,raw)
        rows=data['items'];c=data.setdefault('counts',{});c.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows));c.update(Counter(r.get('review_state','未复核') for r in rows))
        return report
    return _MergedNamespace(**locals())


# ===== 原 accuracy_finish.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_accuracy_finish():
    """C12.35: conservative local evidence reconciliation before bubble numbering.

No drawing names, expected answers or fixed page coordinates. Never assigns a
different original inspection number, and never promotes a row to human-approved.
"""
    from collections import Counter, defaultdict
    from decimal import Decimal, InvalidOperation
    from pathlib import Path
    import copy, json, math, re, statistics, unicodedata
    VERSION = "C12.35"
    N = r"(?:\d+(?:\.\d+)?|\.\d+)"
    BAD = {"title_revision","drawing_border","technical_note","other_metadata","table_cell","view_label","boundary_review","duplicate_fragment"}
    GENERIC = {"长度","距离","高度","宽度","厚度"}

    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8-sig"))

    def box(r):
        b=r.get("bbox_px")
        if not isinstance(b,(list,tuple)) or len(b)!=4: return None
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in b):return None
        return list(b) if b[2]>b[0] and b[3]>b[1] else None

    def area(b):return (b[2]-b[0])*(b[3]-b[1])
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def inter(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    def ov(a,b):return inter(a,b)/min(area(a),area(b))
    def ratio(a,b):return min(area(a),area(b))/max(area(a),area(b))
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def union(*bs):return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
    def short(b):return min(b[2]-b[0],b[3]-b[1])
    def num(t):return '0'+t if t.startswith('.') else t
    def dec(t):
        try:
            d=Decimal(str(t))
            return d if d.is_finite() else None
        except (InvalidOperation,ValueError,TypeError):return None
    def eq(a,b):return a==b or dec(a) is not None and dec(a)==dec(b)
    def key(n):return str(int(str(n))) if str(n).isdigit() else None

    def norm(s):
        s=unicodedata.normalize('NFKC',str(s)).strip().replace('φ','Ø').replace('Φ','Ø').replace('⌀','Ø').replace('−','-').replace('×','x').replace('X','x').replace('’','′').replace('″','″')
        # Repair whitespace immediately next to a decimal point only; never join
        # separate integer tokens, e.g. '1 5' is not the number 15.
        s=re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.',s)
        s=re.sub(r'\s*([±°xØ/：:()\[\]′])\s*',r'\1',s)
        return re.sub(r'\s+',' ',s).strip()

    def protected(r):
        return bool(r.get('inspection_confirmed') or r.get('review_state')=='人工确认' or r.get('human_confirmed') or r.get('manual_override') or r.get('status') in ('confirmed','human_confirmed','approved'))

    def parsed(typ,v,**kw):
        p=dict(type=typ,value=v,quantity=1,reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],through=False,unit=None,display_value=None,context='dimension',status='review',review_reasons=[])
        p.update(kw);return p

    def symdev(p,t,unit=None):
        t=num(t);d=dec(t);v=dec(p['value'])
        if d is None or v is None:return None
        if unit=='′':
            d=d/Decimal(60)
            # exact decimal degree conversion only (no rounding hidden in data)
            if d*60!=dec(t):return None
            p['angular_tolerance_raw']=t+'′';t=format(d.normalize(),'f')
        p.update(upper_deviation='+'+t,lower_deviation='-'+t,upper_limit=format(v+d,'f'),lower_limit=format(v-d,'f'))
        return p

    def parse_text(raw):
        """Strict whole-callout grammar. No default ± from a lone plus sign."""
        s=norm(raw); label=None
        # Short engineering label plus a whole numeric annotation, not instructions.
        m=re.fullmatch(r'([\u4e00-\u9fff]{1,12}):\s*(.+)',s)
        if m and not re.search(r'备注|要求|检查|控制|步骤|标准|范围|型号|工艺|质量|参数|数量|日期',m[1]):
            label=m[1];s=m[2]
        # An explicit numeric callout with a short explanatory parenthesis.
        m=re.fullmatch(r'(.+?)\(([\u4e00-\u9fff]{2,18})\)',s)
        if m and not re.search(r'备注|要求|检查|控制|步骤|标准|型号|工艺|质量|参数',m[2]):
            s=m[1];label=m[2]
        ref=s.startswith('(') and s.endswith(')')
        if ref:s=s[1:-1].strip()
        m=re.fullmatch(r'(?:(\d{1,2})x)?(M\d+(?:\.\d+)?)x('+N+r')-([456789]H)\s*(?:T\s*)?('+N+r')\s*MIN',s,re.I)
        if m and not ref:
            q,th,pitch,fit,depth=m.groups()
            if q and int(q)<1:return None
            return parsed('螺纹',th.upper()+'×'+num(pitch)+'-'+fit.upper(),quantity=int(q or 1),minimum_thread_depth=num(depth),feature='thread',unit='mm')
        m=re.fullmatch(r'('+N+r')x('+N+r')°',s)
        if m and 0<dec(m[2])<=180:
            return parsed('倒角',num(m[1]),angle=num(m[2]),display_value=num(m[1])+'×'+num(m[2])+'°')
        m=re.fullmatch(r'('+N+r')°±('+N+r')(°|′)?\.?',s)
        if m and dec(m[1])<=360 and dec(m[2])>0:
            p=parsed('角度',num(m[1]),unit='°',reference=ref)
            return symdev(p,m[2],m[3])
        m=re.fullmatch(r'(?:(\d{1,2})x)?([ØR])?('+N+r')±('+N+r')\.?',s,re.I)
        if m and dec(m[4])>=0:
            q,pre,v,t=m.groups()
            if q and int(q)<1:return None
            p=parsed('直径' if pre=='Ø' else '半径' if pre and pre.upper()=='R' else '距离',num(v),quantity=int(q or 1),reference=ref)
            return symdev(p,t)
        m=re.fullmatch(r'('+N+r')°',s)
        if m and dec(m[1])<=360:return parsed('角度',num(m[1]),unit='°',reference=ref)
        m=re.fullmatch(r'([ØR])?('+N+r')',s,re.I)
        if ref and m:return parsed('直径' if m[1]=='Ø' else '半径' if m[1] else '距离',num(m[2]),reference=True)
        # Preserve explicit one-sided deviations only when both values appear.
        m=re.fullmatch(r'([ØR])?('+N+r')\s*([+-]'+N+r')/([+-]?'+N+r')',s,re.I)
        if m and dec(m[3])>=dec(m[4]):
            p=parsed('直径' if m[1]=='Ø' else '半径' if m[1] else '距离',num(m[2]),upper_deviation=m[3],lower_deviation=m[4],reference=ref)
            p.update(upper_limit=format(dec(m[2])+dec(m[3]),'f'),lower_limit=format(dec(m[2])+dec(m[4]),'f'));return p
        return None

    def signature(p):
        # Generic length/distance naming does not make a different numeric reading.
        typ='距离' if p.get('type') in GENERIC else p.get('type')
        def n(k):
            x=p.get(k);d=dec(x);return str(d.normalize()) if d is not None else x
        return (typ,n('value'),p.get('quantity') or 1,bool(p.get('reference')),n('upper_deviation'),n('lower_deviation'),n('angle'),n('minimum_thread_depth'),p.get('fit'),tuple(p.get('datums') or []),tuple(p.get('modifiers') or []))

    def description(p):
        typ,v,q=p['type'],p['value'],p.get('quantity') or 1
        ref='参考' if p.get('reference') else ''
        if typ=='倒角':s=f'图中所标注的{ref}倒角为{v}×{p["angle"]}°。'
        elif typ=='螺纹':
            s=f'图中所指的{q}处{v}螺纹孔，螺纹段深度不得小于{p["minimum_thread_depth"]} mm。'
        elif p.get('conditional_sizes'):
            s='图中所标注的参考距离：'+'；'.join('适用型号'+c['model']+'时为'+c['value']+' mm' for c in p['conditional_sizes'])+'。'
        else:
            unit='°' if typ=='角度' else ' mm'
            s=(f'图中所指的{q}处' if q>1 else '图中所标注的')+f'{ref}{typ}为{v}{unit}'
            hi,lo=p.get('upper_deviation'),p.get('lower_deviation')
            if hi is not None and lo is not None:
                if p.get('angular_tolerance_raw'):s+='，公差为±'+p['angular_tolerance_raw']
                elif dec(hi) is not None and dec(lo) is not None and dec(hi)==-dec(lo):s+='，公差为±'+str(hi).lstrip('+')+unit
                else:s+=f'，上偏差为{hi}{unit}，下偏差为{lo}{unit}'
            s+='。'
        return s

    def confidence(r):
        """Original OCR confidence only, never an inferred probability."""
        out=[]
        def walk(x):
            if isinstance(x,dict):
                if isinstance(x.get('confidence'),(int,float)):out.append(x['confidence'])
                for k,v in x.items():
                    if k in ('source_fragments','fusion_group','evidence','group'):walk(v)
            elif isinstance(x,list):
                for y in x:walk(y)
        walk(r.get('evidence',{}));return max(out,default=0)

    def raw_strings(r):return [norm(t) for t in r.get('raw_texts',[]) if isinstance(t,str) and t.strip()]

    def mark(r,p,proof,b=None,raw=None):
        old=copy.deepcopy(r.get('parsed',{}))
        r.setdefault('c1235_previous',{'parsed':old,'description':r.get('description'),'bbox_px':r.get('bbox_px'),'raw_texts':r.get('raw_texts')})
        r['parsed']=copy.deepcopy(p);r['parsed']['description']=description(p)
        r['parsed']['status']='review';r['parsed']['review_reasons']=[proof]
        r['description']=r['parsed']['description']
        if b:r['bbox_px']=list(b)
        if raw:r['raw_texts']=list(raw)
        r.setdefault('evidence',{})['c1235']={'reason':proof}
        r['bbox_scope']='whole_annotation'
        r['status']='review';r['needs_human_review']=True;r['preview_rule_status']='review';r['review_state']='未复核'
        r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+[proof]))
        # Retain original_parsed and all original evidence. Do not set inspection_confirmed.
        if p.get('reference'):r['inspection_role']='reference'
        return r

    def make_row(p,b,raw,proof,id_,marker=None):
        r=dict(id=id_,number=None,source_number=None,suggested_new_number=None,raw_texts=list(raw),parsed={},bbox_px=list(b),bbox_scope='whole_annotation',reasons=[],errors=[],evidence={},status='review',inspection_confirmed=False,inspection_role='reference' if p.get('reference') else 'candidate',needs_human_review=True,preview_rule_status='review',review_state='未复核',preview_warnings=[],draw_new=False,review_suggestion=None,original_parsed={})
        mark(r,p,proof)
        if marker:
            r.update(number=str(marker['number']),source_number=str(marker['number']))
            r['evidence']['numbering']=copy.deepcopy(marker)
            r['evidence']['numbering']['status']='proposed_link'
        return r

    def collect_ocr(root):
        records=[]
        for path in sorted(Path(root).glob('ocr/*/ocr_result.json')):
            for l in load(path).get('lines',[]):
                main=box(l)
                if not main:continue
                for s in [l]+(l.get('ocr_alternatives') or []):
                    b=box(s);t=s.get('text','');c=s.get('confidence')
                    if not b or not isinstance(c,(int,float)) or c<.72 or ov(main,b)<.6:continue
                    p=parse_text(t)
                    records.append(dict(b=b,t=t,c=c,p=p,pass_=s.get('ocr_pass') or l.get('ocr_pass') or '',line=l.get('line_id')))
        return records

    def model_text(t):
        # Two explicit model identifiers separated by /, then a separately printed
        # dimension. No guess of missing digit or corrupted bracket.
        s=norm(t);m=re.fullmatch(r'[([]\s*(\d{2,6}/\d{2,6})(?:\s*:\s*|\s+)('+N+r')\s*([)\]])?',s)
        if not m or (not m[3] and ':' not in s):return None
        models=m[1].split('/')
        if len(models[0])!=len(models[1]):return None
        return (m[1],num(m[2]))

    def stable(records,match):
        """Collapse same physical annotation only, never same value across views."""
        out=[]
        for a in sorted(records,key=lambda r:r['c'],reverse=True):
            k=match(a)
            if k is None:continue
            matches=[g for g in out if g['key']==k and ov(a['b'],g['b'])>=.75 and ratio(a['b'],g['b'])>=.45]
            if matches:
                g=matches[0];g['reads'].append(a)
            else:out.append(dict(key=k,b=a['b'],a=a,reads=[a]))
        return out

    def passes(g):return {a['pass_'] for a in g['reads'] if a['pass_'] and a['c']>=.80}

    def complete_raw(g):return len(passes(g))>=2 and g['a']['c']>=.90

    def check_box(b,size):
        return b and -1<=b[0]<b[2]<=size[0]+1 and -1<=b[1]<b[3]<=size[1]+1

    def scope_guard(data,root,records,image,replay):
        size=data['image_size_px']
        blocked=[box(r) for r in data.get('table_exclusions',[]) if isinstance(r,dict) and box(r)]
        classified=[]
        for path in Path(root).glob('region/*/result.json'):
            for g in load(path).get('groups',[]):
                b=box(g)
                if not b:continue
                if g.get('region_type') in BAD:blocked.append(b)
                elif g.get('region_type')=='dimension_candidate':classified.append(b)
        table=lambda b:False
        if not replay:
            # Fail closed if actual image/table inspection is unavailable.
            from numbering import _section_numbered_finish; raw_rows = _section_numbered_finish().raw_rows
            from region_classifier import _section_table_regions; find_tables = _section_table_regions().find_tables
            from region_classifier import _section_output_scope; table_hit = _section_output_scope().table_hit
            cells=find_tables(image,raw_rows(Path(root),size))
            table=lambda b:table_hit(b,cells)
        def valid(b):
            return check_box(b,size) and not any(ov(b,c)>.70 and inter(b,c)/area(b)>.55 for c in blocked) and not table(b)
        return valid,classified

    def worksheet_zone(data):
        # Existing accepted graphical rows anchor a dynamic graphic band. This is
        # only used with explicit worksheet evidence already generated upstream.
        if not isinstance(data.get('worksheet21_report'),dict) or not data.get('c1219_report',{}).get('table_cells'):return None
        bs=[box(r) for r in data['items'] if box(r) and r.get('parsed',{}).get('value') is not None]
        if len(bs)<3:return None
        h=statistics.median(short(b) for b in bs);b=union(*bs)
        # Bound by the page geometry; no authored drawing-specific coordinates.
        return [b[0]-16*h,b[1]-5*h,b[2]+16*h,b[3]+5*h]

    def inside_zone(b,z):return z is not None and z[0]<=center(b)[0]<=z[2] and z[1]<=center(b)[1]<=z[3]

    def audit_change(audit,r,before,reason):
        audit['changed'].append(dict(id=r['id'],number=r.get('source_number'),before=before,after=r['parsed'],description=r['description'],reason=reason))

    def apply(data,image,root,source=None,*,replay=False):
        root=Path(root);rows=data['items'];audit=dict(version=VERSION,added=[],changed=[],removed=[],linked=[],unresolved=[],rejected=[])
        data['c1235_accuracy']=audit
        size=data.get('image_size_px')
        if not size or len(size)!=2:return audit
        records=collect_ocr(root)
        valid,classified=scope_guard(data,root,records,image,replay)
        zone=worksheet_zone(data)
        worksheet=isinstance(data.get('worksheet21_report'),dict) and bool(data.get('c1219_report',{}).get('table_cells'))
        groups=stable(records,lambda a:signature(a['p']) if a['p'] else None)
        def high(g):return complete_raw(g)
        def conflicts(g):
            return any(q is not g and high(q) and ov(g['b'],q['b'])>.82 and ratio(g['b'],q['b'])>.55 and q['key']!=g['key'] for q in groups)
        # A truncated OCR duplicate can survive the original exact-value deduper.
        # A longer same-position text with containment and high original confidence
        # is preferred only against a strict substring; no removal of two original IDs.
        for x in list(rows):
            if x not in rows or protected(x) or not box(x):continue
            for y in list(rows):
                if y is x or y not in rows or protected(y) or not box(y):continue
                if x.get('source_number') or y.get('source_number'):continue
                b,c=box(x),box(y);sx,sy=raw_strings(x),raw_strings(y)
                if not sx or not sy or len(sx)!=1 or len(sy)!=1 or area(b)<=area(c) or ov(b,c)<.95 or ratio(b,c)>.8:continue
                if not (sx[0].startswith(sy[0]) or sx[0].endswith(sy[0])) or sx[0]==sy[0]:continue
                p,q=parse_text(sx[0]),parse_text(sy[0])
                if not p or not q or p['type'] not in GENERIC|{'直径','半径','角度'} or q['type']!=p['type'] or confidence(x)<.95 or confidence(y)<.75:continue
                # Only recognisable suffix/prefix loss of a single printed annotation.
                same_tol=eq(p.get('upper_deviation'),q.get('upper_deviation'))
                same_v=eq(p.get('value'),q.get('value'))
                if not ((same_tol and sx[0].endswith(sy[0])) or (same_v and sx[0].startswith(sy[0]) and dec(q.get('upper_deviation')) in (None,Decimal(0)))):continue
                rows.remove(y);audit['removed'].append(dict(id=y['id'],kept=x['id'],reason='同一位置高置信完整OCR与被截断的子串重复',raw=sy))
        # Fix ° read as terminal zero when the smaller box explicitly contains
        # the higher-confidence angle and the larger row owns the original label.
        for x in list(rows):
            if protected(x) or not box(x) or not x.get('source_number'):continue
            p=x.get('parsed',{});s=raw_strings(x)
            if p.get('type') not in GENERIC or len(s)!=1 or not re.fullmatch(N,s[0]):continue
            hits=[]
            for y in rows:
                if y is x or protected(y) or y.get('source_number') or not box(y):continue
                q=y.get('parsed',{});t=raw_strings(y)
                if q.get('type')=='角度' and len(t)==1 and t[0]==str(q.get('value'))+'°' and s[0]==str(q.get('value'))+'0' and ov(box(x),box(y))>.94 and ratio(box(x),box(y))<.7 and confidence(y)>=.88 and confidence(y)-confidence(x)>=.08:hits.append(y)
            if len(hits)!=1:continue
            y=hits[0];old=copy.deepcopy(p);proof='同一标注完整角度符号证据优于OCR末位0；保留原检验编号'
            mark(x,y['parsed'],proof,box(y),y.get('raw_texts'));audit_change(audit,x,old,proof)
            rows.remove(y);audit['removed'].append(dict(id=y['id'],kept=x['id'],reason='已合并至原检验编号所在的同一角度标注'))
        # Explicit grammar for already detected but unparsed whole annotations.
        for r in list(rows):
            if protected(r) or not box(r) or r.get('parsed',{}).get('value') is not None:continue
            b=box(r);hits=[g for g in groups if ov(b,g['b'])>.80 and ratio(b,g['b'])>.55 and (high(g) or (g['a']['p']['type']=='倒角' and g['a']['c']>=.91 and any(signature(parse_text(t))==g['key'] for t in raw_strings(r) if parse_text(t)))) and not conflicts(g)]
            if len(hits)!=1:continue
            g=hits[0]
            if any(q is not r and box(q) and ov(box(q),g['b'])>.80 and q.get('parsed',{}).get('value') is not None for q in rows):
                audit['unresolved'].append(dict(id=r['id'],number=r.get('source_number'),reason='候选与另一完整尺寸重叠，禁止将同一尺寸强行匹配到两个原号'));continue
            if not valid(g['b']):continue
            proof='同位置完整标注语法及OCR证据恢复原待确认尺寸'
            old=copy.deepcopy(r['parsed']);mark(r,g['a']['p'],proof,g['b'],[g['a']['t']]);audit_change(audit,r,old,proof)
        # Strict restoration from multiple OCR passes, in an independently classified
        # dimension region or in an already established worksheet schematic band.
        for g in groups:
            a=g['a'];b=g['b'];p=a['p']
            in_zone=inside_zone(b,zone)
            # Work sheets have process/quality tables in addition to their drawing.
            # Never use a table's explicit grammar as sufficient recovery evidence.
            if worksheet and not in_zone:continue
            relaxed=(in_zone and p.get('upper_deviation') is not None and dec(p.get('upper_deviation'))!=0 and ((len(passes(g))>=2 and a['c']>=.86) or (a['c']>=.925 and re.match(r'^[\u4e00-\u9fff]{1,12}[:：]',a['t']))))
            if (not high(g) and not relaxed) or conflicts(g) or not valid(b):continue
            if not in_zone and not any(ov(b,c)>.85 and ratio(b,c)>.6 for c in classified):continue
            if p.get('upper_deviation') is not None and dec(p['upper_deviation'])==0:continue
            # Parenthesised whole integers may be item identifiers rather than
            # reference dimensions; require a schematic band in this branch.
            if p.get('reference') and p['type'] in GENERIC and re.fullmatch(r'\d+',str(p.get('value'))) and not in_zone:
                audit['rejected'].append(dict(raw=a['t'],bbox=b,reason='纯整数括号标注可能是零件编号；缺乏独立图形证据'));continue
            if any(box(r) and ov(box(r),b)>.40 for r in rows):continue
            if p['type'] not in ('角度','倒角','距离','直径','半径') or (p['type']=='距离' and not p.get('reference') and p.get('upper_deviation') is None):continue
            # Only explicitly formatted dimensional text. Generic lone angle/parenthetic
            # figures require existing region support outside the anchored worksheet.
            proof=('多次OCR完整标注一致，且处于有效图形尺寸区域；新增候选' if high(g) else '完整标注OCR与已建立图形区域证据；保留待核对候选')
            r=make_row(p,b,[a['t']],proof,'C1235-O-'+str(round(b[0]))+'-'+str(round(b[1])))
            rows.append(r);audit['added'].append(dict(id=r['id'],parsed=p,bbox=b,raw=a['t'],passes=sorted(passes(g))))
        # Paired model-conditional reference dimensions (generic syntax, not a
        # specific model number). Both full labels, mutual unique neighbour and
        # same local geometry required; never infer a missing value.
        if zone:
            mg=stable(records,lambda a:model_text(a['t']))
            mg=[g for g in mg if high(g) and valid(g['b']) and inside_zone(g['b'],zone)]
            def pairable(a,b):
                if a['key'][0]==b['key'][0] or len(a['key'][0])!=len(b['key'][0]):return False
                if not any(norm(q['a']['t']).endswith((')',']')) for q in (a,b)):return False
                x,y=a['b'],b['b'];h=(short(x)+short(y))/2
                if not h:return False
                dx=abs(center(x)[0]-center(y)[0]);dy=abs(center(x)[1]-center(y)[1])
                return .55<dy/h<2.0 and dx<max(1.7*h,.25*max(x[2]-x[0],y[2]-y[0])) and .50<ratio(x,y)
            for a in mg:
                opts=[b for b in mg if b is not a and pairable(a,b)]
                if len(opts)!=1:continue
                b=opts[0]
                if sum(pairable(b,c) for c in mg if c is not b)!=1:continue
                if center(a['b'])[1]>=center(b['b'])[1]:continue
                bb=union(a['b'],b['b'])
                if not valid(bb) or any(box(r) and ov(box(r),bb)>.40 for r in rows):continue
                cs=[dict(model=x['key'][0],value=x['key'][1]) for x in (a,b)]
                p=parsed('距离','/'.join(c['value'] for c in cs),reference=True,conditional_sizes=cs)
                proof='两个完整型号条件参考尺寸，OCR多次一致且相邻唯一匹配'
                r=make_row(p,bb,[a['a']['t'],b['a']['t']],proof,'C1235-M-'+str(round(bb[0]))+'-'+str(round(bb[1])))
                rows.append(r);audit['added'].append(dict(id=r['id'],parsed=p,bbox=bb,raw=r['raw_texts']))
        # Previously unmatched original numbers: dual-source marker AND dual-source
        # explicit dimensional evidence, independent nearby dimension-line support,
        # unique mutual best candidate. Do not change previously assigned originals.
        np=root/'number'/'result.json';fp=root/'fusion'/'result.json'
        if np.is_file() and fp.is_file():
            nd,fd=load(np),load(fp);markers=nd.get('original_links',[]);fg={g['id']:g for g in fd.get('text_groups',[])}
            present={key(r.get('source_number')) for r in rows if key(r.get('source_number'))}
            num_counts=Counter(key(m.get('number')) for m in markers if key(m.get('number')))
            for m in markers:
                n=key(m.get('number'));c=m.get('candidates') or []
                if not n or n in present or num_counts[n]!=1 or m.get('number_status')!='agree' or not c or not check_box(box(m),size):continue
                score=c[0]['score'];margin=c[1]['score']-score if len(c)>1 else 99;gid=c[0]['id']
                if score>.60 or margin<.50 or gid not in fg:continue
                # A closer competing original label is never silently displaced.
                if any(o is not m and (o.get('candidates') or []) and o['candidates'][0]['id']==gid and o['candidates'][0]['score']<score+.45 for o in markers):continue
                g=fg[gid];b=box(g)
                if not b or not valid(b) or gap(b,box(m))/max(1,short(box(m)))>.9 or ov(b,box(m))>.10:continue
                evidence=g.get('evidence') or [];ps=[]
                for e in evidence:
                    q=e.get('group',{});p=q.get('rule_result',{})
                    if q.get('region_type')=='dimension_candidate' and q.get('routing')=='candidate' and p.get('value') is not None and p.get('type') in GENERIC and '邻近尺寸线' in q.get('region_reason',''):
                        ps.append((str(e.get('id','')).split(':')[0],p))
                if not {'P','O'}<=set(k for k,p in ps) or len({signature(p) for k,p in ps})!=1:continue
                p=copy.deepcopy(ps[0][1]);v=p.get('value')
                if dec(v) is None or not re.fullmatch(N,str(v)) or p.get('reference') or p.get('fit') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None:continue
                # Plain decimal must also have exactly the same complete printed
                # number in PDF and OCR (not a token from a GD&T/compound callout).
                pdf={norm(t) for t in g.get('pdf_text',[]) if str(t).strip()};ocr={norm(t) for t in g.get('ocr_text',[]) if str(t).strip()}
                if len(pdf)!=1 or pdf!=ocr or not eq(next(iter(pdf)),v):continue
                hits=[r for r in rows if box(r) and ov(box(r),b)>.5]
                if hits:continue
                p['type']='距离';p['quantity']=p.get('quantity') or 1
                proof='原检验号双源一致、唯一最优空间匹配及独立尺寸线证据'
                r=make_row(p,b,sorted(pdf),proof,'C1235-N-'+gid,m)
                rows.append(r);present.add(n);audit['linked'].append(dict(id=r['id'],number=m['number'],parsed=p,bbox=b,score=score,margin=margin))
            # Disclose contradictory number links without inventing their information.
            for r in rows:
                if protected(r) or not r.get('source_number') or r.get('parsed',{}).get('value') is not None or not box(r):continue
                near=[q for q in rows if q is not r and q.get('source_number') and q.get('parsed',{}).get('value') is not None and box(q) and ov(box(q),box(r))>.9]
                raw=raw_strings(r)
                all_markers=markers+[q.get('evidence',{}).get('numbering',{}) for q in rows if q is not r]
                marker_hit=[m for m in all_markers if key(m.get('number')) and key(m.get('number'))!=key(r['source_number']) and box(m) and ov(box(m),box(r))>.8 and raw and all(key(t)==key(m['number']) for t in raw)]
                if near or marker_hit:
                    reason='已有编号关联到另一编号或完整标注，保留未确定，不复制其他序号的数值'
                    if not any(a.get('id')==r['id'] for a in audit['unresolved']):audit['unresolved'].append(dict(id=r['id'],number=r['source_number'],reason=reason))
                    r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+[reason]))
                    r['needs_human_review']=True
        counts=data.setdefault('counts',{});counts.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        counts.update(Counter(r.get('review_state','未复核') for r in rows))
        return audit
    # C12.35-FINAL: recover independently supported candidates which the numbering gate
    # deferred. The reference answers are never loaded by this recognition code.
    FINAL_REVISION = "C12.35-FINAL"
    _final_previous_apply = apply

    def _final_fragment_conf(g):
        cs=[x.get('confidence') for x in g.get('source_fragments',[]) if isinstance(x.get('confidence'),(int,float))]
        return min(cs,default=0)

    def _final_candidate(g):
        """Only a parsed, independently classified dimension; not a bare OCR guess."""
        b=box(g)
        if not b:return None
        evidence=[]
        for e in g.get('evidence',[]):
            q=e.get('group',{});p=q.get('rule_result',{});t=norm(q.get('assembled_text',''))
            if q.get('region_type')!='dimension_candidate' or q.get('routing')!='candidate' or p.get('value') is None or p.get('type') in ('待确认','其他','编号'):continue
            if not re.search(r'\d',t) or len(t)>90:continue
            if re.search(r'℃|℉|RECRYSTALL|temperature|标准|图号|日期|材料|重量|比例|工艺|技术要求',t,re.I):continue
            c=_final_fragment_conf(q);src=str(e.get('id','')).split(':')[0]
            explicit=bool(re.search(r'[Ø±°]|(?:^|[ x])R(?:z|a)?\s*\d|^M\d|^\(\d+(?:\.\d+)?\)$|\d\s*[HhFfGgJjKkMmNnPp]\d',t,re.I))
            line='邻近尺寸线' in q.get('region_reason','') or '尺寸线' in q.get('region_reason','')
            # A solitary scalar is not recovered without an independently identified
            # dimension line; OCR confidence alone never proves a number is a dimension.
            if not explicit and not line:continue
            evidence.append((src,c,p,t,q,explicit,line))
        if not evidence:return None
        o=[a for a in evidence if a[0]=='O'];pdf=[a for a in evidence if a[0]=='P']
        if not o and not pdf:return None
        allsig={signature(a[2]) for a in evidence}
        if len(allsig)!=1:return None
        a=max(o,key=lambda x:x[1]) if o else pdf[0]
        dual=bool(o and pdf)
        if not dual:
            if not o or a[1] < (.94 if a[5] else .985):return None
        p=copy.deepcopy(a[2]);p['quantity']=p.get('quantity') or 1
        if p['type'] in GENERIC and p.get('reference'):p['type']='距离'
        # Ambiguous OCR substitutions (e.g. 08 for diameter) are not recovered.
        if p['type']=='直径' and 'Ø' not in a[3] and not dual:return None
        if p['type']=='角度' and '°' not in a[3]:return None
        if p['type']=='表面粗糙度' and not re.search(r'R[az]\s*\d',a[3],re.I):return None
        if p.get('value') is None:return None
        return dict(g=g,b=b,p=p,t=a[3],dual=dual,c=a[1],line=a[6],explicit=a[5])

    def _final_supported_marker(m, candidates, all_m):
        c=m.get('candidates') or [];n=key(m.get('number'))
        if not c or not n or m.get('number_status')!='agree' or not box(m):return None
        if sum(key(a.get('number'))==n for a in all_m)!=1:return None
        best=c[0];score=best.get('score',99);margin=c[1]['score']-score if len(c)>1 else 99
        a=candidates.get(best['id'])
        if not a or score>.80 or margin<.65:return None
        if any(x is not m and (x.get('candidates') or []) and x['candidates'][0]['id']==best['id'] and x['candidates'][0]['score']<score+.45 for x in all_m):return None
        if gap(a['b'],box(m))>1.2*max(1,short(box(m))) or ov(a['b'],box(m))>.15:return None
        return a

    def _final_description(p):
        s=p.get('description')
        if s and '尚未确认' not in s:return s
        if p.get('type')=='表面粗糙度':return '图中所标注的表面粗糙度为'+str(p['value'])+' μm。'
        if p.get('type')=='螺纹' and not p.get('minimum_thread_depth'):return '图中所标注的螺纹规格为'+str(p['value'])+'。'
        if p.get('type')=='倒角' and not p.get('angle'):return '图中所标注的倒角为'+str(p['value'])+'。'
        return description(p)

    def _final_new(a,marker=None):
        p=a['p'];g=a['g'];proof='上游尺寸区域分类与完整文字证据一致，追回编号阶段遗漏候选'
        # make_row's C12.35 formatter only accepts a restricted grammar; preserve the
        # original upstream engineering description for other supported dimensions.
        r=dict(id='FINAL-'+g['id'],number=None,source_number=None,suggested_new_number=None,raw_texts=[a['t']],parsed=copy.deepcopy(p),bbox_px=a['b'],bbox_scope='whole_annotation',reasons=[proof],errors=[],evidence={'fusion_group':copy.deepcopy(g),'final':{'reason':proof,'dual_source':a['dual'],'ocr_confidence':a['c']}},status='review',inspection_confirmed=False,inspection_role='reference' if p.get('reference') else 'candidate',needs_human_review=True,preview_rule_status='review',review_state='未复核',preview_warnings=[proof],draw_new=False,review_suggestion=None,original_parsed=copy.deepcopy(p))
        r['description']=_final_description(p);r['parsed']['description']=r['description'];r['parsed']['status']='review'
        if marker:
            r.update(number=str(marker['number']),source_number=str(marker['number']))
            r['evidence']['numbering']=copy.deepcopy(marker);r['evidence']['numbering']['status']='proposed_link'
        return r

    def final_reconcile(data,image,root,*,replay=False):
        root=Path(root);rows=data['items'];audit={'revision':FINAL_REVISION,'added':[],'linked':[],'changed':[],'skipped':[]}
        size=data.get('image_size_px')
        if not size or len(size)!=2:return audit
        fp=root/'fusion'/'result.json';np=root/'number'/'result.json'
        if not fp.is_file() or not np.is_file():return audit
        valid,_=scope_guard(data,root,[],image,replay)
        fg=load(fp);nd=load(np);markers=nd.get('original_links',[])
        # No generic expansion into process/inspection tables. Their recovery remains
        # with the established worksheet logic in the preceding pass.
        if isinstance(data.get('worksheet21_report'),dict) and data.get('c1219_report',{}).get('table_cells'):return audit
        candidates={}
        for g in fg.get('text_groups',[]):
            a=_final_candidate(g)
            if a and valid(a['b']) and not any(box(m) and ov(a['b'],box(m))>.45 for m in markers):
                candidates[g['id']]=a
        existing={key(r.get('source_number')) for r in rows if key(r.get('source_number'))}
        for m in markers:
            n=key(m.get('number'))
            if n in existing:continue
            a=_final_supported_marker(m,candidates,markers)
            if not a:continue
            hits=[r for r in rows if box(r) and ov(box(r),a['b'])>.65]
            if len(hits)==1 and not protected(hits[0]) and not hits[0].get('source_number') and signature(hits[0].get('parsed',{}))==signature(a['p']):
                r=hits[0];r['source_number']=str(m['number']);r['number']=str(m['number']);r.setdefault('evidence',{})['numbering']=copy.deepcopy(m);r['evidence']['numbering']['status']='proposed_link';r['draw_new']=False
                audit['linked'].append({'id':r['id'],'number':n,'text':a['t']});existing.add(n)
            elif not hits:
                r=_final_new(a,m);rows.append(r);existing.add(n);audit['added'].append({'id':r['id'],'number':n,'text':a['t'],'bbox':a['b']})
        # Restore other classified annotations independently of an unresolved bubble
        # elsewhere on the page. Do not guess a source number; use regular bubble stage.
        for a in sorted(candidates.values(),key=lambda a:(not a['dual'],-a['c'])):
            if any(box(r) and ov(box(r),a['b'])>.38 for r in rows):continue
            # Restrict unsolicited additions to complete, explicit callouts. Plain
            # numerals and table cell measurements are not independently recoverable.
            if not a['explicit']:continue
            t=a['t'];p=a['p']; strict=bool(re.fullmatch(r'(?:\d{1,2}x)?(?:[ØR]'+N+r'|'+N+r'°|R[az]\s*'+N+r'|\('+N+r'\)|(?:[ØR])?'+N+r'±'+N+r')',t,re.I))
            if not strict:continue
            # A repeat of an already emitted scalar callout elsewhere may be a
            # duplicated schedule/inspection cell. Require independent line evidence
            # before adding another physical occurrence of an identical scalar.
            if p.get('type') in GENERIC and not a['line'] and any(
                r.get('parsed',{}).get('type') in GENERIC and
                eq(r['parsed'].get('value'),p.get('value')) and
                eq(r['parsed'].get('upper_deviation'),p.get('upper_deviation')) and
                eq(r['parsed'].get('lower_deviation'),p.get('lower_deviation')) and
                bool(r['parsed'].get('reference'))==bool(p.get('reference'))
                for r in rows):continue
            # On a populated original-numbered sheet, an unassociated candidate is
            # not promoted to a new inspection number.
            if len(existing)>=3:continue
            if p.get('reference') and len(rows)>0 and not a['dual'] and not (len(existing)==0 and len(markers)<=1 and len(data.get('items',[]))<7):continue
            if not a['dual'] and a['c']<.97 and not p.get('reference'):continue
            # Avoid claiming a new number for a candidate with ambiguous association
            # to two existing original circles; keep it as an unnumbered review row.
            r=_final_new(a);rows.append(r);audit['added'].append({'id':r['id'],'text':a['t'],'bbox':a['b']})
        # Correct explicit, independently corroborated fields of the same existing
        # physical row; never move a previously attached number.
        for r in rows:
            if protected(r) or not box(r) or r['id'].startswith('FINAL-'):continue
            p=r.get('parsed',{});hits=[a for a in candidates.values() if ov(box(r),a['b'])>.90 and ratio(box(r),a['b'])>.55 and eq(a['p'].get('value'),p.get('value'))]
            if len(hits)!=1:continue
            a=hits[0];q=a['p'];updates={}
            if (a['dual'] or a['c']>=.97) and a['explicit']:
                for k in ('fit','upper_deviation','lower_deviation','upper_limit','lower_limit','limit_mode'):
                    if p.get(k) is None and q.get(k) is not None:updates[k]=q[k]
                if q.get('quantity',1)>1 and (p.get('quantity') or 1)==1 and re.match(r'^\d+\s*[x×]',a['t']):updates['quantity']=q['quantity']
            if not updates:continue
            before=copy.deepcopy(p);p.update(updates)
            r.setdefault('evidence',{})['final_fields']={'before':before,'text':a['t'],'fields':list(updates)}
            original=r.get('description') or ''
            if updates.get('fit'):original=original.rstrip('。')+'，配合公差带为'+str(updates['fit'])+'。'
            if 'upper_deviation' in updates or 'lower_deviation' in updates:
                if p.get('upper_deviation') is not None and p.get('lower_deviation') is not None and not re.search(r'公差|偏差',original):
                    original=original.rstrip('。')+f'，上偏差为{p["upper_deviation"]}，下偏差为{p["lower_deviation"]}。'
            r['description']=original or _final_description(dict(p,description=None));p['description']=r['description']
            audit['changed'].append({'id':r['id'],'number':r.get('source_number'),'fields':updates,'text':a['t']})
        # Recognition and description previously used inconsistent terminology.
        # Preserve explicit engineering meaning, and don't guess feature geometry.
        for r in rows:
            if protected(r):continue
            p=r.get('parsed',{});typ=p.get('type');d=r.get('description') or '';v=p.get('value')
            if v is None:continue
            new=None
            if typ=='坐标尺寸' and dec(v) is not None and re.search(r'中心距|圆心距|距.{0,8}边|坐标距离',d):new='距离'
            elif typ=='长度' and p.get('basic') is True and re.search(r'理论正确|基本尺寸',d):new='基本尺寸'
            elif typ=='长度':
                for k in ('厚度','宽度','高度','深度','距离'):
                    if re.search(k+r'(?:均)?(?:为|不得|不小于|不大于)',d):new=k;break
            if new and new!=typ:
                p['type']=new;r.setdefault('evidence',{})['final_type']={'before':typ,'after':new,'description':d}
                audit['changed'].append({'id':r['id'],'number':r.get('source_number'),'fields':{'type':new},'before_type':typ})
        counts=data.setdefault('counts',{});counts.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        audit=_final_previous_apply(data,image,root,source,replay=replay)
        # Isolate final changes from exceptions. The previous verified recognition
        # pass remains intact if the optional reconciliation encounters a new schema.
        work=copy.deepcopy(data)
        try:
            final=final_reconcile(work,image,root,replay=replay)
            data.clear();data.update(work);audit=data['c1235_accuracy']
        except Exception as exc:
            final={'revision':FINAL_REVISION,'error':str(exc),'fallback':'C12.35 unchanged'}
        audit['final_revision']=FINAL_REVISION;audit['final_reconciliation']=final
        if final.get('error'):
            print('C12.35-FINAL 回退原结果：',final['error'],flush=True)
        else:
            print('C12.35-FINAL 追加补检',len(final['added']),'字段修正',len(final['changed']),'原号恢复',len(final['linked']),flush=True)
        return audit

    # C12.36: pure-local evidence reconciliation. No reference answers, API, or
    # drawing-specific coordinates. The old VERSION remains C12.35 for shared
    # pipeline compatibility; this independent revision is recorded in the audit.
    LOCAL_REVISION = 'C12.36'
    _apply_before_36 = apply

    def _36_parse(t):
        """Require an entire explicit callout, never a numeric substring from notes."""
        from engineering_rules import parse_annotation, normalize
        s=normalize(str(t))
        s=s.replace('ø','Ø').replace('∅','Ø')
        s=re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.',s)
        if not s or len(s)>92 or re.search(r'℃|℉|temperature|标准|图号|日期|材料|重量|比例|工艺|技术要求|备注|型号',s,re.I):
            return None
        p=parse_text(s)
        if p is None:
            try:
                p=parse_annotation(s,context='dimension',unit='mm')
            except (ValueError,ArithmeticError,KeyError,TypeError):
                return None
            if p.get('status')!='parsed' or p.get('value') is None:return None
            # Exclude unlabeled plain numerals, range-only strings, and lone variable labels.
            if not (p.get('type') in ('直径','半径','角度','螺纹','表面粗糙度','倒角','球径','球半径')
                    or p.get('reference') or p.get('basic') or p.get('fit')
                    or p.get('upper_deviation') is not None or p.get('limit_mode') in ('min','max')):
                return None
        if p.get('type') in ('待确认','其他','编号') or p.get('value') is None:return None
        p=copy.deepcopy(p)
        p['quantity']=p.get('quantity') or 1
        if p['type'] in GENERIC:p['type']='距离'
        if p.get('type')=='角度' and dec(p['value']) is not None and not (0<=dec(p['value'])<=360):return None
        # A fit without a printed diameter is not enough to infer a cylindrical feature.
        if p.get('fit') and p['type']=='距离':p['type']='长度'
        return p

    def _36_records(root,size):
        records=[]
        for file,kind in [(root/'pdf'/'text_layer.json','P')]+[(q,'O') for q in root.glob('ocr/*/ocr_result.json')]:
            if not file.is_file():continue
            d=load(file)
            if list(d.get('image_size_px',[]))!=list(size):continue
            for line in d.get('lines',[]):
                b=box(line)
                if not b:continue
                for i,l in enumerate([line]+(line.get('ocr_alternatives') or [])):
                    t=l.get('text');q=box(l) or b
                    c=1.0 if kind=='P' else l.get('confidence')
                    if not isinstance(t,str) or not isinstance(c,(float,int)) or c<.35 or ov(q,b)<.65:continue
                    pp=_36_parse(t) if c>=.72 else None
                    records.append({'b':q,'t':t,'c':c,'p':pp,'pass_':'pdf' if kind=='P' else (l.get('ocr_pass') or line.get('ocr_pass') or ''),'src':kind,'line':line.get('line_id'),'alt':i})
        return records

    def _36_semkey(p):
        if not p:return None
        return (signature(p),p.get('limit_mode'),p.get('upper_limit') if p.get('limit_mode') else None,p.get('lower_limit') if p.get('limit_mode') else None,bool(p.get('basic')),bool(p.get('through')),str(p.get('display_value') or '') if p.get('limit_mode')=='range' else '')

    def _36_clusters(records):
        # Alternative crops of the very same rotated line can shift slightly.
        # Require actual overlap and same structured reading; no merging remote
        # repeated measurements merely because their values coincide.
        gs=stable(records,lambda a:_36_semkey(a['p']))
        for i,g in enumerate(gs):
            if g is None:continue
            for j in range(i+1,len(gs)):
                o=gs[j]
                if o is None or g['key']!=o['key']:continue
                if ov(g['b'],o['b'])>=.57 and ratio(g['b'],o['b'])>=.45:
                    g['reads'].extend(o['reads']);gs[j]=None
        return [g for g in gs if g is not None]

    def _36_note_confirms(g,records,zone):
        # A secondary PDF schedule can corroborate an independently read graphic
        # annotation but NEVER produce a drawing item by itself. Only a delimited
        # list of explicit sizes is accepted, not arbitrary prose or a substring
        # of a larger number.
        tgt=g['a']['p']
        if tgt.get('upper_deviation') is None:return False
        for a in records:
            if a['src']!='P' or inside_zone(a['b'],zone):continue
            t=norm(a['t']).replace('，',',').replace('、',',').replace('；',',')
            parts=[x.strip() for x in t.split(',')]
            if len(parts)<2 or len(parts)>8:continue
            ps=[_36_parse(x) for x in parts]
            if not all(ps):continue
            if sum(q.get('upper_deviation') is not None for q in ps)<2:continue
            if any(_36_semkey(q)==g['key'] for q in ps):return True
        return False

    def _36_support(g,level=.85):
        p={a['pass_'] for a in g['reads'] if a['src']=='O' and a['c']>=level and a['pass_']}
        q=any(a['src']=='P' for a in g['reads'])
        return q,len(p)

    def _36_conflict(g,gs):
        return any(o is not g and o['key']!=g['key'] and ov(g['b'],o['b'])>.85 and ratio(g['b'],o['b'])>.52
                   and (_36_support(o,.87)[0] or _36_support(o,.87)[1]>=2) for o in gs)

    def _36_zone(records):
        """Same semantic header boundaries as the existing local worksheet module."""
        def find(k):return [a['b'] for a in records if k in a['t'] and (a['src']=='P' or a['c']>=.85)]
        top=find('总时间');bottom=find('主要组成件');right=find('本工作单元表还适')
        if not (top and bottom and right and find('工作单元表')):return None
        a=max(b[3] for b in top);z=min(b[1] for b in bottom);r=min(b[0] for b in right)
        return [0,a,r,z] if z>a and r>0 else None

    def _36_descr(p):
        from engineering_rules import describe
        q=copy.deepcopy(p);q['status']='parsed'
        q.setdefault('feature',None)
        q.setdefault('unit','°' if q.get('type')=='角度' else 'μm' if q.get('type')=='表面粗糙度' else 'mm')
        if q.get('unit') is None:q['unit']='°' if q.get('type')=='角度' else 'μm' if q.get('type')=='表面粗糙度' else 'mm'
        q.setdefault('quantity',1)
        # Old strict parser's chamfer value is a leg plus angle field.
        if q.get('type')=='倒角' and q.get('angle'):return description(q)
        if q.get('minimum_thread_depth'):return description(q)
        if q.get('reference') and q.get('type') in GENERIC:return description(q)
        try:return describe(q).replace('共1处，','')
        except (KeyError,TypeError,ValueError,ArithmeticError):return _final_description(q)

    def _36_row(p,b,t,proof,id_,marker=None):
        q=copy.deepcopy(p);r=_final_new({'g':{'id':id_},'p':q,'b':b,'t':t,'dual':False,'c':0},marker)
        r['id']='C1236-'+id_;r['description']=_36_descr(q);r['parsed']['description']=r['description']
        r['evidence']['c1236']={'reason':proof,'raw':t}
        r['preview_warnings']=[proof];r['reasons']=[proof]
        return r

    def _36_same_value(a,b):
        x=a.get('value');y=b.get('value')
        return x is not None and y is not None and (eq(x,y) or norm(x)==norm(y))

    def _36_marker_ok(m,records,markers):
        n=key(m.get('number'));b=box(m)
        if not n or not b or sum(key(x.get('number'))==n for x in markers)!=1:return False
        if m.get('number_status')=='agree':return True
        if m.get('number_status')!='single_source':return False
        # A single-source contour is accepted only if the exact number was independently
        # read in at least two image passes, fully inside its contour.
        ps={a['pass_'] for a in records if a['src']=='O' and a['c']>=.93 and key(norm(a['t']))==n
            and a['pass_'] and inter(a['b'],b)/area(a['b'])>.94 and area(a['b'])<.8*area(b)}
        return len(ps)>=2


    def _36_ink(mask):
        """Normalize connected interior glyph ink, preserving aspect ratio."""
        import numpy as np
        from PIL import Image
        if mask.size==0:return None
        y,x=np.where(mask)
        if len(x)<8:return None
        # Reject clipped characters, frame borders and external line fragments.
        if min(x)==0 or min(y)==0 or max(x)==mask.shape[1]-1 or max(y)==mask.shape[0]-1:return None
        w=max(x)-min(x)+1;h=max(y)-min(y)+1
        if w<4 or h<3 or not .35<=w/h<=3.5:return None
        sub=mask[min(y):max(y)+1,min(x):max(x)+1]
        if sub.mean()>.78:return None
        scale=36/max(w,h);W=max(1,round(w*scale));H=max(1,round(h*scale))
        a=np.asarray(Image.fromarray((sub*255).astype('uint8')).resize((W,H),Image.Resampling.BILINEAR))>90
        out=np.zeros((48,48),dtype=bool);xx=(48-W)//2;yy=(48-H)//2;out[yy:yy+H,xx:xx+W]=a
        return np.column_stack(np.where(out))

    _36_TEMPLATES=None
    def _36_templates():
        """Analytic nominal symbols plus competing shapes. No source-specific samples."""
        import numpy as np
        from PIL import Image,ImageDraw
        nonlocal _36_TEMPLATES
        if _36_TEMPLATES is not None:return _36_TEMPLATES
        out={}
        def add(name,fn):
            for w in (2,4,6):
                a=Image.new('L',(84,84),0);d=ImageDraw.Draw(a);fn(d,w)
                t=_36_ink(np.asarray(a)>0)
                if t is not None:out.setdefault(name,[]).append(t)
        for h in (19,25,31):
            # Upper semicircle, with or without chord, in ordinary horizontal frames.
            add('线轮廓度',lambda d,w,h=h:d.arc((12,42-h,72,42+h),180,360,fill=255,width=w))
            add('面轮廓度',lambda d,w,h=h:(d.arc((12,42-h,72,42+h),180,360,fill=255,width=w),d.line((12,42,72,42),fill=255,width=w)))
        for rad in (22,28):
            add('圆度',lambda d,w,r=rad:d.ellipse((42-r,42-r,42+r,42+r),outline=255,width=w))
            add('同心度',lambda d,w,r=rad:(d.ellipse((42-r,42-r,42+r,42+r),outline=255,width=w),d.ellipse((42-r*.55,42-r*.55,42+r*.55,42+r*.55),outline=255,width=w)))
            add('位置度',lambda d,w,r=rad:(d.ellipse((42-r,42-r,42+r,42+r),outline=255,width=w),d.line((8,42,76,42),fill=255,width=w),d.line((42,8,42,76),fill=255,width=w)))
            add('直径前缀',lambda d,w,r=rad:(d.ellipse((42-r,42-r,42+r,42+r),outline=255,width=w),d.line((11,73,73,11),fill=255,width=w)))
        add('垂直度',lambda d,w:(d.line((12,68,72,68),fill=255,width=w),d.line((42,14,42,68),fill=255,width=w)))
        add('平行度',lambda d,w:(d.line((16,68,40,14),fill=255,width=w),d.line((44,68,68,14),fill=255,width=w)))
        add('平面度',lambda d,w:d.line([(12,62),(27,22),(72,22),(57,62),(12,62)],fill=255,width=w))
        add('倾斜度',lambda d,w:d.line([(72,68),(12,68),(62,20)],fill=255,width=w))
        add('圆跳动',lambda d,w:(d.line((15,69,68,16),fill=255,width=w),d.line([(50,19),(68,16),(65,34)],fill=255,width=w)))
        add('全跳动',lambda d,w:(d.line((10,63,56,17),fill=255,width=w),d.line([(39,20),(56,17),(53,34)],fill=255,width=w),d.line((28,74,74,28),fill=255,width=w),d.line([(57,31),(74,28),(71,45)],fill=255,width=w)))
        add('对称度',lambda d,w:(d.line((26,23,58,23),fill=255,width=w),d.line((10,42,74,42),fill=255,width=w),d.line((26,61,58,61),fill=255,width=w)))
        add('圆柱度',lambda d,w:(d.ellipse((22,22,62,62),outline=255,width=w),d.line((8,62,34,10),fill=255,width=w),d.line((50,74,76,22),fill=255,width=w)))
        # Competing ordinary OCR glyphs deliberately prevent a number or letter
        # from being classified as the nearest nominal symbol.
        add('普通0',lambda d,w:d.ellipse((23,12,61,72),outline=255,width=w))
        add('普通8',lambda d,w:(d.ellipse((23,10,61,43),outline=255,width=w),d.ellipse((20,39,64,75),outline=255,width=w)))
        add('普通X',lambda d,w:(d.line((18,18,66,66),fill=255,width=w),d.line((18,66,66,18),fill=255,width=w)))
        add('普通A',lambda d,w:(d.line([(14,72),(42,12),(70,72)],fill=255,width=w),d.line((26,48,58,48),fill=255,width=w)))
        add('普通斜线',lambda d,w:d.line((12,72,72,12),fill=255,width=w))
        _36_TEMPLATES=out
        return out

    def _36_symbol_scores(mask):
        import numpy as np
        a=_36_ink(mask)
        if a is None:return []
        scores=[]
        for name,ts in _36_templates().items():
            vals=[]
            for t in ts:
                delta=a[:,None,:].astype('float32')-t[None,:,:]
                dist=np.sum(delta*delta,axis=2)
                vals.append(float((np.sqrt(dist.min(axis=0)).mean()+np.sqrt(dist.min(axis=1)).mean())/2))
            scores.append((min(vals),name))
        return sorted(scores)

    def _36_read_symbol(image,b,allowed):
        """Require agreement at two thresholds and a margin over competing glyphs."""
        import numpy as np
        x,y,X,Y=b;h=Y-y
        if h<12 or X-x<10:return None
        results=[]
        for frac,thr in ((.085,165),(.12,210)):
            margin=max(1,round(frac*h))
            crop=(round(x)+margin,round(y)+margin,round(X)-margin,round(Y)-margin)
            if crop[2]<=crop[0] or crop[3]<=crop[1]:return None
            a=np.asarray(image.crop(crop).convert('L'))
            s=_36_symbol_scores(a<thr)
            if len(s)<2 or s[0][1] not in allowed or s[0][0]>1.75 or s[1][0]-s[0][0]<.48:return None
            results.append(s[0])
        if results[0][1]!=results[1][1]:return None
        return results[0][1],max(x[0] for x in results)

    def _36_visual_frames(data,image,root,source,records,valid,markers,audit):
        """Re-read the actual first cell of a detected closed GDT frame.
    Only novel profile symbols are promoted; no synthetic symbol result is
    treated as real drawing evidence. Other existing symbols compete in scoring."""
        if image is None or list(image.size)!=list(data['image_size_px']):return
        from numbering import _section_numbered_finish; raw_rows = _section_numbered_finish().raw_rows; char_lines = _section_numbered_finish().char_lines; cell_text = _section_numbered_finish().cell_text
        pth=next(root.glob('geometry/*/geometry_result.json'),None)
        if pth is None:return
        frames=load(pth).get('frames',[])
        if not frames:return
        raw=raw_rows(root,data['image_size_px']);chars=char_lines(source,root,data['image_size_px'])
        rows=data['items'];found=set()
        allowed={'线轮廓度','面轮廓度','倾斜度','全跳动','圆柱度','对称度'}
        for f in frames:
            b=box(f);cells=f.get('cell_bboxes_px',[])
            if not b or not 2<=len(cells)<=6 or not valid(b):continue
            s=_36_read_symbol(image,cells[0],allowed)
            if not s:continue
            typ,score=s
            tt=[cell_text(c,raw,chars) for c in cells]
            vals=[]
            for t in tt[1]:
                m=re.fullmatch(r'(Ø)?('+N+r')(CZ)?',t,re.I)
                if m:vals.append((m[2],bool(m[1]),bool(m[3])))
            if not vals or len({(dec(v),z,c) for v,z,c in vals})!=1:continue
            v,dia,cz=vals[0]
            if dec(v) is None or dec(v)<=0:continue
            datums=[];good=True
            for cell in tt[2:]:
                ds={x for x in cell if re.fullmatch(r'[A-Z](?:-[A-Z])?',x)}
                if len(ds)!=1:good=False;break
                datums.append(next(iter(ds)))
            if not good:continue
            if typ in ('倾斜度','全跳动','对称度') and not datums:continue
            if typ=='圆柱度' and datums:continue
            if len(set(datums))!=len(datums):continue
            # Never guess a circled modifier from a plain letter, and never drop
            # previously read modifiers. Only revise a complete same-value row.
            hits=[r for r in rows if box(r) and ov(box(r),b)>.75]
            if len(hits)>1:continue
            old=hits[0] if hits else None
            p=parsed(typ,('Ø' if dia else '')+v,unit='mm',quantity=1,datums=datums,modifiers=['CZ'] if cz else [],zone='diameter' if dia else None)
            p['description']=_36_descr(p)
            if old:
                q=old.get('parsed',{});ovalue=str(q.get('value') or '').lstrip('Ø')
                if protected(old) or not eq(ovalue,v) or q.get('components') or q.get('fit'):continue
                if q.get('type')==typ:continue
                if q.get('datums') and list(q['datums'])!=datums:continue
                if q.get('modifiers') and list(q['modifiers'])!=p['modifiers']:continue
                if q.get('type') not in GENERIC|{'几何公差','几何公差（类型待确认）','待确认','圆跳动','位置度','平面度','圆度','线轮廓度','面轮廓度','垂直度','平行度','倾斜度','全跳动','圆柱度','对称度'}:continue
                before=copy.deepcopy(q)
                old.setdefault('evidence',{})['c1236_frame']={'before':before,'symbol_score':score,'cells':tt}
                old['parsed']=p;old['description']=p['description'];old['bbox_px']=b;old['bbox_scope']='whole_frame'
                audit['changed'].append({'id':old['id'],'number':old.get('source_number'),'before_type':before['type'],'updates':{'type':typ},'symbol_score':score})
            else:
                # No invented original number. A numbered sheet needs a unique
                # nearby marker confirmed by its own independent evidence.
                options=[]
                for m in markers:
                    mb=box(m);n=key(m.get('number'))
                    if not mb or not n or not _36_marker_ok(m,records,markers):continue
                    if any(key(r.get('source_number'))==n for r in rows):continue
                    g=gap(b,mb)/max(1,short(mb))
                    if g<1.1 and ov(b,mb)<.10:options.append((g,m))
                options.sort(key=lambda x:x[0])
                mark=None
                if options and (len(options)==1 or options[1][0]-options[0][0]>.50):mark=options[0][1]
                if markers and not mark:continue
                if any(box(m) and m is not mark and gap(box(m),b)/max(1,short(box(m)))<.8 for m in markers):continue
                row=_36_row(p,b,' | '.join('/'.join(t) for t in tt),'图中闭合公差框＋首格符号双阈值一致＋各单元文字完整','F-'+str(f.get('candidate_id')),mark)
                row['bbox_scope']='whole_frame';row['evidence']['c1236_frame']={'symbol_score':score,'cells':tt}
                rows.append(row);audit['added'].append({'id':row['id'],'type':typ,'value':p['value'],'number':row.get('source_number'),'symbol_score':score})



    def _36_visual_diameter(data,image,markers,audit):
        """Recover a physically printed diameter sign omitted by OCR. We inspect
    only the glyph-sized strip BEFORE an already detected scalar annotation,
    not its first numeric character (an 8 can also contain two holes)."""
        import numpy as np
        from PIL import Image
        rows=data['items'];W,H=image.size
        for r in rows:
            p=r.get('parsed',{});b=box(r)
            if not b or protected(r) or p.get('type') not in GENERIC or p.get('basic') or p.get('fit') or p.get('components') or p.get('datums') or p.get('modifiers') or p.get('limit_mode'):continue
            if dec(p.get('value')) is None:continue
            # This is an existing original-number dimension. Do not invent a
            # cylindrical feature from a small adjacent unrelated drafting glyph.
            if not r.get('source_number'):continue
            texts=raw_strings(r)
            if not texts or any(re.search(r'[ØR°]|[A-Za-z]',t) for t in texts):continue
            if not any(re.fullmatch(r'\(?'+N+r'(?:±'+N+r')?\)?',t) for t in texts):continue
            x,y,X,Y=b;w=X-x;h=Y-y;s=min(w,h)
            if s<15 or max(w,h)/s<1.32:continue
            if w>=h:opts=[([x-1.20*s,y-.12*s,x+.03*s,Y+.12*s],0)]
            else:opts=[([x-.12*s,y-1.20*s,X+.12*s,y+.03*s],270),([x-.12*s,Y-.03*s,X+.12*s,Y+1.20*s],90)]
            proofs=[]
            for q,rotation in opts:
                if not check_box(q,[W,H]):continue
                if any(o is not r and box(o) and ov(box(o),q)>.30 for o in rows):continue
                if any(box(m) and ov(box(m),q)>.15 for m in markers):continue
                tile=image.crop(tuple(map(round,q))).convert('L')
                if rotation:tile=tile.transpose(Image.Transpose.ROTATE_90 if rotation==90 else Image.Transpose.ROTATE_270)
                a=np.asarray(tile);coords=np.where(a<165)
                if len(coords[0])<8:continue
                hh=coords[0].max()-coords[0].min()+1;ww=coords[1].max()-coords[1].min()+1
                if not (.50*s<=hh<=1.18*s and .36*s<=ww<=1.15*s):continue
                g=_36_read_symbol(tile,[0,0,tile.width,tile.height],{'直径前缀'})
                if g and g[1]<=1.2:proofs.append((q,g[1]))
            if len(proofs)!=1:continue
            old=copy.deepcopy(p);p['type']='直径';p['display_value']=None
            r['description']=p['description']=_36_descr(p)
            r.setdefault('evidence',{})['c1236_diameter']={'previous_type':old['type'],'prefix_bbox':proofs[0][0],'score':proofs[0][1]}
            audit['changed'].append({'id':r['id'],'number':r.get('source_number'),'before_type':old['type'],'updates':{'type':'直径'},'prefix_bbox':proofs[0][0],'symbol_score':proofs[0][1]})

    def _36_reread(data,image,root,source,records,valid,markers,fused,zone):
        """Bounded native-resolution local reread of unresolved graphic annotations.
    Each crop must come from an actual source text/marker candidate. New results
    still pass the exact geometry, scope, conflict and consensus gates below."""
        import os
        from PIL import Image,ImageOps
        report={'crops':0,'calls':0,'observations':0,'errors':[]}
        if image is None or os.getenv('CAD_C1236_REREAD','1')=='0':return [],report
        rows=data['items'];size=data['image_size_px'];seeds=[]
        limits=_selection_ocr_bounds(root)
        def accept_seed(b,priority,reason):
            if not b or not valid(b) or not check_box(b,size) or not _selection_seed_allowed(b,limits):return
            if any(box(r) and ov(box(r),b)>.68 and r.get('parsed',{}).get('value') is not None for r in rows):return
            if any(box(m) and ov(b,box(m))>.3 for m in markers):return
            h=short(b)
            if h<6 or max(b[2]-b[0],b[3]-b[1])>18*h:return
            if any(ov(b,q[1])>.5 for q in seeds):return
            seeds.append((priority,b,reason))
        # Original numbers missing from output: only actual, unique close candidate
        # positions, not a page-wide scan.
        existing={key(r.get('source_number')) for r in rows if r.get('source_number')}
        for m in markers:
            if key(m.get('number')) in existing or not _36_marker_ok(m,records,markers):continue
            co=m.get('candidates') or []
            if co and co[0].get('score',99)<1.1 and (len(co)==1 or co[1]['score']-co[0]['score']>.3):
                accept_seed(box(fused.get(co[0]['id'],{})),0,'原号近邻候选')
        if zone and not existing:
            for a in records:
                if a['src']!='O' or a['alt']!=0 or not inside_zone(a['b'],zone):continue
                t=norm(a['t'])
                if not 1<=len(t)<=24 or not re.search(r'\d|±|°',t):continue
                if re.search(r'工艺|图号|备注|材料|检验|日期|型号|比例',t):continue
                # Prefer incomplete/low-quality vertical snippets, which are a major
                # source of lost angular and tolerance callouts.
                if a['p'] is None or a['c']<.89:accept_seed(a['b'],1 if '±' in t or '°' in t or '+' in t else 2,'图形区残缺文字')
        if not seeds:return [],report
        seeds.sort(key=lambda x:(x[0],short(x[1])))
        # Deliberate fixed workload ceiling: no full-page extra OCR or cloud calls.
        seeds=seeds[:10];new=[];doc=None;page=None
        try:
            from rapidocr_onnxruntime import RapidOCR
            engine=RapidOCR(text_score=.5,max_side_len=3000,det_limit_side_len=736,det_limit_type='min',
                            width_height_ratio=-1,min_height=1,det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,
                            intra_op_num_threads=2,inter_op_num_threads=1)
            if source and Path(source).suffix.lower()=='.pdf' and (root/'pdf'/'text_layer.json').is_file():
                try:
                    import fitz
                    meta=load(root/'pdf'/'text_layer.json')
                    doc=fitz.open(str(source));page=doc[int(meta.get('page_number',1))-1]
                    sx,sy=size[0]/page.rect.width,size[1]/page.rect.height
                    if page.rotation or abs(sx/sy-1)>.015:page=None
                except Exception:page=None
            for k,(_,b,why) in enumerate(seeds):
                h=short(b);a=max(0,math.floor(b[0]-.9*h));y=max(0,math.floor(b[1]-.9*h));c=min(size[0],math.ceil(b[2]+.9*h));d=min(size[1],math.ceil(b[3]+.9*h))
                if c<=a or d<=y:continue
                scale=min(3.0,1500/max(c-a,d-y))
                if scale<1.2:continue
                if page is not None:
                    try:
                        import fitz
                        pix=page.get_pixmap(matrix=fitz.Matrix(sx*scale,sy*scale),clip=fitz.Rect(a/sx,y/sy,c/sx,d/sy),alpha=False)
                        tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);ox=pix.x/scale;oy=pix.y/scale
                    except Exception:
                        tile=image.crop((a,y,c,d)).resize((round((c-a)*scale),round((d-y)*scale)),Image.Resampling.LANCZOS);ox=a;oy=y
                else:
                    tile=image.crop((a,y,c,d)).resize((round((c-a)*scale),round((d-y)*scale)),Image.Resampling.LANCZOS);ox=a;oy=y
                report['crops']+=1
                vertical=b[3]-b[1]>1.25*(b[2]-b[0])
                modes=((90,False),(270,True)) if vertical else ((0,False),(0,True))
                for idx,(rot,enhanced) in enumerate(modes):
                    view=ImageOps.autocontrast(tile.convert('L')).convert('RGB') if enhanced else tile
                    if rot:view=view.transpose(Image.Transpose.ROTATE_90 if rot==90 else Image.Transpose.ROTATE_270)
                    report['calls']+=1
                    try:raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
                    except Exception as exc:report['errors'].append(str(exc));continue
                    for points,t,conf in raw or []:
                        try:
                            conf=float(conf);p=_36_parse(t)
                            if not p or conf<.86 or len(points)!=4:continue
                            coords=[]
                            for x,z in points:
                                if rot==90:x,z=tile.width-z,x
                                elif rot==270:x,z=z,tile.height-x
                                coords.append((x/scale+ox,z/scale+oy))
                            xs,ys=zip(*coords);bb=[min(xs),min(ys),max(xs),max(ys)]
                            if not check_box(bb,size) or not valid(bb) or ov(bb,b)<.50 or gap(bb,b)>0 or area(bb)>5*area(b):continue
                            if any(box(r) and ov(box(r),bb)>.65 and r.get('parsed',{}).get('value') is not None for r in rows):continue
                            new.append({'b':bb,'t':str(t),'c':conf,'p':p,'pass_':f'c1236_roi{k}_{idx}','src':'O','line':f'C1236-ROI-{k}','alt':idx,'reason':why})
                        except (TypeError,ValueError,ArithmeticError,IndexError):continue
        except Exception as exc:report['errors'].append(str(exc))
        finally:
            if doc is not None:doc.close()
        report['observations']=len(new)
        return new,report

    def reconcile36(data,image,root,source=None,*,replay=False):
        root=Path(root);rows=data['items'];size=data.get('image_size_px');audit={'revision':LOCAL_REVISION,'added':[],'changed':[],'linked':[]}
        if not size or len(size)!=2:return audit
        records=_36_records(root,size)
        valid,classified=scope_guard(data,root,[],image,replay)
        zone=_36_zone(records)
        np=root/'number'/'result.json';fp=root/'fusion'/'result.json'
        markers=load(np).get('original_links',[]) if np.is_file() else []
        marker_boxes=[box(m) for m in markers if box(m)]
        fused={g['id']:g for g in load(fp).get('text_groups',[])} if fp.is_file() else {}
        if not replay and image is not None:
            extra,scan=_36_reread(data,image,root,source,records,valid,markers,fused,zone)
            records.extend(extra);audit['reread']=scan
        gs=_36_clusters(records)
        def ok(g):
            b=g['b'];return valid(b) and not any(ov(b,c)>.4 for c in marker_boxes) and not _36_conflict(g,gs)
        # 1. Existing fields: only a same-position, same-nominal, complete reading
        # can upgrade a generic type or restore a missing fit / tolerance. Never
        # swap an already assigned inspection number.
        for r in rows:
            if protected(r) or not box(r):continue
            p=r.get('parsed',{});b=box(r)
            if p.get('value') is None or p.get('components') or p.get('datums') or p.get('modifiers'):continue
            hits=[]
            for g in gs:
                q=g['a']['p'];pdf,passes_=_36_support(g,.88)
                if not _36_same_value(p,q) or not (pdf or passes_>=2) or ov(b,g['b'])<.90 or ratio(b,g['b'])<.55 or not ok(g):continue
                hits.append(g)
            if len(hits)!=1:continue
            g=hits[0];q=g['a']['p'];updates={}
            if p.get('type') in GENERIC and q.get('type') in ('直径','半径','角度','球径','球半径') and not p.get('basic'):
                updates['type']=q['type']
            if (p.get('type')==q.get('type') or p.get('type') in GENERIC and q.get('type') in GENERIC or 'type' in updates):
                for k in ('fit','upper_deviation','lower_deviation','upper_limit','lower_limit','limit_mode'):
                    if p.get(k) is None and q.get(k) is not None:updates[k]=q[k]
                if q.get('quantity',1)>1 and (p.get('quantity') or 1)==1:updates['quantity']=q['quantity']
            if not updates:continue
            # Avoid contradictory tolerance pairs or silently changing a true range.
            if any(p.get(k) is not None and q.get(k) is not None and not eq(p[k],q[k]) for k in ('upper_deviation','lower_deviation','fit','limit_mode')):continue
            before=copy.deepcopy(p);p.update(updates)
            if 'type' in updates:
                if q.get('type')=='角度':p['unit']='°'
                p['display_value']=q.get('display_value')
                r['description']=p['description']=_36_descr(p)
            else:
                ds=r.get('description') or ''
                if 'fit' in updates and p['fit'] not in ds:ds=ds.rstrip('。')+'，公差带代号为'+p['fit']+'。'
                if 'upper_deviation' in updates or 'lower_deviation' in updates:
                    if not re.search('公差|偏差',ds):ds=ds.rstrip('。')+'，上偏差为'+str(p.get('upper_deviation'))+'，下偏差为'+str(p.get('lower_deviation'))+'。'
                if 'quantity' in updates:ds=_36_descr(p)
                r['description']=p['description']=ds or _36_descr(p)
            r.setdefault('evidence',{})['c1236_fields']={'before':before,'source':g['a']['t'],'updates':updates}
            audit['changed'].append({'id':r['id'],'number':r.get('source_number'),'before_type':before.get('type'),'updates':updates,'raw':g['a']['t']})
        # 2. Worksheet graphic area. Region derived from headers, not a hard-coded
        # page profile. No output from the parts/inspection table or its text.
        if zone and not any(r.get('source_number') for r in rows):
            for g in sorted(gs,key=lambda v:-v['a']['c']):
                b=g['b'];q=g['a']['p'];pdf,k=_36_support(g,.82)
                if not inside_zone(b,zone) or not ok(g) or any(box(r) and ov(box(r),b)>.38 for r in rows):continue
                # An annotated tolerance or angular value needs explicit notation.
                if not(q.get('reference') or q.get('upper_deviation') is not None or q.get('type') in ('角度','直径','半径','倒角')):continue
                geo=any(ov(b,c)>.75 and ratio(b,c)>.45 for c in classified)
                corroborated=g['a']['src']=='O' and g['a']['c']>=.85 and _36_note_confirms(g,records,zone)
                if not ((k>=2 and g['a']['c']>=.86) or (pdf and k>=1 and g['a']['c']>=.92) or corroborated):continue
                # If the exact span is an OCR duplicate, or lies outside the
                # independently classified graphical dimension cluster, do not add it.
                if not geo and not (q.get('upper_deviation') is not None and (k>=2 or corroborated)):continue
                r=_36_row(q,b,g['a']['t'],'工作单元图形区：完整图形文字由多次读数或独立表内原文明示尺寸辅证，非表格位置',str(round(b[0]))+'-'+str(round(b[1])))
                rows.append(r);audit['added'].append({'id':r['id'],'type':q['type'],'value':q['value'],'text':g['a']['t']})
        # 3. Unresolved original number: recover only a close, unambiguous whole
        # text candidate corroborated by PDF/OCR or distinct OCR passes.
        existing={key(r.get('source_number')) for r in rows if key(r.get('source_number'))}
        for m in markers:
            n=key(m.get('number'));mb=box(m)
            if n in existing or not _36_marker_ok(m,records,markers):continue
            links=m.get('candidates') or []
            if not links:continue
            best=links[0];score=best.get('score',99);margin=links[1]['score']-score if len(links)>1 else 99
            if score>.65 or margin<.65 or best['id'] not in fused:continue
            fb=box(fused[best['id']])
            if not fb:continue
            def alignment(o,b):
                z=box(o)
                if not z:return 99.
                # For a horizontal annotation, compare baseline/vertical alignment;
                # for rotated text, compare the cross-axis horizontal alignment.
                axis=1 if b[2]-b[0]>=b[3]-b[1] else 0
                return abs(center(z)[axis]-center(b)[axis])/max(1,short(z))
            if any(o is not m and (o.get('candidates') or []) and o['candidates'][0]['id']==best['id']
                   and o['candidates'][0]['score']<score+.45
                   and not (alignment(m,fb)<.24 and alignment(o,fb)>.70 and o['candidates'][0]['score']>score+.18)
                   for o in markers):continue
            candidates=[]
            for g in gs:
                b=g['b'];pdf,k=_36_support(g,.88)
                if not (pdf and k>=1 or k>=2) or not ok(g) or ov(b,fb)<.78 or ratio(b,fb)<.40:continue
                if gap(b,mb)>1.1*max(1,short(mb)) or ov(b,mb)>.12:continue
                if any(o is not m and box(o) and gap(b,box(o))/max(1,short(box(o)))+.20<gap(b,mb)/max(1,short(mb)) for o in markers):continue
                candidates.append(g)
            if len(candidates)!=1:continue
            g=candidates[0];q=g['a']['p'];b=g['b']
            hits=[r for r in rows if box(r) and ov(box(r),b)>.55]
            if hits:
                if len(hits)!=1 or protected(hits[0]) or hits[0].get('source_number') or not _36_same_value(hits[0]['parsed'],q):continue
                r=hits[0]
                if r['parsed'].get('type')!=q.get('type') and not (r['parsed'].get('type') in GENERIC and q.get('type') in GENERIC):continue
                r.update(source_number=str(m['number']),number=str(m['number']),draw_new=False)
                r.setdefault('evidence',{})['numbering']=copy.deepcopy(m);r['evidence']['numbering']['status']='proposed_link'
                audit['linked'].append({'id':r['id'],'number':n,'text':g['a']['t']})
            else:
                r=_36_row(q,b,g['a']['t'],'原号轮廓与独立文字读数一致，唯一近邻关联','N-'+str(m['id']),m)
                rows.append(r);audit['added'].append({'id':r['id'],'number':n,'value':q['value'],'text':g['a']['t']})
            existing.add(n)
        # The raster proof is deliberately separate from JSON replay. If the local
        # graphic detector cannot verify a frame, earlier results remain available.
        if not replay and image is not None:
            for label,fn in (
                ('frames',lambda d,a:_36_visual_frames(d,image,root,source,records,valid,markers,a)),
                ('diameter',lambda d,a:_36_visual_diameter(d,image,markers,a))):
                visual=copy.deepcopy(data);va={'added':[],'changed':[]}
                try:
                    fn(visual,va)
                    json.dumps(visual,ensure_ascii=False,allow_nan=False)
                    data.clear();data.update(visual);rows=data['items']
                    audit['added'].extend(va['added']);audit['changed'].extend(va['changed'])
                except Exception as exc:audit.setdefault('visual_warnings',[]).append({'stage':label,'error':str(exc)})
        counts=data.setdefault('counts',{});counts.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        old=_apply_before_36(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            a=reconcile36(trial,image,root,source,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial)
            old=data['c1235_accuracy']
        except Exception as e:
            a={'revision':LOCAL_REVISION,'error':str(e),'fallback':'C12.35-FINAL unchanged'}
            print('C12.36 保留此前结果：',str(e),flush=True)
        old['local_revision']=LOCAL_REVISION;old['c1236']=a
        if not a.get('error'):
            print('C12.36 本地：补检',len(a['added']),'字段修正',len(a['changed']),'原号恢复',len(a['linked']),flush=True)
        return old

    # C12.37: recover independently classified complete graphic annotations.
    _apply_before_37=apply

    def reconcile37(data,image,root,source=None,*,replay=False):
        root=Path(root); rows=data['items']; size=data['image_size_px']
        audit={'revision':'C12.37','added':[],'changed':[],'linked':[]}
        valid,classified=scope_guard(data,root,[],image,replay)
        records=_36_records(root,size)
        np=root/'number'/'result.json'
        markers=load(np).get('original_links',[]) if np.is_file() else []
        mb=[box(m) for m in markers if box(m)]
        gs=_36_clusters(records)
        # Explicit callouts can be recovered outside worksheet layouts too, but
        # only with independent region classification and corroborated reading.
        for g in gs:
            b=g['b']; p=g['a']['p']; pdf,k=_36_support(g,.90)
            if not valid(b) or any(ov(b,m)>.25 for m in mb) or _36_conflict(g,gs):continue
            if not (pdf and k>=1 or k>=2):continue
            if not any(ov(b,c)>.85 and ratio(b,c)>.55 for c in classified):continue
            if p.get('type') in GENERIC and not (p.get('upper_deviation') is not None or p.get('fit') or p.get('reference') or p.get('basic')):continue
            if p.get('type') not in GENERIC|{'直径','半径','角度','螺纹','倒角','球径','球半径','表面粗糙度'}:continue
            hits=[r for r in rows if box(r) and ov(box(r),b)>.45]
            if hits:continue
            # Do not create a new number beside an unresolved original marker.
            if any(gap(b,m)<1.5*short(m) for m in mb):continue
            r=_36_row(p,b,g['a']['t'],'图形尺寸区独立分类与多源完整标注一致','37-'+str(round(b[0]))+'-'+str(round(b[1])))
            rows.append(r);audit['added'].append(r['id'])
        # Recover explicit diameter/radius/angle prefixes in existing raw text;
        # require matching nominal and preserve all tolerance/quantity fields.
        for r in rows:
            p=r.get('parsed',{}); b=box(r)
            if not b or protected(r) or p.get('type') not in GENERIC or p.get('components') or p.get('datums'):continue
            opts=[]
            for g in gs:
                q=g['a']['p']; pdf,k=_36_support(g,.88)
                if q.get('type') not in ('直径','半径','角度','球径','球半径') or not _36_same_value(p,q):continue
                if not valid(g['b']) or ov(b,g['b'])<.8 or ratio(b,g['b'])<.45 or _36_conflict(g,gs):continue
                if not (pdf or k>=2):continue
                opts.append(q)
            if len({q['type'] for q in opts})!=1:continue
            q=opts[0];before=p['type'];p['type']=q['type'];p['unit']='°' if q['type']=='角度' else 'mm'
            p['display_value']=q.get('display_value');r['description']=p['description']=_36_descr(p)
            r.setdefault('evidence',{})['c1237_type']={'before':before,'type':p['type']};audit['changed'].append(r['id'])
        # Link a unique existing unnumbered row to a confirmed original marker
        # only when the fusion link and spatial overlap both identify that row.
        fp=root/'fusion'/'result.json'; fused={g['id']:g for g in load(fp).get('text_groups',[])} if fp.is_file() else {}
        used={key(r.get('source_number')) for r in rows}
        for m in markers:
            n=key(m.get('number')); b=box(m); links=m.get('candidates') or []
            if n in used or not _36_marker_ok(m,records,markers) or not links:continue
            best=links[0];score=best.get('score',99)
            if score>.8 or len(links)>1 and links[1]['score']-score<.55:continue
            fb=box(fused.get(best['id'],{}))
            if not fb or not valid(fb) or gap(b,fb)>1.4*short(b):continue
            if any(o is not m and (o.get('candidates') or [{}])[0].get('id')==best['id'] for o in markers):continue
            hits=[r for r in rows if box(r) and ov(box(r),fb)>.8 and ratio(box(r),fb)>.5]
            if len(hits)!=1:continue
            r=hits[0]
            if protected(r) or r.get('source_number'):continue
            r.update(source_number=str(m['number']),number=str(m['number']),draw_new=False)
            r.setdefault('evidence',{})['numbering']=copy.deepcopy(m);r['evidence']['numbering']['status']='proposed_link'
            used.add(n);audit['linked'].append(r['id'])
        data.setdefault('counts',{}).update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        old=_apply_before_37(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            a=reconcile37(trial,image,root,source,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);old=data['c1235_accuracy']
        except Exception as exc:
            a={'revision':'C12.37','error':str(exc),'fallback':'C12.36'}
        old['local_revision']='C12.37';old['c1237']=a
        print('C12.37 本地：',a,flush=True)
        return old

    # C12.38: retain the evidence of closed basic-dimension frames and suppress
    # ambiguous variable-label clusters and repeated roughness legend entries.
    _apply_before_38=apply

    def reconcile38(data,image,root,source=None,*,replay=False):
        root=Path(root);rows=data['items'];size=data['image_size_px']
        audit={'revision':'C12.38','removed':[],'changed':[]}
        valid,_=scope_guard(data,root,[],image,replay)
        # M1/M2/etc can be thread specifications or variable/feature labels.
        # Only a cluster of ambiguous newly recovered bare labels is rejected;
        # leave established or explicit pitch/fit/quantity thread calls untouched.
        naked=[]
        for r in rows:
            p=r.get('parsed',{});b=box(r);ts=raw_strings(r)
            if not b or protected(r) or r.get('source_number') or not str(r.get('id','')).startswith('C1236-37-'):continue
            if p.get('type')=='螺纹' and ts and all(re.fullmatch(r'M[1-9]\d?',t,re.I) for t in ts):
                naked.append(r)
        remove={}
        if len({r['parsed']['value'] for r in naked})>=2:
            for r in naked:remove[r['id']]='孤立M数字标签组，无螺纹引出/直径、螺距或公差证据'
        # General roughness legends often list different Rz/Ra values aligned
        # side-by-side. Reject only a newly recovered repeated legend token, not
        # a separately located actual surface callout or a unique legend value.
        rough=[r for r in rows if box(r) and r.get('parsed',{}).get('type')=='表面粗糙度']
        fresh=[r for r in rough if str(r.get('id','')).startswith('C1236-37-') and not protected(r) and not r.get('source_number')]
        for r in fresh:
            b=box(r);p=r['parsed'];s=short(b)
            if not any(o is not r and _36_same_value(p,o['parsed']) and not str(o.get('id','')).startswith('C1236-37-') and gap(b,box(o))>5*s for o in rough):continue
            for o in fresh:
                if o is r or _36_same_value(p,o['parsed']):continue
                c=box(o)
                if abs(center(b)[1]-center(c)[1])<.35*max(s,short(c)) and gap(b,c)<4*max(s,short(c)):
                    remove[r['id']]='粗糙度汇总排列中已有独立位置的同参数标注';break
        if remove:
            rows[:]=[r for r in rows if r.get('id') not in remove]
            audit['removed']=[{'id':k,'reason':v} for k,v in remove.items()]
        # Reattach a basic-dimension flag only to a matching scalar row.  The
        # details module must have actually recognized an enclosing shape, not
        # simply inferred it from the numerical value.
        dp=root/'details'/'result.json'
        if dp.is_file():
            dd=load(dp)
            if list(dd.get('image_size_px',[]))==list(size):
                candidates=[q for q in dd.get('items',[]) if q.get('basic') and box(q) and q.get('bbox_scope')=='whole_annotation'
                  and any('单格矩形轮廓' in str(x) or '方框及右上角圆形字符' in str(x) for x in q.get('review_reasons',[]))]
                for r in rows:
                    p=r.get('parsed',{});b=box(r)
                    if not b or protected(r) or p.get('basic') or p.get('reference') or p.get('fit') or p.get('datums') or p.get('modifiers') or p.get('components') or p.get('limit_mode') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None:continue
                    if p.get('type') not in GENERIC|{'直径','半径','角度'} or not valid(b):continue
                    opts=[]
                    for q in candidates:
                        c=box(q)
                        if not valid(c) or not _36_same_value(p,q) or ov(b,c)<.85 or ratio(b,c)<.45:continue
                        if p['type']!=q['type'] and not (p['type'] in GENERIC and q['type'] in GENERIC):continue
                        # Integer-only generic boxes are especially prone to
                        # false matches with the original inspection bubbles.
                        if p['type'] in GENERIC and '.' not in str(p.get('value')):continue
                        if any(o is not r and box(o) and ov(box(o),c)>.8 and _36_same_value(o.get('parsed',{}),q) for o in rows):continue
                        opts.append(q)
                    if len(opts)!=1:continue
                    q=opts[0]
                    p['basic']=True
                    r['description']=p['description']=_36_descr(p)
                    r.setdefault('evidence',{})['c1238_basic']={'bbox_px':box(q),'reasons':q.get('review_reasons',[]),'raw_text':q.get('raw_text')}
                    audit['changed'].append({'id':r['id'],'basic':True})
        data.setdefault('counts',{}).update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        old=_apply_before_38(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            a=reconcile38(trial,image,root,source,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);old=data['c1235_accuracy']
        except Exception as exc:
            a={'revision':'C12.38','error':str(exc),'fallback':'C12.37'}
        old['local_revision']='C12.38';old['c1238']=a
        print('C12.38 本地：',a,flush=True)
        return old
    # C12.39: independently recover diameter glyphs within OCR boxes, restore
    # complete explicitly printed fields, and recover unambiguous closed frames.
    _apply_before_39=apply

    def _39_components(mask):
        import numpy as np
        try:
            import cv2
            n,lab,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=8)
            return [(lab==i,tuple(map(int,stats[i,:4]))) for i in range(1,n) if stats[i,4]>=3]
        except ImportError:
            from scipy.ndimage import label,find_objects
            lab,n=label(mask,structure=np.ones((3,3)))
            return [(lab==i,(s[1].start,s[0].start,s[1].stop-s[1].start,s[0].stop-s[0].start)) for i,s in enumerate(find_objects(lab),1) if s and (lab[s]==i).sum()>=3]

    def _39_dia_component(mask):
        """Two diagonally separated enclosed regions of a slashed circular glyph.
    Unlike template nearest-neighbor alone, a numeral 8 has vertically aligned holes."""
        import numpy as np
        from PIL import Image
        h,w=mask.shape
        if not (h>=10 and .36<=w/h<=1.22):return False
        m=np.pad(mask,2)
        holes=[]
        for a,(x,y,W,H) in _39_components(~m):
            if x==0 or y==0 or x+W==m.shape[1] or y+H==m.shape[0]:continue
            ys,xs=np.where(a)
            if len(xs)>=.025*h*w:holes.append((len(xs),xs.mean(),ys.mean()))
        if len(holes)!=2:return False
        a,b=sorted(holes,reverse=True)
        dx=abs(a[1]-b[1]);dy=abs(a[2]-b[2])
        if not (.23*w<=dx<=.85*w and .075*h<=dy<=.68*h and .22<=b[0]/a[0]<=1):return False
        if (a[1]-b[1])*(a[2]-b[2])<=0:return False
        # The slash protrudes beyond the circular loop, and both lobes are real.
        if not .08<mask.mean()<.70:return False
        return True

    def _39_raster_prefix(tile):
        """Return a slash-circle component at a real endpoint of numeric text.
    Caller supplies a tight crop with a small padding in reading direction."""
        import numpy as np
        a=np.asarray(tile.convert('RGB'))
        dark=a.max(axis=2)<190  # ignore red inspection bubbles
        h,w=dark.shape
        if w<h*1.05:return False
        sets=[]
        for thr in (170,215):
            mask=a.max(axis=2)<thr
            cs=_39_components(mask);good=[]
            for cm,(x,y,W,H) in cs:
                if not (h*.38<=H<=h*.91 and .36<=W/H<=1.2):continue
                if not _39_dia_component(cm[y:y+H,x:x+W]):continue
                # Prefix is near one end of the annotation and has a neighboring
                # numeral on the right at the same baseline. Try 180° separately.
                if x>h*1.55:continue
                nn=[(xx,yy,ww,hh) for _,(xx,yy,ww,hh) in cs if xx>=x+W-.06*h and xx-(x+W)<.72*h and .40*h<=hh<=.95*h and abs(yy+hh/2-y-H/2)<.23*h and ww>.14*h]
                if nn:good.append((x,y,x+W,y+H))
            if len(good)!=1:return False
            sets.append(good[0])
        return ov(sets[0],sets[1])>.7

    def _39_crop(image,b):
        return image.crop(tuple(map(round,b))).convert('RGB')

    def _39_glyphs(data,image,root,source,audit,*,replay=False,valid=None):
        """Inspect PDF vector paths and raster glyphs at already recognized numeric
    rows. No lookup against test-set values or drawing IDs."""
        import hashlib
        from PIL import Image
        import numpy as np
        size=data['image_size_px'];rows=data['items'];doc=None;pg=None;vectors=[];pdf_lines=[]
        p=Path(root)/'pdf'/'text_layer.json'
        try:
            if source and Path(source).suffix.lower()=='.pdf' and p.is_file():
                import fitz
                from vector_dim import _section_vector_numbered; vector_diameter = _section_vector_numbered().vector_diameter
                md=load(p)
                if list(md.get('image_size_px',[]))==list(size) and not md.get('page_rotation'):
                    expected=data.get('original_source_sha256')
                    if not expected or hashlib.sha256(Path(source).read_bytes()).hexdigest()==expected:
                        doc=fitz.open(str(source));pg=doc[int(md['page_number'])-1]
                        sx=size[0]/pg.rect.width;sy=size[1]/pg.rect.height
                        if pg.rotation or abs(sx/sy-1)>.015:pg=None
                        else:
                            vectors=[[p['rect'].x0*sx,p['rect'].y0*sy,p['rect'].x1*sx,p['rect'].y1*sy] for p in pg.get_drawings() if vector_diameter(p)]
                            pdf_lines=md.get('lines',[])
            for r in rows:
                q=r.get('parsed',{});b=box(r)
                if protected(r) or not b or q.get('type') not in GENERIC or q.get('components') or q.get('basic') or q.get('datums') or q.get('modifiers') or q.get('limit_mode') in ('range','limits') or dec(q.get('value')) is None:continue
                if valid and not valid(b):continue
                h=short(b);w=b[2]-b[0];H=b[3]-b[1]
                # Exact PDF number plus separate slashed loop, including glyphs
                # that fall within the OCR bounding rectangle.
                matched=[]
                for l in pdf_lines:
                    a=box(l);t=norm(l.get('text',''))
                    if not a or ov(a,b)<.82 or ratio(a,b)<.25:continue
                    m=re.fullmatch(r'\(?(?:\d+x)?('+N+r')(?:\s*[A-Za-z]{1,2}\d{1,2})?(?:±'+N+r')?\)?',t)
                    if not m or not eq(m[1],q.get('value')) or a[2]-a[0]<short(a):continue
                    z=short(a);chars=l.get('chars',[])
                    # If the line starts with a reference parenthesis, use the
                    # first actual digit as the anchor, instead of the bracket.
                    ns=[box(c) for c in chars if str(c.get('text','')).isdigit() and box(c)]
                    anchor=ns[0][0] if ns else a[0]
                    for v in vectors:
                        if .55*z<v[3]-v[1]<1.15*z and abs(center(v)[1]-center(a)[1])<.24*z and -.07*z<=anchor-v[2]<=.80*z:
                            if not any(o is not r and box(o) and ov(box(o),v)>.50 for o in rows):matched.append(v)
                proof=None
                if len({tuple(x) for x in matched})==1:proof={'method':'PDF闭合圆环及斜线笔画，与数字文字同基线','bbox':matched[0]}
                # Raster fallback uses a high-resolution local PDF clip where
                # possible; no new page-wide OCR, and no guessing from an "8".
                if not proof and h>=8 and (image is not None or pg is not None):
                    horiz=w>=H
                    if max(w,H)<.9*h or max(w,H)>18*h:continue
                    x,y,X,Y=b
                    crop=[x-.95*h,y-.17*h,X+.95*h,Y+.17*h] if horiz else [x-.17*h,y-.95*h,X+.17*h,Y+.95*h]
                    crop=[max(0,crop[0]),max(0,crop[1]),min(size[0],crop[2]),min(size[1],crop[3])]
                    if not check_box(crop,size):continue
                    if pg is not None:
                        import fitz
                        sc=min(3.5,max(1,55/h));pix=pg.get_pixmap(matrix=fitz.Matrix(sx*sc,sy*sc),clip=fitz.Rect(crop[0]/sx,crop[1]/sy,crop[2]/sx,crop[3]/sy),alpha=False)
                        tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                    elif image is not None:tile=_39_crop(image,crop)
                    if not horiz:tile=tile.transpose(Image.Transpose.ROTATE_90)
                    if tile.height<45:tile=tile.resize((round(tile.width*45/tile.height),45),Image.Resampling.LANCZOS)
                    if tile.width>1300 or tile.height>200:continue
                    good=[_39_raster_prefix(tile),_39_raster_prefix(tile.transpose(Image.Transpose.ROTATE_180))]
                    if sum(good)==1:proof={'method':'双阈值下斜线圆环的两个斜向闭孔及同基线数字','bbox':crop}
                if not proof:continue
                before=copy.deepcopy(q);q['type']='直径';q['display_value']=None
                r['description']=q['description']=_36_descr(q)
                r.setdefault('evidence',{})['c1239_diameter']={'before':before,**proof}
                audit['changed'].append({'id':r['id'],'from':before['type'],'to':'直径',**proof})
        finally:
            if doc is not None:doc.close()

    def _39_fields(data,root,audit,valid,records=None):
        """Recover only fully printed, spatially corroborated attributes. The
    candidate set includes existing text that earlier parsing failed to use."""
        root=Path(root);rows=data['items'];size=data['image_size_px']
        if records is None:records=_36_records(root,size)
        from engineering_rules import parse_annotation
        npth=root/'number'/'result.json';fpth=root/'fusion'/'result.json'
        markers=load(npth).get('original_links',[]) if npth.is_file() else []
        mb=[box(m) for m in markers if box(m)]
        groups={g['id']:g for g in load(fpth).get('text_groups',[])} if fpth.is_file() else {}
        # Explicit grammar for a full asymmetric tolerance or a fit letter/grade.
        # Keep paired signs: never infer a missing lower deviation from upper.
        def parse(t):
            p=_36_parse(t)
            if p is not None:return p
            t=norm(t)
            if re.fullmatch(r'(?:(?:\d+)x)?[ØR]?'+N+r'\s*(?:[A-Za-z]{1,2}\d{1,2}\s*)?[+-]'+N+r'\s*/\s*[+-]?'+N,t):
                p=parse_annotation(t,context='dimension',unit='mm')
                if p.get('status')=='parsed' and p.get('value') is not None:return p
            return None
        rs=[]
        for a in records:
            q=parse(a['t'])
            if q and a['c']>=.82:rs.append(dict(a,p=q))
        gs=_36_clusters(rs)
        def support(g):
            pdf,n=_36_support(g,.85)
            return pdf and n>=1 or n>=2
        for r in rows:
            b=box(r);p=r.get('parsed',{})
            if not b or protected(r) or not valid(b) or p.get('components') or p.get('datums') or p.get('modifiers'):continue
            hits=[]
            for g in gs:
                c=g['b'];q=g['a']['p']
                if not support(g) or not valid(c) or ov(b,c)<.78 or ratio(b,c)<.24 or any(ov(c,k)>.32 for k in mb):continue
                if any(o is not r and box(o) and ov(box(o),c)>.70 for o in rows):continue
                if p.get('value') is not None and not _36_same_value(p,q):continue
                if p.get('value') is None and not r.get('source_number'):continue
                if _36_conflict(g,gs):continue
                hits.append(g)
            if len(hits)!=1:continue
            g=hits[0];q=g['a']['p'];changes={}
            if p.get('value') is None and q.get('type') not in GENERIC:
                changes={k:copy.deepcopy(v) for k,v in q.items() if k not in ('description','status','review_reasons')}
            elif p.get('type') in GENERIC|{'直径','半径','角度','球径','球半径'} and (q.get('type')==p.get('type') or q.get('type') in GENERIC or p.get('type') in GENERIC):
                if q.get('type') in {'直径','半径','角度','球径','球半径'} and p.get('type') in GENERIC:changes['type']=q['type']
                if q.get('type') in GENERIC and p.get('type') in {'直径','半径','角度'}:pass
                if q.get('fit') and not p.get('fit'):changes['fit']=q['fit']
                if q.get('upper_deviation') is not None and q.get('lower_deviation') is not None:
                    if all(p.get(k) is None or eq(p[k],q[k]) for k in ('upper_deviation','lower_deviation')):
                        for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit'):
                            if p.get(k) is None and q.get(k) is not None:changes[k]=q[k]
                if q.get('quantity',1)>1 and (p.get('quantity') or 1)==1:changes['quantity']=q['quantity']
                if q.get('reference') and not p.get('reference') and not p.get('basic'):changes['reference']=True
            if not changes:continue
            old=copy.deepcopy(p);p.update(changes);p['display_value']=None
            r['description']=p['description']=_36_descr(p)
            if p.get('reference'):r['inspection_role']='reference'
            r.setdefault('evidence',{})['c1239_fields']={'before':old,'raw':g['a']['t'],'bbox':g['b'],'updates':changes}
            audit['changed'].append({'id':r['id'],'fields':changes,'raw':g['a']['t']})
        # Preserve original IDs. A bare basic-size type is an attribute, not a
        # physical dimension kind; only explicit independently recognized kind
        # or an established dimension label can change its engineering type.
        for r in rows:
            p=r.get('parsed',{});b=box(r)
            if protected(r) or not b or p.get('type')!='基本尺寸' or not p.get('basic'):continue
            evidence=r.get('evidence',{})
            alts=evidence.get('parse_alternatives',[])
            ts={q.get('type') for q in alts if q.get('type') in GENERIC and _36_same_value(p,q)}
            if len(ts)!=1:continue
            typ=next(iter(ts));p['type']=typ;r['description']=p['description']=_36_descr(p)
            audit['changed'].append({'id':r['id'],'type':typ,'basic':True})

    def _39_rescan(data,image,root,source,records,valid,markers,audit):
        """Targeted local high-resolution re-reading of partial annotations.
    Whole-page OCR already ran; only suspect existing items and unique
    original-number candidates are re-read here, with bounded work."""
        import os
        from PIL import Image,ImageOps
        if image is None or os.getenv('CAD_C1239_REREAD','1')=='0':return []
        size=data['image_size_px'];rows=data['items'];seeds=[]
        limits=_selection_ocr_bounds(root)
        def add(b,priority,why):
            if not b or not valid(b) or not _selection_seed_allowed(b,limits) or short(b)<7 or max(b[2]-b[0],b[3]-b[1])>16*short(b):return
            if any(box(m) and ov(box(m),b)>.40 for m in markers):return
            if any(ov(b,q[1])>.55 for q in seeds):return
            seeds.append((priority,b,why))
        for r in rows:
            p=r.get('parsed',{});b=box(r);ts=raw_strings(r)
            if protected(r) or not b:continue
            if p.get('type')=='待确认' and r.get('source_number'):add(b,0,'原编号有但尺寸文字残缺')
            elif p.get('type') in GENERIC and r.get('source_number') and (len(ts)==1 or any(re.search(r'^[.]|[+±]0$|\d\s*[A-Za-z]+\d',t) for t in ts)):
                add(b,1,'原编号尺寸为单一或残缺读数')
            elif p.get('type') in GENERIC and ts and len(ts)==1 and any(re.search(r'^[.]|[+±]0$|^[0-9]{1,2}$|^\d+(?:\.\d+)?$',t) for t in ts):
                add(b,3,'短小普通数值，检查截断符号与公差')
        zone=_36_zone(records)
        if zone:
            for a in records:
                if a['src']!='O' or not inside_zone(a['b'],zone) or a['c']<.45 or a.get('alt')!=0:continue
                t=norm(a['t'])
                if not re.search(r'\d',t) or len(t)>22:continue
                if any(box(r) and ov(box(r),a['b'])>.50 for r in rows):continue
                if re.search(r'[°±()\[\]|′]',t) or re.fullmatch(r'\d{1,4}(?:\.\d+)?',t) and (a['c']<.92 or a['b'][3]-a['b'][1]>1.3*(a['b'][2]-a['b'][0])):
                    add(a['b'],1,'图形区域未进入结果的短数字或残缺符号')
        fp=Path(root)/'fusion'/'result.json'
        fused={g['id']:g for g in load(fp).get('text_groups',[])} if fp.is_file() else {}
        active={key(r.get('source_number')) for r in rows if r.get('source_number')}
        for m in markers:
            if key(m.get('number')) in active or not _36_marker_ok(m,records,markers):continue
            co=m.get('candidates') or []
            if not co or co[0].get('score',99)>.85 or (len(co)>1 and co[1]['score']-co[0]['score']<.6):continue
            add(box(fused.get(co[0]['id'],{})),0,'未关联原编号的唯一近邻')
        if not seeds:return []
        seeds.sort(key=lambda x:(x[0],short(x[1])));seeds=seeds[:24]
        report={'crops':0,'calls':0,'observations':0,'errors':[]};audit['reread']=report
        new=[];doc=None;pg=None
        try:
            from rapidocr_onnxruntime import RapidOCR
            engine=RapidOCR(text_score=.5,max_side_len=1800,det_limit_side_len=736,det_limit_type='min',width_height_ratio=-1,min_height=1,
                            det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,intra_op_num_threads=2,inter_op_num_threads=1)
            fp=Path(root)/'pdf'/'text_layer.json'
            if source and Path(source).suffix.lower()=='.pdf' and fp.is_file():
                try:
                    import fitz
                    md=load(fp);doc=fitz.open(str(source));pg=doc[int(md['page_number'])-1];sx=size[0]/pg.rect.width;sy=size[1]/pg.rect.height
                    if pg.rotation or abs(sx/sy-1)>.015:pg=None
                except Exception:pg=None
            import numpy as np
            for i,(_,b,why) in enumerate(seeds):
                h=short(b);vertical=b[3]-b[1]>1.2*(b[2]-b[0])
                dx=.6*h if vertical else 1.75*h;dy=1.75*h if vertical else .6*h
                a=max(0,math.floor(b[0]-dx));y=max(0,math.floor(b[1]-dy));c=min(size[0],math.ceil(b[2]+dx));z=min(size[1],math.ceil(b[3]+dy))
                if c<=a or z<=y:continue
                sc=min(4,max(1.2,70/h),1000/max(c-a,z-y))
                if pg is not None:
                    import fitz
                    pix=pg.get_pixmap(matrix=fitz.Matrix(sx*sc,sy*sc),clip=fitz.Rect(a/sx,y/sy,c/sx,z/sy),alpha=False)
                    tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);ox=pix.x/sc;oy=pix.y/sc
                else:
                    tile=image.crop((a,y,c,z)).convert('RGB').resize((round((c-a)*sc),round((z-y)*sc)),Image.Resampling.LANCZOS);ox=a;oy=y
                report['crops']+=1
                # Both reading directions for vertical text, grayscale contrast
                # and original for horizontal text; discard colored bubble ink.
                for j,(rot,enhance) in enumerate(((90,False),(270,True)) if vertical else ((0,False),(0,True))):
                    ar=np.asarray(tile).copy();red=(ar[:,:,0].astype('int16')-ar[:,:,1]>45)&(ar[:,:,0].astype('int16')-ar[:,:,2]>45);ar[red]=255
                    view=Image.fromarray(ar)
                    if enhance:view=ImageOps.autocontrast(view.convert('L')).convert('RGB')
                    if rot:view=view.transpose(Image.Transpose.ROTATE_90 if rot==90 else Image.Transpose.ROTATE_270)
                    report['calls']+=1
                    try:raw,_=engine(view,use_det=True,use_cls=True,use_rec=True)
                    except Exception as exc:report['errors'].append(str(exc));continue
                    for pts,t,conf in raw or []:
                        conf=float(conf);p=_36_parse(t)
                        if not p or conf<.83 or len(pts)!=4:continue
                        coords=[]
                        for X,Y in pts:
                            if rot==90:X,Y=tile.width-Y,X
                            elif rot==270:X,Y=Y,tile.height-X
                            coords.append((X/sc+ox,Y/sc+oy))
                        xx,yy=zip(*coords);bb=[min(xx),min(yy),max(xx),max(yy)]
                        if not valid(bb) or ov(b,bb)<.65 or ratio(b,bb)<.16 or any(box(m) and ov(box(m),bb)>.25 for m in markers):continue
                        new.append({'b':bb,'t':str(t),'p':p,'c':conf,'pass_':f'c1239_roi{i}_{j}','src':'O','line':f'C1239-ROI-{i}','alt':j,'reason':why})
        except Exception as exc:report['errors'].append(str(exc))
        finally:
            if doc is not None:doc.close()
        report['observations']=len(new)
        return new

    def _39_replace_truncated(data,records,valid,markers,audit):
        """Replace a corrupted partial numeric token only when two newly read
    whole-callout crops agree and the former token is a literal fragment
    of that complete annotation. Do not alter unrelated nearby dimensions."""
        rows=data['items'];gs=_36_clusters(records)
        for r in rows:
            p=r.get('parsed',{});b=box(r);n=key(r.get('source_number'))
            if protected(r) or not n or not b or p.get('type') not in GENERIC|{'待确认'} or p.get('components') or p.get('datums') or p.get('fit'):continue
            ts=raw_strings(r)
            if len(ts)!=1 or not re.fullmatch(r'\.?\d+(?:\.\d+)?(?:±0)?',ts[0]):continue
            ms=[m for m in markers if key(m.get('number'))==n and box(m)]
            if len(ms)!=1 or not _36_marker_ok(ms[0],records,markers):continue
            mb=box(ms[0])
            opts=[]
            for g in gs:
                c=g['b'];q=g['a']['p']
                ps={a['pass_'] for a in g['reads'] if str(a['pass_']).startswith('c1239_roi') and a['c']>=.88}
                if len(ps)<2 or not q or q.get('type') not in {'直径','半径','倒角','角度'} or not valid(c):continue
                if not re.search(r'[ØR°]',norm(g['a']['t'])) or ov(b,c)<.85 or ratio(b,c)>.72 or ratio(b,c)<.15:continue
                if ts[0] not in norm(g['a']['t']) or ov(c,mb)>.1 or gap(c,mb)>2.0*short(mb):continue
                if any(o is not r and box(o) and ov(box(o),c)>.40 for o in rows):continue
                if any(m is not ms[0] and box(m) and gap(c,box(m))+.3*short(mb)<gap(c,mb) for m in markers):continue
                if _36_conflict(g,gs):continue
                opts.append(g)
            if len(opts)!=1:continue
            g=opts[0];old=copy.deepcopy(p);q=copy.deepcopy(g['a']['p'])
            q['description']=_36_descr(q);r.update(parsed=q,description=q['description'],bbox_px=g['b'],bbox_scope='whole_annotation')
            r.setdefault('evidence',{})['c1239_truncated']={'before':old,'raw':g['a']['t'],'bbox':g['b']}
            r['raw_texts']=list(dict.fromkeys(ts+[g['a']['t']]))
            audit['changed'].append({'id':r['id'],'previous':old.get('value'),'value':q['value'],'type':q['type'],'raw':g['a']['t']})

    def _39_recover_verified(data,root,records,valid,audit):
        """Reconcile unique original numbers from the actual candidate graph.
    Local rereads can repair missing complete labels, but do not reassign
    an original number on distance alone."""
        rows=data['items'];root=Path(root);np=root/'number'/'result.json';fp=root/'fusion'/'result.json'
        if not np.is_file() or not fp.is_file():return
        markers=load(np).get('original_links',[]);groups={g['id']:g for g in load(fp).get('text_groups',[])}
        gs=_36_clusters(records)
        active={key(r.get('source_number')) for r in rows if key(r.get('source_number'))}
        for m in markers:
            n=key(m.get('number'));b=box(m)
            if n in active or not _36_marker_ok(m,records,markers):continue
            co=m.get('candidates') or []
            if not co or co[0].get('score',99)>.70 or (len(co)>1 and co[1]['score']-co[0]['score']<.65):continue
            group=groups.get(co[0]['id'],{});fb=box(group)
            if not fb or any(o is not m and (o.get('candidates') or []) and o['candidates'][0]['id']==co[0]['id'] for o in markers):continue
            hits=[]
            for g in gs:
                c=g['b'];p=g['a']['p']
                if not p or not valid(c) or ov(c,fb)<.85 or ratio(c,fb)<.25 or ov(c,b)>.1 or gap(c,b)>1.05*short(b):continue
                # New local tile must independently agree with an existing reading,
                # or two distinct local tile passes must agree completely.
                if not any(str(a['pass_']).startswith('c1239_roi') for a in g['reads']):continue
                pdf,k=_36_support(g,.85)
                if not (pdf and k>=1 or k>=2) or _36_conflict(g,gs):continue
                if any(o is not m and box(o) and gap(c,box(o))+.25*short(b)<gap(c,b) for o in markers):continue
                hits.append(g)
            if len(hits)!=1:continue
            g=hits[0];c=g['b'];p=g['a']['p'];existing=[r for r in rows if box(r) and ov(box(r),c)>.5]
            if existing:
                if len(existing)!=1 or protected(existing[0]) or existing[0].get('source_number') or not _36_same_value(existing[0]['parsed'],p):continue
                r=existing[0]
                if r['parsed']['type']!=p['type'] and not (r['parsed']['type'] in GENERIC and p['type'] in GENERIC):continue
                r.update(source_number=str(m['number']),number=str(m['number']),draw_new=False)
                r.setdefault('evidence',{})['numbering']=copy.deepcopy(m);r['evidence']['numbering']['status']='proposed_link'
                audit['linked'].append({'id':r['id'],'number':n})
            else:
                r=_36_row(p,c,g['a']['t'],'原编号候选＋局部重读和独立证据一致','39-N-'+str(m['id']),m)
                rows.append(r);audit['added'].append({'id':r['id'],'number':n,'value':p['value']})
            active.add(n)

    def _39_closed_basic(tile):
        """Closed rectangular outline with one cell only. No classification from
    the upstream basic flag alone. The rectangle must surround real interior ink."""
        import numpy as np
        from PIL import Image
        for angle in (0,90,15,-15,30,-30,45,-45,60,-60,75,-75):
            im=tile if angle==0 else tile.rotate(angle,expand=True,fillcolor=(255,255,255))
            a=np.asarray(im.convert('RGB')).max(axis=2)<180
            H,W=a.shape
            if min(H,W)<15:continue
            # Candidate border lines from projection in the central region.
            # Long enough to enclose a glyph, but not the entire expanded crop.
            hs=np.where(a.sum(axis=1)>.27*W)[0];vs=np.where(a.sum(axis=0)>.25*H)[0]
            if len(hs)>H*.4 or len(vs)>W*.4:continue
            def centers(seq):
                if not len(seq):return []
                return [int(round(float(t.mean()))) for t in np.split(seq,np.where(np.diff(seq)>1)[0]+1)]
            hs=centers(hs);vs=centers(vs)
            if len(hs)>12 or len(vs)>12:continue
            for y in hs:
                for Y in hs:
                    if not .28*H<Y-y<.95*H:continue
                    for x in vs:
                        for X in vs:
                            if not .30*W<X-x<.97*W or not .75<(X-x)/(Y-y)<7:continue
                            if abs((x+X)/2-W/2)>.17*W or abs((y+Y)/2-H/2)>.17*H:continue
                            s=max(1,int(.035*(Y-y)))
                            if min(a[max(0,y-s):y+s+1,x:X+1].any(axis=0).mean(),a[Y-s:min(H,Y+s+1),x:X+1].any(axis=0).mean(),a[y:Y+1,max(0,x-s):x+s+1].any(axis=1).mean(),a[y:Y+1,X-s:min(W,X+s+1)].any(axis=1).mean())<.89:continue
                            inner=a[y+2*s:Y-2*s,x+2*s:X-2*s]
                            if not inner.size or not .015<inner.mean()<.55:continue
                            ext=max(3,round(.32*(Y-y)))
                            if x<ext or W-X<ext or y<ext or H-Y<ext:continue
                            # reject a subcell of a multi-cell or stacked frame
                            if max(a[y-s:y+s+1,x-ext:x].any(axis=0).mean(),a[y-s:y+s+1,X+1:X+1+ext].any(axis=0).mean(),a[Y-s:Y+s+1,x-ext:x].any(axis=0).mean(),a[Y-s:Y+s+1,X+1:X+1+ext].any(axis=0).mean(),a[y-ext:y,x-s:x+s+1].any(axis=1).mean(),a[Y+1:Y+1+ext,x-s:x+s+1].any(axis=1).mean(),a[y-ext:y,X-s:X+s+1].any(axis=1).mean(),a[Y+1:Y+1+ext,X-s:X+s+1].any(axis=1).mean())>.65:continue
                            # A feature-control frame has an internal cell border.
                            if (inner.mean(axis=0)>.82).any() or (inner.mean(axis=1)>.82).any():continue
                            return True
        return False

    def _39_basic_visual(data,image,root,source,audit,valid,records):
        root=Path(root);dp=root/'details'/'result.json';pp=root/'pdf'/'text_layer.json'
        if not dp.is_file():return
        size=data['image_size_px'];rows=data['items'];dd=load(dp)
        if list(dd.get('image_size_px',[]))!=list(size):return
        from PIL import Image
        doc=None;pg=None
        try:
            if source and Path(source).suffix.lower()=='.pdf' and pp.is_file():
                import fitz
                meta=load(pp);doc=fitz.open(str(source));pg=doc[int(meta['page_number'])-1];sx=size[0]/pg.rect.width;sy=size[1]/pg.rect.height
                if pg.rotation or abs(sx/sy-1)>.015:pg=None
            if pg is None and image is None:return
            fp=root/'fusion'/'result.json'
            frames=[box(g.get('shape',{})) for g in load(fp).get('geometry',[]) if g.get('category')=='frames'] if fp.is_file() else []
            np=root/'number'/'result.json';markers=load(np).get('original_links',[]) if np.is_file() else []
            for q in dd.get('items',[]):
                b=box(q);v=q.get('value');t=q.get('type')
                if not b or not q.get('basic') or q.get('bbox_scope')!='whole_annotation' or t not in GENERIC|{'角度','半径','直径'} or dec(v) is None or not valid(b):continue
                if any(f and ov(b,f)>.55 for f in frames):continue
                if any(box(m) and ov(b,box(m))>.22 and inter(b,box(m))/area(b)>.20 for m in markers):continue
                hits=[r for r in rows if box(r) and ov(box(r),b)>.55]
                if len(hits)>1:continue
                r=hits[0] if hits else None
                if r:
                    p=r['parsed']
                    if protected(r) or p.get('basic') or p.get('reference') or p.get('fit') or p.get('components') or p.get('upper_deviation') is not None or not _36_same_value(p,q) or p.get('type') not in GENERIC|{'角度','半径','直径'}:continue
                    if p['type']!=t and not (p['type'] in GENERIC and t in GENERIC):continue
                # Geometry alone does not prove a value; require independent PDF
                # or two OCR passes reading the exact same whole scalar.
                read=[]
                for a in records:
                    if ov(a['b'],b)<.70 or ratio(a['b'],b)<.15 or a['c']<.85:continue
                    tx=norm(a['t']);m=re.fullmatch(r'([ØR])?('+N+r')(°)?',tx,re.I)
                    if not m or not eq(m[2],v):continue
                    if t=='半径' and (m[1] or '').upper()!='R':continue
                    if t=='角度' and not m[3]:continue
                    if t=='直径' and m[1]!='Ø':continue
                    read.append(a)
                pdf=any(a['src']=='P' for a in read);passes={a['pass_'] for a in read if a['src']=='O' and a['pass_']}
                if not(pdf and passes or len(passes)>=2 or (r and pdf)):continue
                if not r and t in GENERIC and '.' not in str(v):continue
                h=short(b);c=[max(0,b[0]-.58*h),max(0,b[1]-.58*h),min(size[0],b[2]+.58*h),min(size[1],b[3]+.58*h)]
                if pg is not None:
                    import fitz
                    sc=min(3,max(1,70/h));pix=pg.get_pixmap(matrix=fitz.Matrix(sx*sc,sy*sc),clip=fitz.Rect(c[0]/sx,c[1]/sy,c[2]/sx,c[3]/sy),alpha=False)
                    tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                else:tile=_39_crop(image,c)
                if max(tile.size)>700:continue
                if not _39_closed_basic(tile):continue
                if r:
                    p['basic']=True;r['description']=p['description']=_36_descr(p)
                    r.setdefault('evidence',{})['c1239_basic_visual']={'bbox':b,'raw':q.get('raw_text')}
                    audit['changed'].append({'id':r['id'],'basic':True,'method':'实际闭合单格矩形'})
                else:
                    p=parsed('距离' if t in GENERIC else t,str(v),basic=True,unit='°' if t=='角度' else 'mm')
                    rr=_36_row(p,b,read[0]['t'],'独立文字读数和实际闭合单格矩形一致','39-B-'+str(round(b[0]))+'-'+str(round(b[1])))
                    rows.append(rr);audit['added'].append({'id':rr['id'],'type':p['type'],'value':v,'basic':True})
        finally:
            if doc is not None:doc.close()

    def _39_add_explicit(data,root,records,valid,audit):
        """Restore explicit complete annotations even when the upstream classifier
    abstained. Stronger syntax and independent reading evidence replaces a
    blanket region-candidate requirement for actual angular/chamfer text."""
        rows=data['items'];root=Path(root);gs=_36_clusters(records)
        np=root/'number'/'result.json';markers=load(np).get('original_links',[]) if np.is_file() else []
        zone=_36_zone(records)
        _,classified=scope_guard(data,root,[],None,True)
        for g in sorted(gs,key=lambda g:-g['a']['c']):
            p=g['a']['p'];b=g['b'];t=norm(g['a']['t']);typ=p.get('type');pdf,k=_36_support(g,.85)
            if not valid(b) or _36_conflict(g,gs) or any(box(r) and ov(box(r),b)>.30 for r in rows):continue
            if any(box(m) and (ov(b,box(m))>.18 or gap(b,box(m))<.6*short(box(m))) for m in markers):continue
            geo=any(ov(b,c)>.75 and ratio(b,c)>.45 for c in classified)
            strict_angle=typ=='角度' and bool(re.fullmatch(N+r'°±'+N+r'(?:°|′)',t))
            strict_chamfer=typ=='倒角' and bool(re.fullmatch(N+r'x'+N+r'°',t)) and dec(p.get('angle')) is not None and dec(p['angle'])<90
            strict_radius=typ=='半径' and bool(re.fullmatch(r'(?:[1-9]\d?x)?R'+N,t,re.I))
            # In a worksheet only the actual graphical area is eligible. A
            # detached pure-angle token from a metadata table is not enough.
            ok=(strict_angle and zone and inside_zone(b,zone) and (pdf and k>=1 or k>=3))
            if not markers and strict_angle and not zone and geo and (pdf or k>=3) and k>=2:ok=True
            if strict_chamfer and k>=3 and (geo or k>=4 and sum(box(r) is not None and gap(box(r),b)<4*short(b) for r in rows)>=2) and not zone:ok=True
            if strict_radius and k>=3 and geo and not zone and not any(_36_same_value(r.get('parsed',{}),p) and r.get('parsed',{}).get('type')==typ and gap(box(r),b)<4*short(b) for r in rows if box(r)):ok=True
            if not ok:continue
            r=_36_row(p,b,g['a']['t'],'完整工程标注语法＋独立读数一致＋有效图形选区','39-R-'+str(round(b[0]))+'-'+str(round(b[1])))
            rows.append(r);audit['added'].append({'id':r['id'],'type':typ,'value':p.get('value'),'raw':g['a']['t']})

    def _39_visual_frames(data,image,root,source,records,valid,markers,audit):
        """Re-read the actual first cell of a detected closed GDT frame.
    Only novel profile symbols are promoted; no synthetic symbol result is
    treated as real drawing evidence. Other existing symbols compete in scoring."""
        if image is None or list(image.size)!=list(data['image_size_px']):return
        from numbering import _section_numbered_finish; raw_rows = _section_numbered_finish().raw_rows; char_lines = _section_numbered_finish().char_lines; cell_text = _section_numbered_finish().cell_text
        pth=next(root.glob('geometry/*/geometry_result.json'),None)
        if pth is None:
            fp=root/'fusion'/'result.json'
            frames=[g.get('shape',{}) for g in load(fp).get('geometry',[]) if g.get('category')=='frames'] if fp.is_file() else []
        else:frames=load(pth).get('frames',[])
        if not frames:return
        raw=raw_rows(root,data['image_size_px']);chars=char_lines(source,root,data['image_size_px'])
        rows=data['items'];found=set()
        allowed={'线轮廓度','面轮廓度','倾斜度','全跳动','圆柱度','对称度','位置度','平面度','平行度','垂直度','圆度','同心度','圆跳动'}
        for f in frames:
            b=box(f);cells=f.get('cell_bboxes_px',[])
            if not b or not 2<=len(cells)<=6 or not valid(b):continue
            s=_36_read_symbol(image,cells[0],allowed)
            if not s:continue
            typ,score=s
            tt=[cell_text(c,raw,chars) for c in cells]
            vals=[]
            for t in tt[1]:
                m=re.fullmatch(r'(Ø)?('+N+r')(CZ)?',t,re.I)
                if m:vals.append((m[2],bool(m[1]),bool(m[3])))
            if not vals or len({(dec(v),z,c) for v,z,c in vals})!=1:continue
            v,dia,cz=vals[0]
            if dec(v) is None or dec(v)<=0:continue
            datums=[];good=True
            for cell in tt[2:]:
                ds={x for x in cell if re.fullmatch(r'[A-Z](?:-[A-Z])?',x)}
                if len(ds)!=1:good=False;break
                datums.append(next(iter(ds)))
            if not good:continue
            if typ in ('倾斜度','全跳动','对称度','位置度','平行度','垂直度','同心度','圆跳动') and not datums:continue
            if typ in ('圆柱度','平面度','圆度') and datums:continue
            if len(set(datums))!=len(datums):continue
            # Never guess a circled modifier from a plain letter, and never drop
            # previously read modifiers. Only revise a complete same-value row.
            hits=[r for r in rows if box(r) and ov(box(r),b)>.75]
            if len(hits)>1:continue
            old=hits[0] if hits else None
            p=parsed(typ,('Ø' if dia else '')+v,unit='mm',quantity=1,datums=datums,modifiers=['CZ'] if cz else [],zone='diameter' if dia else None)
            p['description']=_36_descr(p)
            if old:
                q=old.get('parsed',{});ovalue=str(q.get('value') or '').lstrip('Ø')
                if protected(old) or not eq(ovalue,v) or q.get('components') or q.get('fit'):continue
                if q.get('type')==typ and q.get('datums')==datums and q.get('modifiers')==p['modifiers'] and (not dia or q.get('zone')=='diameter'):continue
                if q.get('datums') and list(q['datums'])!=datums:continue
                if q.get('modifiers') and list(q['modifiers'])!=p['modifiers']:continue
                if q.get('type') not in GENERIC|{'几何公差','几何公差（类型待确认）','待确认','圆跳动','位置度','平面度','圆度','线轮廓度','面轮廓度','垂直度','平行度','倾斜度','全跳动','圆柱度','对称度'}:continue
                before=copy.deepcopy(q)
                old.setdefault('evidence',{})['c1236_frame']={'before':before,'symbol_score':score,'cells':tt}
                p['quantity']=q.get('quantity') or 1
                p['description']=_36_descr(p)
                old['parsed']=p;old['description']=p['description'];old['bbox_px']=b;old['bbox_scope']='whole_frame'
                audit['changed'].append({'id':old['id'],'number':old.get('source_number'),'before_type':before['type'],'updates':{'type':typ},'symbol_score':score})
            else:
                # No invented original number. A numbered sheet needs a unique
                # nearby marker confirmed by its own independent evidence.
                options=[]
                for m in markers:
                    mb=box(m);n=key(m.get('number'))
                    if not mb or not n or not _36_marker_ok(m,records,markers):continue
                    if any(key(r.get('source_number'))==n for r in rows):continue
                    g=gap(b,mb)/max(1,short(mb))
                    if g<1.1 and ov(b,mb)<.10:options.append((g,m))
                options.sort(key=lambda x:x[0])
                mark=None
                if options and (len(options)==1 or options[1][0]-options[0][0]>.50):mark=options[0][1]
                if markers and not mark:continue
                if any(box(m) and m is not mark and gap(box(m),b)/max(1,short(box(m)))<.8 for m in markers):continue
                row=_36_row(p,b,' | '.join('/'.join(t) for t in tt),'图中闭合公差框＋首格符号双阈值一致＋各单元文字完整','F-'+str(f.get('candidate_id')),mark)
                row['id']='C1239-F-'+str(f.get('candidate_id'));row['bbox_scope']='whole_frame';row['evidence']['c1236_frame']={'symbol_score':score,'cells':tt}
                rows.append(row);audit['added'].append({'id':row['id'],'type':typ,'value':p['value'],'number':row.get('source_number'),'symbol_score':score})



    def _39_frames_source(data,image,root,source,records,valid,markers,audit):
        # Live pipeline already supplies a correctly registered raster image.
        # Replay uses the actual source PDF, clipped at the identical pixel scale.
        if image is not None:
            return _39_visual_frames(data,image,root,source,records,valid,markers,audit)
        if not source or Path(source).suffix.lower()!='.pdf':return
        pp=Path(root)/'pdf'/'text_layer.json'
        if not pp.is_file():return
        import fitz
        from PIL import Image
        meta=load(pp);size=data['image_size_px']
        if list(meta.get('image_size_px',[]))!=list(size):return
        with fitz.open(str(source)) as doc:
            pg=doc[int(meta['page_number'])-1];sx=size[0]/pg.rect.width;sy=size[1]/pg.rect.height
            if pg.rotation or abs(sx/sy-1)>.015:return
            class Clip:
                def __init__(self):self.size=tuple(size)
                def crop(self,b):
                    x,y,X,Y=map(int,b)
                    pix=pg.get_pixmap(matrix=fitz.Matrix(sx,sy),clip=fitz.Rect(x/sx,y/sy,X/sx,Y/sy),alpha=False)
                    return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            return _39_visual_frames(data,Clip(),root,source,records,valid,markers,audit)
    def _39_conditional(data,root,records,valid,audit):
        """Two physically adjacent model-dependent callouts. OCR often mistakes
    bracket strokes for | or {; repair only the delimiters, not the digits."""
        zone=_36_zone(records)
        if zone is None:return
        known=set()
        for a in records:
            t=norm(a['t'])
            m=re.fullmatch(r'[\[(\{|](\d{2,6}/\d{2,6})\s*:?\s*'+N+r'[\])\}|]?',t)
            if m and len(m[1].split('/')[0])==len(m[1].split('/')[1]) and a['c']>=.90:known.add(m[1])
        def spec(a):
            t=norm(a['t'])
            m=re.fullmatch(r'[\[(\{|]\s*(\d{2,6}/\d{2,6})\s*:?\s+?('+N+r')\s*[\])\}|]?',t)
            if not m:m=re.fullmatch(r'[\[(\{|](\d{2,6}/\d{2,6}):('+N+r')[\])\}|]?',t)
            if not m:
                # An OCR "1" may be a left bracket. Repair it only when the
                # remaining complete model pair is printed cleanly elsewhere.
                m=re.fullmatch(r'1(\d{2,6}/\d{2,6}):\s*('+N+r')[\])\}|]',t)
                if not m or m[1] not in known:return None
            u,v=m[1].split('/')
            if len(u)!=len(v):return None
            return (m[1],num(m[2]))
        gs=[g for g in stable(records,spec) if inside_zone(g['b'],zone) and valid(g['b']) and (len(passes(g))>=2 and g['a']['c']>=.86 or _36_support(g,.85)[0] and _36_support(g,.85)[1]>=1 or g['key'][0] in known and g['a']['c']>=.93 and norm(g['a']['t']).endswith((')',']','}')))]
        rows=data['items']
        def pair(a,b):
            x,y=a['b'],b['b'];h=(short(x)+short(y))/2
            if a is b or set(a['key'][0].split('/')) & set(b['key'][0].split('/')) or len(a['key'][0])!=len(b['key'][0]):return False
            dx=abs(center(x)[0]-center(y)[0]);dy=abs(center(x)[1]-center(y)[1])
            return .52<dy/h<2.35 and dx<max(1.75*h,.27*max(x[2]-x[0],y[2]-y[0])) and ratio(x,y)>.42
        for a in gs:
            opts=[g for g in gs if pair(a,g)]
            if len(opts)!=1:continue
            b=opts[0]
            if sum(pair(b,g) for g in gs)!=1 or center(a['b'])[1]>=center(b['b'])[1]:continue
            bb=union(a['b'],b['b'])
            if not valid(bb) or any(box(r) and ov(box(r),bb)>.30 for r in rows):continue
            cs=[dict(model=x['key'][0],value=x['key'][1]) for x in (a,b)]
            p=parsed('距离','/'.join(x['value'] for x in cs),reference=True,conditional_sizes=cs)
            p['display_value']='/'.join('('+x['value']+')' for x in cs)
            r=make_row(p,bb,[a['a']['t'],b['a']['t']],'互为唯一近邻的型号条件参考尺寸；多次OCR一致，括号字符容错','C1239-M-'+str(round(bb[0]))+'-'+str(round(bb[1])))
            rows.append(r);audit['added'].append({'id':r['id'],'value':p['value'],'type':'距离','conditional':cs})
    def reconcile39(data,image,root,source=None,*,replay=False):
        root=Path(root);a={'revision':'C12.39','changed':[],'added':[],'linked':[],'removed':[]}
        valid,_=scope_guard(data,root,[],image,replay)
        records=_36_records(root,data['image_size_px'])
        np=root/'number'/'result.json';markers=load(np).get('original_links',[]) if np.is_file() else []
        try:_39_glyphs(data,image,root,source,a,replay=replay,valid=valid)
        except Exception as exc:a.setdefault('warnings',[]).append({'glyphs':str(exc)})
        if not replay:
            records.extend(_39_rescan(data,image,root,source,records,valid,markers,a))
        if not replay:
            try:a['c1244_reread']=_44_complete_reads(data,image,root,replay=False,records=records)
            except Exception as exc:a.setdefault('warnings',[]).append({'c1244_reread':str(exc)})
            _39_replace_truncated(data,records,valid,markers,a)
        _39_fields(data,root,a,valid,records)
        _39_basic_visual(data,image,root,source,a,valid,records)
        _39_add_explicit(data,root,records,valid,a)
        _39_conditional(data,root,records,valid,a)
        try:_39_frames_source(data,image,root,source,records,valid,markers,a)
        except Exception as exc:a.setdefault('warnings',[]).append({'frame_source':str(exc)})
        if not replay:_39_recover_verified(data,root,records,valid,a)
        rows=data['items'];data.setdefault('counts',{}).update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        return a

    def apply(data,image,root,source=None,*,replay=False):
        old=_apply_before_39(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            a=reconcile39(trial,image,root,source,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);old=data['c1235_accuracy']
        except Exception as exc:
            a={'revision':'C12.39','error':str(exc),'fallback':'C12.38'}
        old['local_revision']='C12.39';old['c1239']=a
        print('C12.39 本地：',a,flush=True)
        return old

    # C12.40: independently read PDF stroke labels beside opposing dimension arrows.
    _apply39=apply

    def _40_worksheet(data,image,root,source,*,replay=False):
        out={'revision':'C12.40','added':[],'changed':[]}
        root=Path(root)
        if not source or Path(source).suffix.lower()!='.pdf':return out
        meta=root/'pdf'/'text_layer.json'
        if not meta.is_file():return out
        md=load(meta);size=data['image_size_px']
        if list(md.get('image_size_px',[]))!=list(size):return out
        records=_36_records(root,size);zone=_36_zone(records)
        if not zone:return out
        rows=data['items'];bs=[box(r) for r in rows if box(r) and r.get('parsed',{}).get('value') is not None]
        if len(bs)<2:return out
        valid,_=scope_guard(data,root,records,image,replay)
        import fitz
        import hashlib
        from vector_dim import _section_local_dims; scan = _section_local_dims().scan
        expected=data.get('original_source_sha256')
        if expected and hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected:return out
        h=statistics.median(short(b) for b in bs);bb=union(*bs)
        z=list(zone)  # scan the full detected drawing compartment
        if z[2]<=z[0] or z[3]<=z[1]:return out
        with fitz.open(str(source)) as doc:
            n=int(md.get('page_number',1))
            if not 1<=n<=len(doc):return out
            pg=doc[n-1];sx=size[0]/pg.rect.width;sy=size[1]/pg.rect.height
            if pg.rotation or abs(sx/sy-1)>.015:return out
            reads=scan(pg,[z[0]/sx,z[1]/sy,z[2]/sx,z[3]/sy])
        for v in reads:
            b=[v['bbox'][0]*sx,v['bbox'][1]*sy,v['bbox'][2]*sx,v['bbox'][3]*sy]
            if not valid(b) or not inside_zone(b,zone):continue
            t=v['text'];m=re.fullmatch(r'(Ø)?('+N+r')(°)?(?:±('+N+r')|-('+N+r'))?',t)
            if not m:continue
            dia,value,angle,tol,end=m.groups()
            if (dia and angle) or (end and dec(value)>=dec(end)):continue
            typ='直径' if dia else '角度' if angle else '距离'
            if not dia and not angle and not end and abs(abs(v['angle'])-90)<.1:
                a,c=v['arrows']
                if math.dist(a,c)>5*short(b)/max(sx,sy):typ='高度'
            p=parsed(typ,value)
            if end:
                p.update(value=value+'–'+end,lower_limit=value,upper_limit=end,limit_mode='range')
            if tol or v.get('symtol'):symdev(p,tol or v['symtol'])
            if angle:p['unit']='°'
            if v['upper'] is not None and v['lower'] is not None:
                if tol or end or v.get('symtol'):continue
                u,l=dec(v['upper']),dec(v['lower'])
                if u is None or l is None or u<l:continue
                p.update(upper_deviation=v['upper'],lower_deviation=v['lower'],
                         upper_limit=str(dec(value)+u),lower_limit=str(dec(value)+l))
            nearby=[r for r in rows if box(r) and (ov(box(r),b)>.40 or gap(box(r),b)<.22*short(b))]
            if nearby:
                # The same text may already exist with a wrong type or missing
                # stacked deviation. Never change human-confirmed rows.
                for r in nearby:
                    q=r.get('parsed',{})
                    if protected(r) or not eq(q.get('value'),value) or q.get('type') not in GENERIC|{'直径','角度'}:continue
                    if len(nearby)!=1:continue
                    before=copy.deepcopy(q);changed=False
                    if dia and q.get('type') in GENERIC:q['type']='直径';changed=True
                    if p.get('upper_deviation') is not None and p.get('lower_deviation') is not None and not q.get('upper_deviation') and not q.get('lower_deviation'):
                        for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit'):q[k]=p[k]
                        changed=True
                    if changed:
                        q['description']=r['description']=_36_descr(q)
                        r.setdefault('evidence',{})['c1240']={'before':before,'vector':v}
                        out['changed'].append(r['id'])
                continue
            # Do not add a truncated prefix if another numeric OCR annotation
            # overlaps the same position, or if the adjacent glyph is unresolved.
            if any(a['c']>=.85 and ov(a['b'],b)>.55 and a.get('p') and
                   not eq(a['p'].get('value'),value) for a in records):continue
            if not (dia or angle or end or v['upper'] is not None or typ=='高度' or len(value.split('.')[0])>=2):continue
            id_='40-V-'+str(round(b[0]))+'-'+str(round(b[1]))
            r=_36_row(p,b,t,'PDF尺寸线箭头与原始矢量字符独立复读',id_)
            r.setdefault('evidence',{})['c1240']={'vector':v}
            rows.append(r);out['added'].append({'id':r['id'],'value':p['value'],'type':typ})
        # A common weld note may explicitly give the number of internal welds.
        # Apply only to unique co-located length/width labels with both ranges
        # explicitly named in the same source note.
        notes=[norm(a['t']) for a in records if a['src']=='P' and
               re.search(r'内部.*焊缝长度.*焊缝宽度',norm(a['t']))]
        for r in rows:
            p=r.get('parsed',{})
            if protected(r) or p.get('type')!='焊缝宽度' or p.get('quantity')!=1 or not box(r):continue
            val=norm(p.get('value','')).replace('–','-')
            for l in rows:
                q=l.get('parsed',{});lb=box(l)
                if q.get('type')!='焊缝长度' or not lb or not isinstance(q.get('quantity'),int) or q['quantity']<=1:continue
                lv=norm(q.get('value','')).replace('–','-')
                if gap(box(r),lb)>12*max(short(box(r)),short(lb)):continue
                pattern=r'焊缝长度[:：]?'+re.escape(lv)+r'.*焊缝宽度[:：]?'+re.escape(val)
                if any(re.search(pattern,n.replace('--','-')) for n in notes):
                    p['quantity']=q['quantity'];p['description']=r['description']=_36_descr(p)
                    r.setdefault('evidence',{})['c1240_weld_count']={'linked_length':l['id'],'quantity':q['quantity']}
                    out['changed'].append(r['id']);break
        data.setdefault('counts',{}).update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        return out

    def apply(data,image,root,source=None,*,replay=False):
        result=_apply39(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            audit=_40_worksheet(trial,image,root,source,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);result=data['c1235_accuracy']
        except Exception as exc:
            audit={'revision':'C12.40','error':str(exc),'fallback':'C12.39'}
        result['local_revision']='C12.41';result['c1240']=audit
        print('C12.40 本地：',audit,flush=True)
        return result

    _apply_before_42 = apply

    def _42_explicit_weld(data, image, root, *, replay=False):
        """Recover complete labelled numeric weld dimensions inside drawing area."""
        root=Path(root); records=_36_records(root,data['image_size_px'])
        zone=_36_zone(records); audit={'added':[],'changed':[],'rejected':[]}
        if not zone:return audit
        valid,_=scope_guard(data,root,records,image,replay)
        npth=root/'number'/'result.json'
        markers=load(npth).get('original_links',[]) if npth.is_file() else []
        pattern=re.compile(r'^(?:打磨|点固|环焊|焊接|焊后)?焊缝(宽度|长度|余高)[:：]('+N+r')(?:[-~～—–]+('+N+r'))?$',re.I)
        def parse(a):
            m=pattern.fullmatch(norm(a['t']))
            if not m:return None
            typ={'宽度':'焊缝宽度','长度':'焊缝长度','余高':'焊缝余高'}[m[1]]
            if m[3] and (dec(m[2]) is None or dec(m[3]) is None or dec(m[2])>=dec(m[3])):return None
            return (typ,m[2],m[3])
        groups=stable(records,parse)
        for g in groups:
            b=g['b'];a=g['a'];typ,v,end=g['key']
            if not valid(b) or not inside_zone(b,zone):continue
            if any(box(m) and (ov(box(m),b)>.15 or gap(box(m),b)<.4*short(box(m))) for m in markers):continue
            reads=[q for q in records if q['src']=='O' and q['c']>=.85 and parse(q)==g['key'] and ov(q['b'],b)>.70]
            # The exact same complete phrase must be corroborated by independent
            # OCR passes, or by a separate process note with identical semantics.
            passes_seen={q['pass_'] for q in reads if q['pass_']}
            note=any(q['src']=='P' and not inside_zone(q['b'],zone) and
                     re.search(re.escape('焊缝'+('宽度' if typ=='焊缝宽度' else '长度' if typ=='焊缝长度' else '余高'))+r'[:：]'+re.escape(v)+(r'[-–—~～]+'+re.escape(end) if end else '')+r'(?![\d.])',norm(q['t'])) for q in records)
            if len(passes_seen)<2 and not (a['c']>=.95 and note):continue
            near=[r for r in data['items'] if box(r) and ov(box(r),b)>.30]
            if near:
                if len(near)==1 and not protected(near[0]):
                    row=near[0];p=row.get('parsed',{});target=v+'–'+end if end else v
                    if p.get('type') in GENERIC and norm(p.get('value',''))==norm(target):
                        before=p.get('type');p['type']=typ
                        row['description']=p['description']=_36_descr(p)
                        row.setdefault('evidence',{})['c1242']={'ocr':a['t'],'previous_type':before,'passes':sorted(passes_seen),'process_note':note}
                        audit['changed'].append({'id':row['id'],'from':before,'to':typ,'value':target})
                continue
            p=parsed(typ,v+'–'+end if end else v,unit='mm')
            if end:p.update(limit_mode='range',lower_limit=v,upper_limit=end)
            row=_36_row(p,b,a['t'],'图形区完整焊缝标注与独立文字证据一致','42-W-'+str(round(b[0]))+'-'+str(round(b[1])))
            row['evidence']['c1242']={'ocr':a['t'],'passes':sorted(passes_seen),'process_note':note}
            data['items'].append(row);audit['added'].append({'id':row['id'],'type':typ,'value':p['value']})
        data.setdefault('counts',{}).update(total=len(data['items']))
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        result=_apply_before_42(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            audit=_42_explicit_weld(trial,image,root,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);result=data['c1235_accuracy']
        except Exception as exc:audit={'error':str(exc),'fallback':'C12.41'}
        result['local_revision']='C12.42';result['c1242']=audit
        print('C12.42 本地：',audit,flush=True)
        return result

    _apply_before_43=apply

    def _43_reference_angles(data,image,root,*,replay=False):
        """Repair a damaged parenthesized dimension from its complete angle OCR."""
        root=Path(root);records=_36_records(root,data['image_size_px']);zone=_36_zone(records)
        out={'changed':[],'added':[]}
        if not zone:return out
        valid,_=scope_guard(data,root,records,image,replay)
        groups=stable(records,lambda a: (norm(a['t']) if re.fullmatch(r'\('+N+r'°\)',norm(a['t'])) else None))
        for g in groups:
            a=g['a'];b=g['b']
            if a['c']<.93 or not inside_zone(b,zone) or not valid(b):continue
            p=_36_parse(a['t'])
            if not p or p.get('type')!='角度' or not p.get('reference'):continue
            overlapping=[r for r in data['items'] if box(r) and ov(box(r),b)>.65]
            if len(overlapping)!=1:continue
            row=overlapping[0];q=row.get('parsed',{});rb=box(row)
            if protected(row) or not q.get('reference') or q.get('type') not in GENERIC:continue
            if ratio(rb,b)<.22 or ratio(rb,b)>.85:continue
            raw=''.join(str(t) for t in row.get('raw_texts',[]))
            if not re.fullmatch(r'\(\d{1,3}\)',norm(raw)):continue
            if not set(re.findall(r'\d',raw)) & set(re.findall(r'\d',a['t'])):continue
            before=copy.deepcopy(q);mark(row,p,'图中同位置完整参考角度复读，原短读数被覆盖',b,[a['t']])
            row['description']=row['parsed']['description']=_36_descr(row['parsed'])
            row.setdefault('evidence',{})['c1243']={'before':before,'ocr':a['t'],'confidence':a['c']}
            out['changed'].append({'id':row['id'],'before':before.get('value'),'value':p['value']})
        return out

    def apply(data,image,root,source=None,*,replay=False):
        result=_apply_before_43(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            audit=_43_reference_angles(trial,image,root,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);result=data['c1235_accuracy']
        except Exception as exc:audit={'error':str(exc),'fallback':'C12.42'}
        result['local_revision']='C12.43';result['c1243']=audit
        print('C12.43 本地：',audit,flush=True)
        return result

    _apply_angles43=apply

    def _43_labelled_length(data,image,root,*,replay=False):
        root=Path(root);records=_36_records(root,data['image_size_px']);zone=_36_zone(records)
        audit={'changed':[],'added':[]}
        if not zone:return audit
        valid,_=scope_guard(data,root,records,image,replay)
        pattern=re.compile(r'^[A-Z0-9/-]{3,80}压装长度:('+N+r')(?:(?:[+-]'+N+r')|(?:±'+N+r'))?$')
        def spec(a):
            match=pattern.fullmatch(norm(a['t']))
            return match[1] if match else None
        for g in stable(records,spec):
            a=g['a'];b=g['b'];v=g['key']
            if a['c']<.94 or len(passes(g))<2 or not inside_zone(b,zone) or not valid(b):continue
            near=[r for r in data['items'] if box(r) and ov(box(r),b)>.50]
            same=[r for r in near if eq(r.get('parsed',{}).get('value'),v)]
            if len(same)==1 and len(near)==1 and not protected(same[0]):
                r=same[0];p=r['parsed']
                if p.get('type') in GENERIC and p['type']!='长度':
                    before=p['type'];p['type']='长度';p['feature']='压装长度'
                    p['description']=r['description']=_36_descr(p)
                    r.setdefault('evidence',{})['c1243_label']={'text':a['t'],'previous_type':before}
                    audit['changed'].append({'id':r['id'],'value':v,'type':'长度'})
            elif not near:
                # OCR alone here confirms only the nominal. A single trailing -1
                # does not identify the missing upper tolerance.
                p=parsed('长度',v,unit='mm',feature='压装长度')
                r=_36_row(p,b,a['t'],'图中型号及压装长度经多次OCR一致，偏差需核对','43-L-'+str(round(b[0]))+'-'+str(round(b[1])))
                r['evidence']['c1243_label']={'text':a['t'],'passes':sorted(passes(g)),'tolerance_complete':False}
                data['items'].append(r);audit['added'].append({'id':r['id'],'value':v,'type':'长度'})
        data.setdefault('counts',{})['total']=len(data['items'])
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        result=_apply_angles43(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            audit=_43_labelled_length(trial,image,root,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);result=data['c1235_accuracy']
        except Exception as exc:audit={'error':str(exc),'fallback':'C12.43'}
        result['c1243_label']=audit
        print('C12.43 压装长度：',audit,flush=True)
        return result

    _apply_before_44=apply

    def _44_complete_reads(data,image,root,*,replay=False,records=None):
        root=Path(root);records=records if records is not None else _36_records(root,data['image_size_px'])
        valid,_=scope_guard(data,root,records,image,replay)
        groups=_36_clusters(records);audit={'changed':[],'conflicts':[]}
        for row in data['items']:
            q=row.get('parsed',{});b=box(row)
            if protected(row) or not b or q.get('type') not in GENERIC|{'待确认'} or q.get('datums') or q.get('fit') or q.get('components'):continue
            if q.get('reference') or q.get('basic'):continue
            oldtexts=[norm(t) for t in raw_strings(row)]
            if len(oldtexts)!=1 or not re.fullmatch(r'\.?\d+(?:\.\d+)?',oldtexts[0]):continue
            opts=[]
            for g in groups:
                p=g['a']['p'];bb=g['b'];txt=norm(g['a']['t'])
                if not p or p.get('type') not in ('直径','半径','倒角','角度') or not valid(bb):continue
                if p.get('reference') or p.get('basic') or p.get('datums'):continue
                pdf,k=_36_support(g,.88)
                if not (k>=2 and g['a']['c']>=.90 or pdf and k>=1):continue
                if ov(b,bb)<.85 or not .12<ratio(b,bb)<.8:continue
                if oldtexts[0] not in txt or not re.search('[ØR°]',txt,re.I):continue
                if _36_conflict(g,groups):continue
                if any(other is not row and box(other) and ov(box(other),bb)>.40 for other in data['items']):continue
                opts.append(g)
            if len(opts)!=1:
                if len(opts)>1:audit['conflicts'].append(row.get('id'))
                continue
            g=opts[0];p=copy.deepcopy(g['a']['p']);before=copy.deepcopy(q)
            p['description']=_36_descr(p)
            row.update(parsed=p,description=p['description'],bbox_px=g['b'],bbox_scope='whole_annotation')
            row.setdefault('evidence',{})['c1244']={'before':before,'raw':g['a']['t'],'passes':sorted(passes(g))}
            row['raw_texts']=list(dict.fromkeys(oldtexts+[g['a']['t']]))
            audit['changed'].append({'id':row.get('id'),'old':before.get('value'),'new':p.get('value'),'type':p.get('type')})
        return audit

    def apply(data,image,root,source=None,*,replay=False):
        result=_apply_before_44(data,image,root,source,replay=replay)
        trial=copy.deepcopy(data)
        try:
            audit=_44_complete_reads(trial,image,root,replay=replay)
            json.dumps(trial,ensure_ascii=False,allow_nan=False)
            data.clear();data.update(trial);result=data['c1235_accuracy']
        except Exception as exc:audit={'error':str(exc),'fallback':'C12.43'}
        result['local_revision']='C12.44';result['c1244']=audit
        print('C12.44 完整读数：',audit,flush=True)
        return result
    return _MergedNamespace(**locals())
