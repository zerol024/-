# -*- coding: utf-8 -*-
"""H014: proof-based description enrichment only. No reference data or identifiers."""
import re, math
from pathlib import Path
import numpy as np

PREFIX=re.compile(r'^(?P<pre>.*?)(?P<flag>参考|理论正确)?(?P<direction>水平|竖直|横向|竖向|轴向|斜向)?(?P<kind>距离|长度|宽度|高度|厚度|深度|直径|半径|尺寸)(?=为|是|不得|应在|：)')
GENERIC_REL=re.compile(r'两(?:条)?尺寸界线(?:之间|间)的|两尺寸界线之间的')
LINEAR={'距离','长度','宽度','高度','厚度','深度','基本尺寸'}
def safe(r):
    return not r.get('errors') and not any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','review_suggestion','manual_confirmation'))
def update(r,new,rule,**proof):
    old=r['description']
    if new==old:return False
    r['description']=r['parsed']['description']=new
    r.setdefault('evidence',{})['description_relation_h014']={'previous':old,'rule':rule,**proof}
    return True

def finish(data,source,page=1):
    """Only independently linked actual PDF extension strokes and fitted circular curves."""
    if not source or Path(source).suffix.lower()!='.pdf':return []
    import fitz
    from vector_dim import arrow_paths
    rows=data.get('items',[]);W,H=data.get('image_size_px',(0,0));changes=[]
    if not W or not H:return changes
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return changes
        sx,sy=W/pg.rect.width,H/pg.rect.height
        if abs(sx/sy-1)>.02:return changes
        scale=np.array([sx,sy]); paths=pg.get_drawings()
        if len(paths)>15000:return changes
        seg,arrows=arrow_paths(pg,list(pg.rect))
        if not len(seg) or not arrows or len(arrows)>900:return changes
        axis=[[],[]];curve=[];straight=[];thin=[]
        for path in paths:
            if path.get('type') not in ('s','fs') or path.get('color') is None or max(path['color'])>=.8:continue
            width=path.get('width') or 0
            for it in path['items']:
                if it[0]=='l':
                    u,v=np.array(it[1]),np.array(it[2]);d=abs(u-v);k=int(d[1]>d[0])
                    if max(d)<.5:continue
                    if min(d)<.08:axis[k].append((min(u[k],v[k]),max(u[k],v[k]),(u[1-k]+v[1-k])/2,width))
                    if width<=.65:thin.append((u,v))
                    else:straight.append((u,v,width))
                elif it[0]=='c' and width>.4:
                    a,b,c,d=map(np.array,it[1:]);ts=np.linspace(0,1,25)[:,None]
                    pts=(1-ts)**3*a+3*(1-ts)**2*ts*b+3*(1-ts)*ts**2*c+ts**3*d
                    mid=pts.mean(0);v=pts-mid
                    try:
                        ctr2=np.linalg.lstsq(np.c_[2*v,np.ones(len(v))],(v*v).sum(1),rcond=None)[0][:2];ctr=mid+ctr2
                    except np.linalg.LinAlgError:continue
                    rad=np.linalg.norm(pts-ctr,axis=1);R=rad.mean()
                    if R<1 or R>600 or np.ptp(rad)>max(.05,.005*R) or np.linalg.norm(a-d)<.22*R:continue
                    curve.append((pts,ctr,float(R),width))
        def linked(k,u,a,b,tol):
            lo,hi=sorted((a,b))
            if hi-lo<max(.3,tol):return False
            intervals=sorted((max(lo,l),min(hi,r)) for l,r,c,w in axis[k] if abs(u-c)<tol and w<=.65 and r>lo and l<hi)
            end=lo
            for l,r in intervals:
                if l>end+tol:return False
                end=max(end,r)
                if end>=hi-tol:return True
            return False
        # Shared actual extension line, never just equal x/y or a value match.
        eq=[]
        for r in rows:
            p=r.get('parsed') or {};e=r.get('evidence') or {};b=r.get('bbox_px')
            proof=e.get('description_h007') or e.get('description_h004') or {}
            ends=proof.get('arrow_tips_px') or proof.get('arrow_tip_px')
            if p.get('type') not in LINEAR or not isinstance(ends,list) or len(ends)!=2 or not b:continue
            z=np.array(ends,float)/scale
            k=int(abs(z[1,1]-z[0,1])>abs(z[1,0]-z[0,0]));t=min((b[2]-b[0])/sx,(b[3]-b[1])/sy)
            if t<2 or abs(z[1,1-k]-z[0,1-k])>.10*t:continue
            z=z[z[:,k].argsort()];eq.append((r,k,z,t))
        # H019: candidate physical boundaries for the model, using independently
        # linked extension strokes and distinct thin/thick PDF line weights.
        # Do not classify a hole, material side, or slot solely from line positions.
        weights=sorted({w for lines in axis for _,_,_,w in lines if .10<w<2})
        thin_base=next((w for w in weights if .15<w<.65 and any(v/w>2 for v in weights)),None)
        if thin_base is not None:
            for r,k,z,t in eq:
                if not safe(r) or not GENERIC_REL.search(r.get('description','')):continue
                choices=[];tol=max(.10,.045*t)
                for q in z:
                    hits=[]
                    # A thick physical edge normal to the extension must
                    # intersect its actual continuous thin stroke.
                    for l,u,c,w in axis[k]:
                        if w<thin_base*1.9 or not l-tol<=q[k]<=u+tol or u-l<.5*t:continue
                        gap=abs(c-q[1-k])
                        if not .35*t<gap<12*t or not linked(1-k,q[k],q[1-k],c,tol):continue
                        hit=q.copy();hit[1-k]=c
                        hits.append((gap,hit))
                    hits.sort(key=lambda x:x[0]);unique=[]
                    for _,hit in hits:
                        if all(np.linalg.norm(hit-v)>tol for v in unique):unique.append(hit)
                        if len(unique)>=3:break
                    choices.append([(v*scale).tolist() for v in unique])
                if all(choices):
                    r.setdefault('evidence',{})['hybrid_boundaries_h019']={'points_px':choices,'arrow_tips_px':[(v*scale).tolist() for v in z],'rule':'真实尺寸箭头、连续细尺寸界线与独立粗实体边相交'}
        for r,k,z,t in eq:
            old=r.get('description','');m=GENERIC_REL.search(old)
            if not m or not safe(r):continue
            opts=[]
            for q,j,y,T in eq:
                if r is q or j!=k:continue
                p=q['parsed'];val=str(p.get('value') or '')
                if not re.fullmatch(r'\d+(?:\.\d+)?',val) or val==str(r['parsed'].get('value')) or p.get('quantity') not in (None,1,'1'):continue
                if abs(z[0,1-k]-y[0,1-k])>12*t:continue
                tol=max(.10,.045*min(t,T))
                for i in (0,1):
                    for h in (0,1):
                        if abs(z[i,k]-y[h,k])>tol or not linked(1-k,z[i,k],z[i,1-k],y[h,1-k],tol):continue
                        # Distinct spans; same endpoint cannot be merely two
                        # copies of one coincident callout.
                        if abs(z[1-i,k]-y[1-h,k])<.5*t:continue
                        opts.append((i,h,q,y))
            # One unambiguous relation only.
            if len(opts)!=1:continue
            i,h,q,y=opts[0];p=q['parsed'];direction=('左','右') if k==0 else ('上','下')
            label=p['type'] if p['type']!='基本尺寸' else '基本尺寸'
            new=old[:m.start()]+f"与标注值为{p['value']} mm的{label}共用{direction[i]}侧尺寸界线，两界线间的"+old[m.end():]
            if update(r,new,'两组独立箭头及同一条连续垂直尺寸界线；无零件名称猜测',other_id=q['id'],shared_tips_px=[(z[i]*scale).tolist(),(y[h]*scale).tolist()]):changes.append(r['id'])
        # Circular contour: direct leader from actual arrow base to the target
        # text, with arrow tip on a fitted real circular PDF stroke.
        if not curve or not thin:return changes
        thin=np.array(thin);vec=thin[:,1]-thin[:,0];length=np.linalg.norm(vec,axis=1)
        for r in rows:
            p=r.get('parsed') or {};old=r.get('description','');m=PREFIX.match(old);b=r.get('bbox_px')
            if p.get('type') not in ('直径','半径') or not m or not b or not safe(r):continue
            if not re.fullmatch(r'(?:(?:[A-Z](?:-[A-Z])?(?:向视图|剖视图|局部放大图)|主视图|俯视图|侧视图|端视图|视图)中)?(?:图中|图示|所指|所标注的|标注的|图中所标注的|图中标注的|圆形轮廓|圆弧|圆柱特征|的)*',m['pre']):continue
            if p.get('quantity') not in (None,1,'1'):continue
            b=np.array(b,float)/np.tile(scale,2);mid=(b[:2]+b[2:])/2;t=min(b[2:]-b[:2])
            if t<2:continue
            opts=[]
            for tip,d,h in arrows:
                if np.linalg.norm(mid-tip)>24*t or not .2*t<h<2*t:continue
                base=tip-d*h
                # Actual straight line touching arrow base, parallel to arrow.
                mask=(abs(vec@np.array([-d[1],d[0]]))<.04*length)&(length>h*.5)
                for a,z in thin[mask]:
                    if np.linalg.norm(a-base)>np.linalg.norm(z-base):a,z=z,a
                    if np.linalg.norm(a-base)>max(.22,.16*h) or np.dot(z-a,d)>0:continue
                    dist=np.linalg.norm(np.maximum(np.maximum(b[:2]-z,z-b[2:]),0))
                    if dist>.55*t:continue
                    # Do not borrow a line ending next to another dimension.
                    if any(q is not r and q.get('bbox_px') and np.linalg.norm(np.maximum(np.maximum(np.array(q['bbox_px'][:2])/scale-z,z-np.array(q['bbox_px'][2:])/scale),0))<dist-.12*t for q in rows):continue
                    for pts,ctr,R,w in curve:
                        near=np.min(np.linalg.norm(pts-tip,axis=1))
                        if near>max(.20,.15*h,.075*R) or abs(np.linalg.norm(tip-ctr)-R)>max(.12,.12*h) or abs(np.dot((tip-ctr)/R,d))<.98:continue
                        opts.append((tip,pts,ctr,R,w,z))
            if not opts:continue
            tip,pts,ctr,R,w,z=opts[0]
            if any(np.linalg.norm(o[0]-tip)>.18*t or np.linalg.norm(o[2]-ctr)>.15*t or abs(o[3]-R)>.15*t for o in opts):continue
            # Only a real concentric contour, or a tangent rounded corner,
            # gives a more specific object than 'the circular contour'.
            inner=outer=False
            for ps,ct,rr,ww in curve:
                if np.linalg.norm(ct-ctr)>max(.10,.012*R) or abs(rr-R)<max(.25,.05*R):continue
                if rr<R:inner=True
                else:outer=True
            label=None
            if p['type']=='直径' and inner!=outer:label='同心轮廓中'+('外侧圆的' if inner else '内侧圆的')
            elif p['type']=='半径':
                def tangent(end):
                    rad=(end-ctr)/R
                    for a,z,ww in straight:
                        if np.linalg.norm(a-end)>np.linalg.norm(z-end):a,z=z,a
                        if np.linalg.norm(a-end)<max(.12,.02*R) and np.linalg.norm(z-a)>.3*R and abs(np.dot((z-a)/np.linalg.norm(z-a),rad))<.08:return True
                    return False
                if tangent(pts[0]) and tangent(pts[-1]) and np.dot((pts[0]-ctr)/R,(pts[-1]-ctr)/R)<.85:label='两直线轮廓圆角过渡处的'
            if not label:
                r.setdefault('evidence',{})['hybrid_geometry_h019']={'kind':'linked_arc','tip_px':(tip*scale).tolist(),'leader_point_px':(z*scale).tolist(),'center_px':(ctr*scale).tolist(),'contour_points_px':[(pts[0]*scale).tolist(),(pts[len(pts)//2]*scale).tolist(),(pts[-1]*scale).tolist()],'rule':'实际连续箭头引线及贝塞尔实体圆弧拟合'}
                continue
            view=re.match(r'.*?视图中|.*?剖视图中|.*?局部放大图中',m['pre'])
            new=(view[0] if view else '图中')+label+(m['flag'] or '')+m['kind']+old[m.end():]
            if update(r,new,'实际引线箭头与圆弧拟合、同心轮廓或切向直线关联',tip_px=(tip*scale).tolist(),center_px=(ctr*scale).tolist(),radius_pdf=R):changes.append(r['id'])
    return changes
