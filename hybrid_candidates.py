# -*- coding: utf-8 -*-
"""H022: bounded original-geometry hypotheses for semantic selection.
No answer data, drawing-specific coordinates, structural edits or API calls.
Candidate points are generated locally; semantic labels remain subject to H021 checks.
"""
import math
from pathlib import Path
import numpy as np

LINEAR={'距离','长度','宽度','高度','厚度','深度'}
RADIAL={'直径','半径'}

def _cross(a,b):
    return a[0]*b[1]-a[1]*b[0]

def _distbox(pt,b):
    return float(np.linalg.norm(np.maximum(np.maximum(b[:2]-pt,pt-b[2:]),0)))

def _intervals(seg,tip,u,tol):
    if not len(seg):return []
    d=seg-tip;n=np.array([-u[1],u[0]])
    perp=abs(d[:,:,0]*n[0]+d[:,:,1]*n[1]).max(1)
    v=d[:,:,0]*u[0]+d[:,:,1]*u[1]
    return sorted((float(a),float(b)) for a,b in zip(v[perp<tol].min(1),v[perp<tol].max(1)) if b-a>.025)

def _reach(iv,gap,start=0):
    end=start
    for l,r in iv:
        if r<start:continue
        if l>end+gap:break
        end=max(end,r)
    return end

def _cover(iv,L,gap=None):
    end=0.;total=0.
    for x,y in iv:
        l=max(0.,x);r=min(L,y)
        if r<=l:continue
        total+=max(0.,r-max(l,end));end=max(end,r)
    return total/max(L,1e-6)

def _curve_runs(paths):
    from description_vector import chains,fit_circle
    runs=[]
    for p in paths:
        if p.get('type') not in ('s','fs') or p.get('color') is None or max(p['color'])>=.8:continue
        for a in chains(p):
            # Very large combined CAD paths are searched only near an arrow.
            if len(a)>=8:runs.append(a)
        for it in p.get('items',[]):
            if it[0]!='c':continue
            a,b,c,d=map(np.asarray,it[1:]);t=np.linspace(0,1,33)[:,None]
            runs.append((1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d)
    return runs,fit_circle

def vector_candidates(source,page,size,tasks,all_boxes):
    """Associate a real filled arrow to a nearby annotation ray or opposed
    span, then to real original vector curves/connected boundary junctions."""
    if not source or Path(source).suffix.lower()!='.pdf' or not tasks:return {}
    import fitz
    from vector_dim import arrow_paths,_page_drawings
    W,H=size;out={}
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return {}
        scale=np.array([W/pg.rect.width,H/pg.rect.height])
        if abs(scale[0]/scale[1]-1)>.02:return {}
        paths=_page_drawings(pg)
        if len(paths)>15000:return {}
        seg,arrows=arrow_paths(pg,list(pg.rect))
        if not len(seg) or not arrows or len(seg)>180000 or len(arrows)>900:return {}
        lens=np.linalg.norm(seg[:,1]-seg[:,0],axis=1);seg=seg[lens>.08];lens=lens[lens>.08]
        if not len(seg):return {}
        sv=seg[:,1]-seg[:,0];smin=seg.min(1);smax=seg.max(1)
        # Arc run index is tiny relative to individual vector strokes.
        runs,fit_circle=_curve_runs(paths)
        rboxes=np.array([np.r_[r.min(0),r.max(0)] for r in runs]) if runs else np.empty((0,4))
        boxes=np.array([np.array(b)/np.tile(scale,2) for b in all_boxes if b])
        def inside_text(pt,bb):
            return bool(len(boxes) and np.any(np.all((pt>=boxes[:,:2])&(pt<=boxes[:,2:]),axis=1)))
        cache={}
        def ray(i):
            if i in cache:return cache[i]
            tip,d,h=arrows[i];u=-d;tol=max(.12,.10*h)
            iv=_intervals(seg,tip,u,tol)
            end=_reach(iv,max(.18,.22*h),start=h)
            cache[i]=end
            return end
        def leader(i,b,t):
            tip,d,h=arrows[i];u=-d;mid=(b[:2]+b[2:])/2
            end=ray(i)
            if end<1.4*h:return None
            # Reach the text neighbourhood on the same actual ray (label
            # can be above a dimension line); or one observed elbow.
            along=float((mid-tip)@u);z=tip+u*np.clip(along,h,end)
            dist=_distbox(z,b)
            if dist<=.73*t and along>=h and along<=end+t:return z,None,dist
            endpt=tip+u*end
            near=np.linalg.norm(seg-endpt,axis=2)
            inds=np.where((near.min(1)<max(.25,.23*h))&(lens>.8*h))[0]
            opts=[]
            for k in inds:
                a,c=seg[k] if near[k,0]<=near[k,1] else seg[k,::-1]
                v=c-a
                if abs(float((v/lens[k])@u))>.96:continue
                q=a+v*np.clip(float((mid-a)@v)/lens[k]**2,0,1)
                dd=_distbox(q,b)
                if dd<.65*t:opts.append((dd,q,a))
            if not opts:return None
            dd,q,a=min(opts,key=lambda z:z[0]);return q,a,dd
        def arc_options(tip,d,h,t):
            if not len(rboxes):return []
            pad=max(.22,.18*h)
            hit=np.where(np.all((tip>=rboxes[:,:2]-pad)&(tip<=rboxes[:,2:]+pad),axis=1))[0]
            opts=[]
            for k in hit:
                a=runs[k];v=a[1:]-a[:-1];L2=(v*v).sum(1)
                f=np.clip(((tip-a[:-1])*v).sum(1)/np.maximum(L2,1e-9),0,1)
                dis=np.linalg.norm(tip-a[:-1]-f[:,None]*v,axis=1);ix=int(dis.argmin())
                if dis[ix]>pad:continue
                for pts in [a]+[a[max(0,ix-n):min(len(a),ix+n+2)] for n in (8,16,32,64)]:
                    fitted=fit_circle(pts,.65)
                    if fitted is None:continue
                    c,R,span=fitted
                    if abs(np.linalg.norm(tip-c)-R)>pad or abs(float((tip-c)@d)/R)<.96:continue
                    # At least two genuine, separated contour samples outside text.
                    candidates=[p for p in pts if not inside_text(p,None) and np.linalg.norm(p-tip)>max(.5,.20*t)]
                    if not candidates:continue
                    near_pt=min(pts,key=lambda p:np.linalg.norm(p-tip))
                    far_pt=max(candidates,key=lambda p:np.linalg.norm(p-near_pt))
                    if np.linalg.norm(near_pt-far_pt)<max(1,.55*t) or inside_text(near_pt,None):continue
                    opts.append((span,near_pt,far_pt,c,R))
            opts.sort(key=lambda x:-x[0]);unique=[]
            for a in opts:
                if all(np.linalg.norm(a[3]-b[3])>max(.2,.04*a[4]) or abs(a[4]-b[4])>max(.2,.04*a[4]) for b in unique):unique.append(a)
                if len(unique)>=2:break
            return unique
        def endpoints(tip,u,t,h):
            # Along a perpendicular dimension extension ray, require a
            # second intersecting stroke with evidence in a different direction.
            normal=np.array([-u[1],u[0]]);opts=[]
            for n in (normal,-normal):
                iv=_intervals(seg,tip,n,max(.14,.12*h));end=min(_reach(iv,max(.24,.25*h),start=max(.1,.2*h)),18*t)
                if end<.55*t:continue
                a=seg[:,0]-tip;v=sv
                den=v[:,0]*n[1]-v[:,1]*n[0]
                valid=(abs(den)>.45*lens)&(lens>max(.8,.75*t))
                ids=np.nonzero(valid)[0]
                if not len(ids):continue
                # Solve the two lines' intersection, constrained to actual segments.
                av=a[ids];vv=v[ids];de=den[ids]
                lam=-(av[:,0]*n[1]-av[:,1]*n[0])/de
                pts=seg[ids,0]+lam[:,None]*vv
                dist=(pts-tip)@n
                keep=(lam>=-.015)&(lam<=1.015)&(dist>.40*t)&(dist<=end+max(.2,.15*h))
                for pt,dd in zip(pts[keep],dist[keep]):
                    if not inside_text(pt,None):opts.append((float(dd),pt))
            opts.sort(key=lambda it:it[0]);unique=[]
            for dd,p in opts:
                if all(np.linalg.norm(p-q)>max(.5,.25*t) for q in unique):unique.append(p)
                if len(unique)>=2:break
            return unique
        def px(pt):return [round(float(x),2) for x in pt*scale]
        for task in tasks:
            typ=task['type'];b=np.array(task['bbox_px'])/np.tile(scale,2);t=min(b[2:]-b[:2]);mid=(b[:2]+b[2:])/2
            if t<.7 or typ not in RADIAL|LINEAR:continue
            indices=[i for i,(a,d,h) in enumerate(arrows) if .13*t<h<3*t and np.linalg.norm(a-mid)<35*t and not inside_text(a,None)]
            if len(indices)>55:indices=sorted(indices,key=lambda i:np.linalg.norm(arrows[i][0]-mid))[:55]
            opts=[]
            if typ in RADIAL and not (typ=='半径' and task.get('local',{}).get('basic')):
                for i in indices:
                    tip,d,h=arrows[i];z=leader(i,b,t)
                    if z is None:continue
                    near,elbow,dist=z
                    if inside_text(near,None):continue
                    for span,p,q,c,R in arc_options(tip,d,h,t):
                        opts.append({'mode':'leader','anchors_px':[px(tip),px(near)],'points_px':[px(p),px(q)],'elbow_px':px(elbow) if elbow is not None else None,'quality':'vector_arc','score':round(3+min(span,6)/6-dist/max(t,.1),3),'reason':'原矢量箭头、连续引线及独立曲线拟合'})
            if typ in LINEAR|{'直径'}:
                for ii,i in enumerate(indices):
                    p,d,h=arrows[i]
                    for j in indices[ii+1:]:
                        q,e,k=arrows[j];v=q-p;L=np.linalg.norm(v)
                        if not max(2*h,1.2*t)<L<65*t or float(d@e)>-.98 or abs(_cross(d,v))>max(.15,.11*h):continue
                        u=v/L;proj=float((mid-p)@u);off=abs(_cross(u,mid-p))
                        if not -.55*t<=proj<=L+.55*t or off>1.45*t:continue
                        if any(.2*h<float((z-p)@u)<L-.2*h and abs(_cross(u,z-p))<max(.15,.11*h) for n,(z,_,_) in enumerate(arrows) if n not in (i,j)):continue
                        iv=_intervals(seg,p,u,max(.16,.12*h))
                        if _cover(iv,L)<.53:continue
                        a=endpoints(p,u,t,h);c=endpoints(q,u,t,k)
                        for x in a:
                            for y in c:
                                # Both extension endpoints on the same side
                                # of the dimension line; no mismatched view.
                                if _cross(u,x-p)*_cross(u,y-q)<=0:continue
                                opts.append({'mode':'span','anchors_px':[px(p),px(q)],'points_px':[px(x),px(y)],'elbow_px':None,'quality':'vector_span','score':round(2-min(1,off/max(t,.1)),3),'reason':'原矢量相对箭头、尺寸线及垂直界线末端交叉'})
            opts.sort(key=lambda x:-x['score']);unique=[]
            for c in opts:
                if not all(all(math.dist(p,q)>max(3,t*scale[0]*.22) for p,q in zip(c['points_px'],a['points_px'])) for a in unique):continue
                unique.append(c)
                if len(unique)>=3:break
            if unique:out[task['id']]=unique
    return out

def crop_candidates(options,b,shape,max_count=3):
    W,H=shape;bw,bh=b[2]-b[0],b[3]-b[1]
    def pt(p):
        return [round((p[0]-b[0])*W/bw),round((p[1]-b[1])*H/bh)]
    out=[]
    for c in options:
        raw=c['points_px']+c['anchors_px']+([c['elbow_px']] if c.get('elbow_px') else [])
        if not all(b[0]<=x<b[2] and b[1]<=y<b[3] for x,y in raw):continue
        pts=[pt(p) for p in raw]
        if not all(0<=x<W and 0<=y<H for x,y in pts):continue
        out.append({'n':len(out)+1,'mode':c['mode'],'points':pts[:2],'anchors':pts[2:4],'elbow':pts[4] if len(pts)>4 else None,'quality':c['quality']})
        if len(out)>=max_count:break
    return out

def select(answer,target):
    n=answer.get('candidate')
    if type(n) is not int:return None
    return next((c for c in target.get('geometry_candidates',[]) if c['n']==n),None)

def raster_candidates(image,task,b,anchors_fn,all_boxes,polygon=None):
    """Bounded crop pixel hypotheses. Still require model selection and the
    original H021 geometric acceptance; not independent semantic ground truth."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    typ=task['type']
    if typ not in RADIAL|LINEAR:return []
    if typ=='半径' and task.get('local',{}).get('basic'):return []
    im=image.crop(tuple(b)).convert('L');w,h0=im.size
    if polygon:
        from PIL import ImageDraw
        mask=Image.new('L',im.size,0);ImageDraw.Draw(mask).polygon([(x-b[0],y-b[1]) for x,y in polygon],fill=255)
        im=Image.composite(im,Image.new('L',im.size,255),mask)
    ratio=min(1.,768/max(w,h0),math.sqrt(420000/(w*h0)))
    if ratio<1:im=im.resize((max(1,round(w*ratio)),max(1,round(h0*ratio))),Image.Resampling.LANCZOS)
    W,H=im.size;scale=np.array([W/w,H/h0]);origin=np.array(b[:2])
    def loc(p):return (np.array(p)-origin)*scale
    def glob(p):return [round(float(v),2) for v in np.array(p)/scale+origin]
    a=np.array(task['bbox_px']);q=np.r_[loc(a[:2]),loc(a[2:])];q=np.rint(q).astype(int)
    if q[0]<0 or q[1]<0 or q[2]>=W or q[3]>=H:return []
    t=float(min(q[2:]-q[:2]))
    if t<8:return []
    ink=np.asarray(im)<155
    dt=distance_transform_edt(~ink)
    # Every candidate point is on real original ink or at most two pixels away.
    tol=max(1.5,min(2.8,.075*t))
    local_boxes=[np.r_[loc(np.array(x)[:2]),loc(np.array(x)[2:])] for x in all_boxes if x and x[2]>b[0] and x[0]<b[2] and x[3]>b[1] and x[1]<b[3]]
    def in_box(p):return any(x[0]-1<=p[0]<=x[2]+1 and x[1]-1<=p[1]<=x[3]+1 for x in local_boxes)
    def samples(p):
        ps=np.asarray(p);xy=np.rint(ps).astype(int)
        valid=(xy[...,0]>=0)&(xy[...,0]<W)&(xy[...,1]>=0)&(xy[...,1]<H)
        return valid&(dt[np.clip(xy[...,1],0,H-1),np.clip(xy[...,0],0,W-1)]<=tol)
    def support(p,q):
        return float(samples(np.linspace(p,q,max(9,min(90,round(np.linalg.norm(q-p)))))).mean())
    out=[]
    if typ in RADIAL:
        # Existing local line detector/ray finder supplies the actual possible
        # leaders; curvature is measured on both sides of the indicated tip.
        rays=anchors_fn(im,q.tolist(),typ)
        for pair in rays:
            p,z=map(lambda x:np.array(x,dtype=float),pair);v=z-p;L=np.linalg.norm(v)
            if L<max(12,t*.9) or in_box(p) or in_box(z) or support(p,z)<.7:continue
            u=v/L;n=np.array([-u[1],u[0]])
            # Arc must visibly bend; a straight extension may not impersonate
            # a radius. Both angular sectors must contain continuous ink.
            rs=np.arange(max(6,t*.65),min(150,t*6.5)+.01,max(1.5,t*.13))
            theta=np.radians(np.arange(18,74,4))
            for R in rs:
                for sign in (-1,1):
                    center=p+sign*R*u
                    arcs=[center-sign*R*np.cos(theta)[:,None]*u+k*R*np.sin(theta)[:,None]*n for k in (-1,1)]
                    hits=[samples(v) for v in arcs]
                    if min(x.mean() for x in hits)<.77:continue
                    if any(x[-5:].mean()<.8 for x in hits):continue
                    # Separate real contour samples and avoid annotation text.
                    ps=[v[-3] for v in arcs]
                    if np.linalg.norm(ps[0]-ps[1])<max(12,t*.9) or any(in_box(x) or not samples([x])[0] for x in ps):continue
                    score=sum(x.mean() for x in hits)/2
                    out.append({'mode':'leader','anchors_px':[glob(p),glob(z)],'points_px':[glob(x) for x in ps],'elbow_px':None,'quality':'raster_arc','score':round(float(score),3),'reason':'局部墨迹引线与两侧弧形采样假设'})
        # H021 requires a witness close to the leader arrow. A local arc
        # sample at the actual tip is a valid endpoint, the other is on arc.
        for c in out:c['points_px'][0]=c['anchors_px'][0]
    elif typ in LINEAR:
        ends=(task.get('semantic_option') or {}).get('proof',{}).get('arrow_tips_px') or []
        if len(ends)!=2:return []
        a,c=map(loc,ends);v=c-a;L=np.linalg.norm(v)
        if L<max(12,t*.9):return []
        u=v/L;n=np.array([-u[1],u[0]])
        def options(p):
            ans=[]
            for sign in (-1,1):
                for d in np.arange(max(8,.5*t),min(150,10*t)+.01,max(2,t*.15)):
                    pt=p+sign*d*n
                    if not samples([pt])[0] or in_box(pt) or support(p,pt)<.8:continue
                    l=max(8,.7*t)
                    if max(support(pt,pt+u*l),support(pt,pt-u*l))<.80:continue
                    ans.append((sign,d,pt))
            return ans[:8]
        for sign,dd,x in options(a):
            for ss,ee,y in options(c):
                if sign!=ss:continue
                out.append({'mode':'span','anchors_px':[glob(a),glob(c)],'points_px':[glob(x),glob(y)],'elbow_px':None,'quality':'raster_span','score':round(1/(1+abs(dd-ee)/max(t,1)),3),'reason':'已确认尺寸箭头、连续像素界线及横向交叉边'})
    out.sort(key=lambda x:-x['score']);unique=[]
    for c in out:
        if any(sum(math.dist(p,q) for p,q in zip(c['points_px'],x['points_px']))<max(8,t/ratio) for x in unique):continue
        unique.append(c)
        if len(unique)>=3:break
    return unique


def allowed_features(typ,mode,quality,choices):
    if typ=='直径':
        allowed={'两侧相对轮廓所限定','内圆轮廓','外圆轮廓','圆孔','圆柱外轮廓'} if mode=='span' else {'引线所指圆形实体轮廓','内圆轮廓','外圆轮廓','圆孔','圆柱外轮廓'}
        if quality=='linked_arc':allowed={'引线所指圆形实体轮廓'}
    elif typ=='半径':
        allowed={'引线所指实体圆弧','内凹圆弧','外凸圆弧','圆角过渡'}
        if quality=='linked_arc':allowed={'引线所指实体圆弧'}
    else:
        allowed=set(choices)-{'两孔中心之间','孔中心与轮廓边之间','轴线与轮廓边之间','孔口与孔底之间','两中心线之间','斜面与基准方向之间'}
    return [x for x in choices if x in allowed]


def inside_selection(candidate,polygon):
    if polygon is None:return True
    # Sample the observed witness connections; do not rely on endpoints
    # alone for concave freeform selections.
    def inside(q):
        x,y=q;hit=False
        for (a,b),(c,d) in zip(polygon,polygon[1:]+polygon[:1]):
            if (b>y)!=(d>y) and x<(c-a)*(y-b)/(d-b)+a:hit=not hit
        return hit
    points=candidate['points_px'];anchors=candidate['anchors_px'];elbow=candidate.get('elbow_px')
    lines=[(anchors[0],points[0]),(anchors[1],points[1])]
    if candidate['mode']=='span':lines.append(tuple(anchors))
    elif elbow:lines.extend(((anchors[0],elbow),(elbow,anchors[1])))
    else:lines.append(tuple(anchors))
    return all(inside(a+(np.asarray(b)-a)*t) for p,q in lines for a,b in [(np.asarray(p),np.asarray(q))] for t in np.linspace(0,1,max(3,min(300,math.ceil(math.dist(a,b)/3)))))
