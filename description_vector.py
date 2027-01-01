# -*- coding: utf-8 -*-
"""Local evidence-only entity association in vector PDF, H015.
Uses only original drawing strokes and current target annotation bbox.
No reference answers; no number or geometry-field changes.
"""
import re, math
from pathlib import Path
import numpy as np

RADIAL=re.compile(r'^(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中)?)(?:图中|图示|所指|所标注的|标注的|所示|的|圆形轮廓|圆柱特征|圆弧)*(?P<flag>参考|理论正确)?(?P<kind>直径|半径)(?=为|是|不得|不应|最大|最小|应在|：)')
def safe(row):
    return not row.get('errors') and not any(row.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','review_suggestion','manual_confirmation'))
def cross2(a,b):
    return a[0]*b[1]-a[1]*b[0]

def fit_circle(points,min_span=.50):
    # Require real extended, non-collinear arc points, not three convenient pixels.
    a=np.asarray(points,dtype=float)
    if len(a)<8:return None
    c0=a.mean(0);v=a-c0
    try:cx=np.linalg.lstsq(np.c_[2*v,np.ones(len(v))],(v*v).sum(1),rcond=None)[0][:2]+c0
    except np.linalg.LinAlgError:return None
    r=np.linalg.norm(a-cx,axis=1);R=float(r.mean())
    if not 1.5<R<1200 or np.max(abs(r-R))>max(.045,.003*R):return None
    theta=np.unwrap(np.arctan2(a[:,1]-cx[1],a[:,0]-cx[0]));span=abs(theta[-1]-theta[0]);travel=np.abs(np.diff(theta)).sum()
    if span<min_span or travel>span*1.05 or span>7:return None
    return cx,R,float(span)
def chains(path):
    """Continuous, ordered polyline runs in CAD vector exports."""
    p=[];runs=[]
    for it in path.get('items',[]):
        if it[0]!='l':
            if len(p)>1:runs.append(np.array(p))
            p=[];continue
        u,v=tuple(it[1]),tuple(it[2])
        if p and math.dist(p[-1],u)>.035:
            if len(p)>1:runs.append(np.array(p))
            p=[]
        if not p:p=[u]
        p.append(v)
    if len(p)>1:runs.append(np.array(p))
    return runs

def finish(data,source,page=1):
    if not source or Path(source).suffix.lower()!='.pdf':return []
    import fitz
    from vector_dim import arrow_paths
    rows=data.get('items',[]);W,H=data.get('image_size_px',(0,0));changes=[]
    if not W or not H:return changes
    targets=[r for r in rows if safe(r) and r.get('bbox_px') and r.get('parsed',{}).get('quantity') in (1,'1',None) and (m:=RADIAL.match(r.get('description',''))) and m['kind']==r.get('parsed',{}).get('type')]
    if not targets:return changes
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return changes
        scale=np.array([W/pg.rect.width,H/pg.rect.height])
        if abs(scale[0]/scale[1]-1)>.02:return changes
        paths=pg.get_drawings()
        if len(paths)>15000:return changes
        _,arrows=arrow_paths(pg,list(pg.rect))
        if not arrows or len(arrows)>900:return changes
        # Only use independent contour/thin dimension line weight distinction.
        widths=sorted({round(p.get('width') or 0,2) for p in paths if p.get('type')=='s' and p.get('color') is not None and max(p['color'])<.5 and (p.get('width') or 0)>.06})
        if len(widths)<2:return changes
        # Need distinct drafting line weight classes, not a small numerical variation.
        thin_limit=next((w for w in widths if .15<w<.65 and any(x/w>2 for x in widths if x<2)),None)
        if thin_limit is None:return changes
        cutoff=thin_limit*1.35
        contour_min=thin_limit*1.9
        thin=[];thick=[];straight=[];circle=[];contour_edges=[]
        for p in paths:
            if p.get('type')!='s' or p.get('color') is None or max(p['color'])>=.5:continue
            w=p.get('width') or 0
            for a in chains(p):
                if w<=cutoff and w>.06:
                    thin.extend(zip(a[:-1],a[1:]))
                elif w>=contour_min:
                    contour_edges.extend(zip(a[:-1],a[1:]))
                    if len(a)>=8:
                        thick.append(a)
                        q=fit_circle(a)
                        if q:circle.append((a,*q))
                    elif len(a)==2 and np.linalg.norm(a[1]-a[0])>1:straight.append(a)
        if not thin or not thick or not contour_edges:return changes
        contour_edges=np.array(contour_edges);CE=contour_edges[:,1]-contour_edges[:,0];CL=np.linalg.norm(CE,axis=1)
        thin=np.array(thin);lens=np.linalg.norm(thin[:,1]-thin[:,0],axis=1);bboxes=np.array([np.r_[a.min(0),a.max(0)] for a in thick]);boxes=np.array([np.array(r['bbox_px'])/np.tile(scale,2) for r in rows if r.get('bbox_px')])
        # Trace a straight leader from an actual arrow backwards. Source
        # may terminate the line at tip, base, or through the filled triangle.
        def assoc(tip,d,h,b,t):
            delta=thin-tip; normal=np.array([-d[1],d[0]]); perp=abs(delta@normal).max(1);along=delta@(-d)
            mask=(perp<max(.10,.09*h))&(lens>.15*h)&(along.max(1)>0)&(along.min(1)<35*t)
            iv=sorted((max(0,l),r) for l,r in zip(along[mask].min(1),along[mask].max(1)) if r>0)
            end=0.;tol=max(.15,.18*h);started=False
            for l,r in iv:
                if not started:
                    if l>h+tol:break
                    started=True
                elif l>end+tol:break
                end=max(end,r)
            if end<h*.6:return None
            # Closest actual reachable line point to text; require near box.
            # Dimension labels can sit above their line, or at an elbow.
            mid=(b[:2]+b[2:])/2;alongmid=np.dot(mid-tip,-d)
            z=tip-d*np.clip(alongmid,0,end)
            def distance(bb,point):return np.linalg.norm(np.maximum(np.maximum(bb[:2]-point,point-bb[2:]),0))
            dist=distance(b,z)
            if dist>.65*t:
                # One real elbow, no free gap or arbitrary nearest segment.
                endpoint=tip-d*end
                dd=np.linalg.norm(thin-endpoint,axis=2)
                inds=np.where(dd.min(1)<tol)[0]
                opts=[]
                for i in inds:
                    u,v=thin[i] if dd[i,0]<=dd[i,1] else thin[i,::-1]
                    dv=v-u
                    if lens[i]<h*.6 or abs(np.dot(dv/lens[i],d))>.97:continue
                    zz=u+dv*np.clip(np.dot(mid-u,dv)/(lens[i]**2),0,1)
                    opts.append((distance(b,zz),zz))
                if not opts:return None
                dist,z=min(opts,key=lambda x:x[0])
                if dist>.65*t:return None
            # No other annotation with a closer distance to the same leader point.
            if any(distance(q,z)<dist-.15*t and np.linalg.norm(q-b)>.05 for q in boxes):return None
            return z
        def near_arcs(tip,d,h):
            idx=np.where((bboxes[:,0]-.3*h<=tip[0])&(bboxes[:,2]+.3*h>=tip[0])&(bboxes[:,1]-.3*h<=tip[1])&(bboxes[:,3]+.3*h>=tip[1]))[0]
            out=[]
            for i in idx:
                a=thick[i];u=a[:-1];v=a[1:]-u;L2=(v*v).sum(1);q=np.clip(((tip-u)*v).sum(1)/np.maximum(L2,1e-12),0,1);dist=np.linalg.norm(tip-u-q[:,None]*v,axis=1);j=int(np.argmin(dist))
                if dist[j]>max(.10,.13*h):continue
                # First fit the whole path, then local contiguous windows
                # around the real contact for long compound contours.
                opts=[]
                full=fit_circle(a)
                if full:opts.append((a,*full))
                for n in (12,25,50,100,200):
                    x=a[max(0,j-n):min(len(a),j+n+2)]
                    f=fit_circle(x)
                    if f:opts.append((x,*f))
                for pts,c,R,span in opts:
                    if abs(np.linalg.norm(tip-c)-R)>max(.11,.13*h) or abs(np.dot((tip-c)/R,d))<.985:continue
                    out.append((span,pts,c,R))
            return out
        for r in targets:
            p=r['parsed'];old=r['description'];m=RADIAL.match(old);b=np.array(r['bbox_px'])/np.tile(scale,2);t=min(b[2:]-b[:2]);mid=(b[:2]+b[2:])/2
            if t<1.2:continue
            # A diameter dimension in an axial view may have no visible
            # circular outline. Verify the actual opposed arrow pair on the
            # same axis, their connection to the target and parallel thick
            # contour edges at both tips. Never equate a thin line with part.
            if m['kind']=='直径':
                pairs=[]
                for tip,d,h in arrows:
                    if not .18*t<h<2.5*t or np.linalg.norm(mid-tip)>35*t:continue
                    if assoc(tip,d,h,b,t) is None:continue
                    for q,dq,hq in arrows:
                        if np.dot(d,dq)>-.998 or not .8<h/hq<1.25:continue
                        v=q-tip;L=np.linalg.norm(v)
                        if not 2*h<L<65*t or abs(cross2(d,v))>max(.12,.08*h):continue
                        unit=v/L
                        # No intervening arrows on this very dimension line.
                        if any(.2*h<np.dot(x-tip,unit)<L-.2*h and abs(cross2(unit,x-tip))<max(.12,.08*h) for x,_,_ in arrows):continue
                        # Both physical edges must be perpendicular to this
                        # dimension axis and touch the indicated endpoints.
                        def contour(pt):
                            a=contour_edges[:,0];u=np.clip(((pt-a)*CE).sum(1)/np.maximum(CL**2,1e-12),0,1)
                            dist=np.linalg.norm(pt-a-u[:,None]*CE,axis=1)
                            ix=np.where((dist<max(.10,.10*h))&(CL>1.4*h)&(abs(CE@unit)<.045*CL))[0]
                            return None if len(ix)==0 else contour_edges[ix[CL[ix].argmax()]]
                        E=contour(tip);F=contour(q)
                        if E is None or F is None:continue
                        # Confirm the actual thin dimension stroke between
                        # arrowheads, excluding the annotation gap.
                        dd=thin-tip;normal=np.array([-unit[1],unit[0]])
                        sel=abs(dd@normal).max(1)<max(.10,.08*h)
                        intervals=sorted((max(0,l),min(L,u)) for l,u in zip((dd@unit)[sel].min(1),(dd@unit)[sel].max(1)) if u>0 and l<L)
                        cover=0.;end=0.
                        for l,u in intervals:
                            cover+=max(0,u-max(l,end));end=max(end,u)
                        if cover<.55*L:continue
                        pairs.append((tip,q,E,F))
                if pairs:
                    a,q,E,F=pairs[0]
                    if all(min(np.linalg.norm(x-a)+np.linalg.norm(y-q),np.linalg.norm(y-a)+np.linalg.norm(x-q))<.2*t for x,y,_,_ in pairs):
                        new=(m['view'] or '图中')+'两侧平行轮廓所限定的'+(m['flag'] or '')+'直径'+old[m.end():]
                        r['description']=p['description']=new
                        r.setdefault('evidence',{})['description_vector_h015']={'previous':old,'rule':'同一实际尺寸线的相对双箭头分别接触两侧垂直于尺寸线的实体粗轮廓','arrow_tips_px':[(a*scale).tolist(),(q*scale).tolist()],'contours_px':[(E*scale).tolist(),(F*scale).tolist()]}
                        changes.append(r['id']);continue
            opts=[]
            for tip,d,h in arrows:
                if not .18*t<h<2.5*t or np.linalg.norm(mid-tip)>35*t:continue
                z=assoc(tip,d,h,b,t)
                if z is None:continue
                arcs=near_arcs(tip,d,h)
                if not arcs:continue
                arcs.sort(key=lambda x:-x[0]);span,pts,c,R=arcs[0]
                if any(np.linalg.norm(q[2]-c)>max(.12,.015*R) or abs(q[3]-R)>max(.12,.015*R) for q in arcs[1:]):continue
                opts.append((tip,d,h,pts,c,R,span,z))
            if not opts:continue
            tip,d,h,pts,c,R,span,z=opts[0]
            if any(np.linalg.norm(q[4]-c)>max(.12,.015*R) or abs(q[5]-R)>max(.12,.015*R) for q in opts[1:]):continue
            label=None;kind=m['kind']
            if kind=='直径':
                # Complete coaxial circles visible, not arbitrary tangent
                # arcs or a single circle labelled a hole.
                if span<5.8:continue
                neighbors=[rr for a,cc,rr,s in circle if s>5.8 and np.linalg.norm(cc-c)<max(.12,.006*R) and abs(rr-R)>max(.3,.04*R)]
                inner=any(rr<R for rr in neighbors);outer=any(rr>R for rr in neighbors)
                if inner!=outer:label='同心轮廓中'+('外侧圆的' if inner else '内侧圆的')
                elif inner and outer:label='同心轮廓中间圆的' if len({round(rr,1) for rr in neighbors})==2 else None
            elif kind=='半径' and span<3.4:
                # True tangential connections at both arc endpoints. No
                # inner/outer designation based on curvature alone.
                def tangent(pt):
                    for line in straight:
                        a,v=line
                        if np.linalg.norm(a-pt)>np.linalg.norm(v-pt):a,v=v,a
                        L=np.linalg.norm(v-a)
                        if np.linalg.norm(a-pt)<max(.12,.005*R) and L>.22*R and abs(np.dot((v-a)/L,(pt-c)/R))<.10:return True
                    return False
                if tangent(pts[0]) and tangent(pts[-1]):label='两直线轮廓圆角过渡处的'
            if label is None:
                # Unique original vector arrow, linked thin leader and fitted real contour.
                # A single proved arc is enough to identify the measured contour, not its material side.
                r.setdefault('evidence',{})['hybrid_geometry_h019']={
                    'kind':'linked_arc','tip_px':(tip*scale).tolist(),
                    'leader_point_px':(z*scale).tolist(),'center_px':(c*scale).tolist(),
                    'contour_points_px':[(pts[0]*scale).tolist(),(pts[len(pts)//2]*scale).tolist(),(pts[-1]*scale).tolist()],
                    'arc_angle_rad':float(span),'rule':'独立矢量连续引线与实际实体圆弧拟合'}
                continue
            new=(m['view'] or '图中')+label+(m['flag'] or '')+kind+old[m.end():]
            if new==old:continue
            r['description']=p['description']=new
            r.setdefault('evidence',{})['description_vector_h015']={'previous':old,'rule':'真实矢量折线圆弧拟合、引线连续关联目标文字、径向箭头及同心或切向实体关系','tip_px':(tip*scale).tolist(),'center_px':(c*scale).tolist(),'radius_pdf':R,'arc_angle_rad':span,'leader_point_px':(z*scale).tolist()}
            changes.append(r['id'])
    return changes


def finish_one_endpoint(data):
    """Use only already independently confirmed H007 endpoint proof.
    Label the known boundary and explicitly keep the unknown end generic."""
    changed=[]
    for r in data.get('items',[]):
        if not safe(r):continue
        old=r.get('description','');p=r.get('parsed') or {}
        proof=(r.get('evidence') or {}).get('description_h007') or {}
        turns=proof.get('contour_turns_px') or [];tips=proof.get('arrow_tips_px') or []
        if len(turns)!=2 or len(tips)!=2 or sum(bool(x) for x in turns)!=1:continue
        if any(proof.get('datum_labels') or []):continue
        m=re.search(r'两尺寸界线之间的(?=(?:参考|理论正确)?(?:水平|竖直)(?:距离|长度|宽度|高度|厚度|尺寸))',old)
        if not m:continue
        k=0 if abs(tips[0][0]-tips[1][0])>abs(tips[0][1]-tips[1][1]) else 1
        idx=0 if turns[0] else 1
        lower=tips[idx][k]<tips[1-idx][k]
        side=('左侧' if lower else '右侧') if k==0 else ('上侧' if lower else '下侧')
        other=('右侧' if lower else '左侧') if k==0 else ('下侧' if lower else '上侧')
        new=old[:m.start()]+side+'轮廓转折边至'+other+'尺寸界线的'+old[m.end():]
        r['description']=p['description']=new
        r.setdefault('evidence',{})['description_vector_h015']={'previous':old,'rule':'仅一端的H007实体轮廓转折证据，另一端明确保留为尺寸界线','arrow_tips_px':tips,'contour_turns_px':turns}
        changed.append(r['id'])
    return changed

def finish_centerline_height(data,source,page=1):
    """A vertical dimension from a real circle centerline to another level.
    Require two independent semicircle/arc contours, a connected horizontal
    centerline and an opposed pair of native arrowheads. No value assumptions.
    """
    if not source or Path(source).suffix.lower()!='.pdf':return []
    rows=data.get('items',[]);W,H=data.get('image_size_px',(0,0));changes=[]
    if not W or not H:return changes
    targets=[r for r in rows if safe(r) and r.get('bbox_px') and r.get('parsed',{}).get('type') in ('距离','高度')
             and r['parsed'].get('quantity') in (1,'1',None) and not any(r['parsed'].get(k) for k in ('reference','basic','limit_mode','fit','datums'))
             and re.fullmatch(r'\d+(?:\.\d+)?',str(r['parsed'].get('value','')))
             and (r['bbox_px'][3]-r['bbox_px'][1])>1.5*(r['bbox_px'][2]-r['bbox_px'][0])
             and re.search(r'(?:距离|定位尺寸|高度)为',r.get('description',''))
             and not re.search(r'中心线|轴线|基准|孔距|中心距|两孔|端面|偏心|水平',r.get('description',''))]
    if len(targets)<2:return changes
    import fitz
    from vector_dim import arrow_paths,_page_drawings
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return changes
        scale=np.array([W/pg.rect.width,H/pg.rect.height])
        if abs(scale[0]/scale[1]-1)>.02:return changes
        paths=_page_drawings(pg)
        if len(paths)>15000:return changes
        _,arrows=arrow_paths(pg,list(pg.rect))
        if not arrows or len(arrows)>900:return changes
    circ=[];horiz=[]
    for path in paths:
        if path.get('type')!='s':continue
        for a in chains(path):
            if len(a)>=8:
                q=fit_circle(a,2.4)
                if q:circ.append(q)
            for u,v in zip(a[:-1],a[1:]):
                if abs(u[1]-v[1])<.07 and abs(u[0]-v[0])>.06:
                    horiz.append((min(u[0],v[0]),max(u[0],v[0]),(u[1]+v[1])/2))
    if not circ or not horiz:return changes
    ax=np.array(horiz);centers=[]
    for c,R,span in circ:
        if span>5.8 or any(np.linalg.norm(c-k)<.025*R and abs(S-R)<.025*R and abs(span+t-2*math.pi)<.3 and k is not c for k,S,t in circ):
            if not any(np.linalg.norm(k-c)<.05*R for k,S in centers):centers.append((c,R))
    def traced(c,a,R):
        l,r=sorted((c[0],a[0]))
        if not 1.2*R<r-l<10*R or abs(c[1]-a[1])>max(.12,.045*R):return False
        segs=ax[(abs(ax[:,2]-a[1])<max(.09,.025*R))&(ax[:,1]>l)&(ax[:,0]<r)]
        iv=sorted((max(l,x),min(r,X)) for x,X,y in segs)
        end=l;covered=0
        for x,X in iv:
            if x>end+.45*R:return False
            covered+=max(0,X-max(x,end));end=max(end,X)
        return end>r-.2*R and covered>.68*(r-l)
    candidates=[]
    for row in targets:
        b=np.asarray(row['bbox_px'])/np.tile(scale,2);x,y,X,Y=b;w=X-x
        hits=[]
        for a,u,h in arrows:
            if abs(u[1])<.98 or not x-.8*w<=a[0]<=X+1.15*w:continue
            for z,v,j in arrows:
                if u[1]*v[1]>-.96 or abs(a[0]-z[0])>.19*min(h,j) or not .8<h/j<1.25:continue
                if not 1.8*h<abs(z[1]-a[1])<16*h:continue
                if (z[1]-a[1])*u[1]>=0:continue # outward arrowheads
                for c,R in centers:
                    if not traced(c,a,R):continue
                    # The *other* endpoint must lie beside the annotation;
                    # allow an external label extending away from centerline.
                    if not y-.35*w<=z[1]<=Y+.35*w:continue
                    lo,hi=sorted((a[1],z[1]));overlap=max(0,min(Y,hi)-max(y,lo))
                    outside=(z[1]<a[1] and Y<=z[1]+.35*w or z[1]>a[1] and y>=z[1]-.35*w)
                    if overlap<.35*min(hi-lo,Y-y) and not outside:continue
                    hits.append((c,R,a,z))
        if len(hits)==1:candidates.append((row,*hits[0]))
    for row,c,R,a,z in candidates:
        # Independent measurement on opposite side of the same actual center.
        if not any(other is not row and np.linalg.norm(c-k)<.08*R and (z[1]-a[1])*(q[1]-t[1])<0 for other,k,S,t,q in candidates):continue
        p=row['parsed'];old=row['description'];m=re.search(r'(?:距离|定位尺寸|高度)为',old)
        if not m:continue
        view=re.match(r'^((?:上组|下组)?[A-Z](?:-[A-Z])?(?:向视图|剖视图|局部放大图)中)',old)
        prefix=view[1] if view else ''
        before=old[len(prefix):m.start()]
        name=re.fullmatch(r'([\u4e00-\u9fff]{2,12})的',before)
        part=name[1] if name and not re.search(r'图示|图中|界线|标注|竖直|水平|尺寸',name[1]) else ''
        side='上侧' if z[1]<a[1] else '下侧'
        subject=f'{part}相对圆形要素中心线的{side}定位高度' if part else f'圆形要素中心线至{side}尺寸界线的高度'
        desc=prefix+subject+'为'+old[m.end():]
        p.update(type='高度',description=desc);row['description']=desc
        ev={'previous_description':old,'center_px':(c*scale).tolist(),'arrow_endpoints_px':[(a*scale).tolist(),(z*scale).tolist()],'basis':'原图圆心弧线、连续中心线及两侧独立成对箭头'}
        row.setdefault('evidence',{})['centerline_height']=ev
        changes.append({'id':row.get('id'),**ev})
    return changes

def finish_axial_limit_lengths(data,source,page=1):
    """Open-arrow dual-unit stacks aligned along the axis of a section.
    Require independent open arrowheads, dimension line, shared extension
    coordinate and a physical dashed longitudinal axis between opposite labels.
    """
    if not source or Path(source).suffix.lower()!='.pdf':return []
    import fitz
    from vector_dim import _page_drawings
    W,H=data.get('image_size_px',(0,0));out=[]
    if not W or not H:return out
    rows=[r for r in data.get('items',[]) if safe(r) and r.get('bbox_px') and r.get('parsed',{}).get('type') in ('距离','长度')
        and r['parsed'].get('limit_mode')=='limits' and r['parsed'].get('inch_value')
        and re.fullmatch(r'\d+\.\d+/\d+\.\d+',str(r['parsed'].get('value','')))
        and not r['parsed'].get('reference') and r['parsed'].get('quantity') in (1,None,'1')]
    if len(rows)<3:return out
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return out
        scale=np.array([W/pg.rect.width,H/pg.rect.height])
        if abs(scale[0]/scale[1]-1)>.02:return out
        paths=_page_drawings(pg)
        if len(paths)>15000:return out
    seg=np.asarray([(tuple(it[1]),tuple(it[2])) for p in paths for it in p.get('items',[]) if it[0]=='l'])
    if not len(seg) or len(seg)>120000:return out
    # Index oblique stroke endpoints. A V has two symmetric limbs returning
    # from the arrow tip, not two unrelated oblique contour segments.
    delta=seg[:,1]-seg[:,0];oblique=seg[(abs(delta[:,0])>1)&(abs(delta[:,1])>.2)&(abs(delta[:,1])<.35*abs(delta[:,0]))]
    tips={}
    for u,v in oblique:
        for a,b in ((u,v),(v,u)):tips.setdefault(tuple(np.round(a,2)),[]).append(b-a)
    arrows=[]
    for a,ds in tips.items():
        for u in ds:
            if any(u[0]*v[0]>0 and u[1]*v[1]<0 and abs(u[0]-v[0])<.12*abs(u[0]) and abs(u[1]+v[1])<.15*abs(u[0]) for v in ds):
                arrows.append((np.array(a),np.sign(u[0]),abs(u[0])));break
    if len(arrows)<6 or len(arrows)>2500:return out
    hs=seg[abs(delta[:,1])<.16];vs=seg[abs(delta[:,0])<.16]
    if not len(hs) or not len(vs):return out
    horizontal=np.c_[hs[:,:,0].min(1),hs[:,:,0].max(1),hs[:,:,1].mean(1)]
    vertical=np.c_[vs[:,:,1].min(1),vs[:,:,1].max(1),vs[:,:,0].mean(1)]
    options=[]
    for row in rows:
        b=np.array(row['bbox_px'])/np.tile(scale,2);x,y,X,Y=b;h=Y-y
        if not h>8:continue
        possible=[]
        for a,d,k in arrows:
            if d!=1 or not Y-.15*h<a[1]<Y+.45*h or not a[0]<x+.1*h:continue
            for c,e,j in arrows:
                L=c[0]-a[0]
                if e!=-1 or not .7<j/k<1.4 or abs(a[1]-c[1])>.08*k or not .8*h<L<8*h or c[0]<X-.12*h:continue
                p=(a[1]+c[1])/2
                lines=horizontal[(abs(horizontal[:,2]-p)<.12*k)&(horizontal[:,1]>a[0])&(horizontal[:,0]<c[0])]
                iv=sorted((max(a[0],l),min(c[0],r)) for l,r,_ in lines)
                end=a[0];covered=0
                for l,r in iv:
                    if l>end+.23*L:break
                    covered+=max(0,r-max(end,l));end=max(end,r)
                if covered<.72*L or end<c[0]-.08*L:continue
                # Both extension lines must actually connect near the arrow.
                def extensions(q):
                    z=vertical[(abs(vertical[:,2]-q[0])<.12*k)&(vertical[:,0]<q[1]+.5*k)&(vertical[:,1]>q[1]-.5*k)]
                    return any(r-l>h for l,r,_ in z)
                if extensions(a) and extensions(c):possible.append((a,c,k))
        if len(possible)==1:options.append((row,*possible[0]))
    if len(options)<3:return out
    for row,a,c,k in options:
        group=[(r,u,v,j) for r,u,v,j in options if abs(u[0]-a[0])<.2*min(k,j)]
        if len(group)<3:continue
        low=min(u[1] for r,u,v,j in group);high=max(u[1] for r,u,v,j in group);L=c[0]-a[0]
        if high-low<2*L:continue
        # A chain of at least four collinear, similarly sized horizontal
        # dashes with physical gaps across the shared dimension extent.
        mid=horizontal[(horizontal[:,2]>low+.15*(high-low))&(horizontal[:,2]<high-.15*(high-low))&(horizontal[:,1]>a[0]-.1*L)&(horizontal[:,0]<c[0]+.1*L)]
        axis=None
        for l,r,y in mid:
            d=r-l
            if not .04*L<d<.25*L:continue
            ds=sorted((u,v) for u,v,z in mid if abs(z-y)<.08*k and .82*d<v-u<1.18*d)
            if len(ds)<4:continue
            if ds[-1][1]-ds[0][0]<.65*L:continue
            if sum(.15*d<ds[i+1][0]-ds[i][1]<.8*d for i in range(len(ds)-1))<3:continue
            axis=y;break
        if axis is None:continue
        p=row['parsed'];old=row.get('description','')
        if not re.search(r'^(?:图示|图中|所标注|所指|标注的|尺寸|距离|长度)',old) or re.search(r'孔深|壁厚|端面|基准|槽宽',old):continue
        up,lo=str(p['upper_limit']),str(p['lower_limit']);inch=p['inch_value']
        desc=f'图示沿回转轴线方向的长度，上、下极限分别为{up} mm和{lo} mm（{inch} in）。'
        p.update(type='长度',description=desc);row['description']=desc
        ev={'previous_description':old,'arrow_endpoints_px':[(a*scale).tolist(),(c*scale).tolist()],'axis_y_px':float(axis*scale[1]),'basis':'双单位极限标注、原图开口箭头及共用尺寸界线、长短间断轴线'}
        row.setdefault('evidence',{})['axial_limit_length']=ev
        out.append({'id':row.get('id'),**ev})
    return out
