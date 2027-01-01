# -*- coding: utf-8 -*-
"""Independent vector angular association. No reference/filename lookups."""
import math,re
from pathlib import Path
import numpy as np
from description_vector import chains,fit_circle,safe

PAT=re.compile(r'^(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中)?)(?:图中|图示|所指|所标注的|标注的|所示|的)*(?P<flag>参考|理论正确)?角度(?=为|是|不得|应在|：)')

def distbox(a,b):
    return np.linalg.norm(np.maximum(np.maximum(b[:2]-a,a-b[2:]),0),axis=-1)
def angle(a,b):
    return math.degrees(math.acos(float(np.clip(np.dot(a,b)/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))

def finish(data,source,page=1):
    if not source or Path(source).suffix.lower()!='.pdf':return []
    rows=data.get('items',[]);W,H=data.get('image_size_px',(0,0));changed=[]
    targets=[r for r in rows if safe(r) and r.get('bbox_px') and r.get('parsed',{}).get('type')=='角度' and r.get('parsed',{}).get('quantity') in (1,'1',None) and PAT.match(r.get('description',''))]
    if not targets or not W or not H:return []
    import fitz
    from vector_dim import arrow_paths
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return []
        sc=np.array([W/pg.rect.width,H/pg.rect.height]);scale=np.tile(sc,2)
        if abs(sc[0]/sc[1]-1)>.02:return []
        paths=pg.get_drawings()
        if len(paths)>15000:return []
        widths=sorted({round(x.get('width') or 0,2) for x in paths if x.get('type')=='s' and x.get('color') and max(x['color'])<.5 and (x.get('width') or 0)>.06})
        thin_limit=next((w for w in widths if .15<w<.65 and any(x/w>2 for x in widths if x<2)),None)
        if thin_limit is None:return []
        _,arrows=arrow_paths(pg,list(pg.rect))
        if not arrows or len(arrows)>900:return []
        thin=[];arcs=[];circles=[]
        for x in paths:
            if x.get('type')!='s' or not x.get('color') or max(x['color'])>=.5:continue
            w=x.get('width') or 0
            if not .06<w:continue
            for a in chains(x):
                if w<=thin_limit*1.35:
                    if len(a)==2:thin.append(a)
                    elif len(a)>=8:
                        f=fit_circle(a,.045)
                        if f:arcs.append((a,*f))
                elif w>=thin_limit*1.9 and len(a)>=8:
                    f=fit_circle(a)
                    if f and f[2]>5.70:circles.append(f[:2])
        if not arcs or not thin:return []
        lines=np.asarray(thin);u=lines[:,0];v=lines[:,1]-u;L=np.linalg.norm(v,axis=1)
        arrow_pts=np.array([x[0] for x in arrows]);arrow_dirs=np.array([x[1] for x in arrows]);arrow_size=np.array([x[2] for x in arrows])
        def edge_arrow(endpoint,c,R,t):
            z=arrow_pts-c;length=np.linalg.norm(z,axis=1);tang=np.abs((z*arrow_dirs).sum(1))/np.maximum(length,1e-9)
            dist=np.linalg.norm(arrow_pts-endpoint,axis=1)
            ix=np.flatnonzero((dist<np.maximum(.15,1.3*arrow_size))&(abs(length-R)<np.maximum(.25,.15*arrow_size))&(tang<.20)&(arrow_size>.10*t)&(arrow_size<2.5*t))
            if len(ix)==0:return None
            pos=arrow_pts[ix[dist[ix].argmin()]]
            if any(np.linalg.norm(arrow_pts[k]-pos)>.18*t for k in ix):return None
            return pos
        def radial_line(c,tip,t):
            r=np.linalg.norm(tip-c);direction=(tip-c)/r;normal=np.array([-direction[1],direction[0]])
            d0=u-c;d1=lines[:,1]-c
            along=np.stack([d0@direction,d1@direction],1);perp=np.stack([d0@normal,d1@normal],1)
            # Extension line on the ray, inwards towards the object, with
            # one end near the arc, not a stray short tick.
            mask=(abs(perp).max(1)<max(.25,.12*t))&(L>1.4*t)&(along.max(1)>r-.9*t)&(along.min(1)<r-1.4*t)&(along.min(1)>-t)
            ix=np.flatnonzero(mask)
            return None if not len(ix) else lines[ix[L[ix].argmax()]]
        def circle_centers(c,tip,t):
            r=np.linalg.norm(tip-c);direction=(tip-c)/r;normal=np.array([-direction[1],direction[0]])
            opts=[]
            for cc,rr in circles:
                a=cc-c;along=float(a@direction)
                if along<max(2*t,rr*2) or along>r+t or abs(float(a@normal))>max(.3,.08*t) or rr>along*.22:continue
                if not any(np.linalg.norm(cc-x[0])<max(.3,.08*t) for x in opts):opts.append((cc,along))
            return opts
        view_labels=[]
        for block in pg.get_text('dict').get('blocks',[]):
            for line in block.get('lines',[]):
                word=''.join(s['text'] for s in line.get('spans',[])).strip()
                m=re.fullmatch(r'VIEW\s+([A-Z](?:-[A-Z])?)',word,re.I)
                if m:view_labels.append((m[1].upper(),np.array(line['bbox'])))
        def view_at(center,R):
            matches=[]
            for name,box in view_labels:
                pos=(box[:2]+box[2:])/2
                if abs(pos[0]-center[0])<.22*R and .60*R<pos[1]-center[1]<1.60*R:matches.append((name,box))
            if len(matches)==1:return matches[0][0]+'向视图中',(matches[0][1]*scale).tolist()
            return '图中',None
        for row in targets:
            try:nominal=float(str(row['parsed']['value']).rstrip('°'))
            except (TypeError,ValueError):continue
            if not 2<nominal<178:continue
            b=np.array(row['bbox_px'])/scale;mid=(b[:2]+b[2:])/2;t=min(b[2:]-b[:2])
            cand=[]
            for a,c,R,span in arcs:
                if abs(np.linalg.norm(mid-c)-R)>1.5*t:continue
                near=distbox(np.array([a[0],a[-1]]),b)
                if near.min()>.65*t or near.max()<1.2*t:continue
                i=int(near.argmin());inner=a[0] if i==0 else a[-1];outer=a[-1] if i==0 else a[0]
                tip=edge_arrow(outer,c,R,t)
                if tip is None:continue
                cand.append((c,R,inner,tip,span))
            opts=[]
            for i,(c,R,p,A,s) in enumerate(cand):
                for cc,rr,q,B,ss in cand[i+1:]:
                    if np.linalg.norm(c-cc)>max(.5,.002*R) or abs(R-rr)>max(.5,.003*R):continue
                    if math.dist(p,q)>3.5*max(b[2:]-b[:2]) or math.dist(A,B)<t:continue
                    center=(c+cc)/2;va=A-center;vb=B-center;vm=mid-center
                    if abs(angle(va,vb)-nominal)>max(.35,min(1.,nominal*.015)):continue
                    if abs(angle(va,vm)+angle(vm,vb)-angle(va,vb))>.8:continue
                    # Both broken arc pieces and their text gap together cover the angle.
                    if abs(math.degrees(s+ss)+angle(p-center,q-center)-nominal)>1.7:continue
                    e=radial_line(center,A,t);f=radial_line(center,B,t)
                    if e is None or f is None:continue
                    ca=circle_centers(center,A,t);cb=circle_centers(center,B,t)
                    pairs=[(x,y) for x,ra in ca for y,rb in cb if abs(ra-rb)<max(.35,.002*max(ra,rb)) and np.linalg.norm(x-y)>2*t]
                    label='两径向尺寸界线相对于共同圆心的'
                    evidence_centers=[]
                    if len(pairs)==1:
                        label='两圆形轮廓中心相对于共同圆心的';evidence_centers=[(x*sc).tolist() for x in pairs[0]]
                    opts.append((center,A,B,e,f,label,evidence_centers))
            if not opts:continue
            c,A,B,e,f,label,centers=opts[0]
            if any(np.linalg.norm(x-c)>max(.5,.002*np.linalg.norm(A-c)) or min(np.linalg.norm(a-A)+np.linalg.norm(b-B),np.linalg.norm(a-B)+np.linalg.norm(b-A))>.25*t for x,a,b,*_ in opts[1:]):continue
            old=row['description'];m=PAT.match(old)
            view,view_box=view_at(c,np.linalg.norm(A-c))
            new=view+label+(m['flag'] or '')+'角度'+old[m.end():]
            if new==old:continue
            row['description']=row['parsed']['description']=new
            row.setdefault('evidence',{})['description_angular_h017']={'previous':old,'rule':'同一圆心的两段尺寸圆弧夹住目标文字，真实切向箭头、径向界线及几何角度一致；圆形中心只在双闭合轮廓中心与同一分布半径吻合时确认','center_px':(c*sc).tolist(),'arrow_tips_px':[(A*sc).tolist(),(B*sc).tolist()],'radial_lines_px':[(e*sc).tolist(),(f*sc).tolist()],'object_centers_px':centers,'view_label_bbox_px':view_box}
            changed.append(row['id'])
    return changed
