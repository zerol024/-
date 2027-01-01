# -*- coding: utf-8 -*-
"""Description-only, spatial evidence. Never rewrites any structured field."""
import re,math
from collections import defaultdict
from number_finish import box,center,size
GDT={'圆跳动','全跳动','对称度','位置度','垂直度','平行度','面轮廓度','线轮廓度','同轴度','圆度','圆柱度','平面度','直线度','倾斜度','同心度'}

def finish(data):
    rows=data.get('items',[]); groups=defaultdict(list); audit=[]
    def generic(r):return bool(re.match(r'^(?:图示|图中)(?:的)?(?:被测要素|轮廓|被测轮廓|[一1]处特征)',r.get('description') or ''))
    for r in rows:
        p=r.get('parsed') or {};e=r.get('evidence') or {}
        if p.get('type') in GDT and box(r) and (e.get('vector_frame') or e.get('numbered_finish') or e.get('raster_frame_finish')):
            key=(p.get('type'),str(p.get('value')),str(p.get('datums')),str(p.get('modifiers')))
            groups[key].append(r)
    for group in groups.values():
        # Two identical independent feature-control frames on the same row/
        # column: report their spatial position, not an imagined feature name.
        if len(group)!=2:continue
        a,b=group;A,B=box(a),box(b);x,y=center(A);u,v=center(B)
        h=max(size(A),size(B))
        if abs(y-v)<1.2*h and abs(x-u)>4*h:
            labels=('左侧','右侧') if x<u else ('右侧','左侧')
        elif abs(x-u)<1.2*h and abs(y-v)>4*h:
            labels=('上方','下方') if y<v else ('下方','上方')
        else:continue
        for r,label,other in zip(group,labels,reversed(group)):
            if not generic(r) or r.get('human_confirmed') or r.get('inspection_confirmed') or r.get('manual_override') or r.get('review_suggestion'):continue
            old=r['description'];new=re.sub(r'^(?:图示|图中)(?:的)?(被测要素|轮廓|被测轮廓|[一1]处特征)',lambda m:'图中'+label+'公差框所指的'+m[1].replace('被测要素','要素').replace('被测轮廓','轮廓'),old,count=1)
            if old!=new:
                r['description']=new
                # parsed.description is non-structural prose, not a field.
                r['parsed']['description']=new
                r.setdefault('evidence',{})['description_position_finish']={'previous':old,'reason':'相同形位公差的两个独立框，按实际框位置区分，不推断零件','paired_bbox':box(other)}
                audit.append(r['id'])
    # A feature explicitly derived from a prior geometry/text rule can
    # supply missing context only when its type agrees and the current
    # sentence is generic. Stale or conflicting feature names are ignored.
    for r in rows:
        p=r.get('parsed') or {};e=r.get('evidence') or {};old=r.get('description') or ''
        typ=str(p.get('type') or '');feature=str(p.get('feature') or '')
        if typ not in ('长度','宽度','高度','厚度','深度','距离','直径','半径','角度') or not feature.endswith(typ):continue
        if len(feature)<len(typ)+3 or not re.search(r'视图|端面|中心线|支架|板座|孔|槽|轴头|桥壳|加强环',feature):continue
        if not any(e.get(k) for k in ('cad_detail_finish','worksheet_evidence','worksheet_semantics','description_context_1223')):continue
        if any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','review_suggestion')):continue
        m=re.match(r'^(?:图中所标注的|图中标注的|图示|图中)?(参考|理论正确)?'+re.escape(typ)+r'(?=为|是|不得)',old)
        if not m:continue
        new=(m[1] or '')+feature.replace('圆形特征','圆形轮廓').replace('矩形特征','矩形轮廓')+old[m.end():]
        if new==old:continue
        r['description']=p['description']=new
        r.setdefault('evidence',{})['description_position_finish']={'previous':old,'reason':'前序已定位部件及尺寸类型一致，补充明确测量对象'}
        audit.append(r['id'])
    return audit


def finish_geometry(data,source,page=1):
    """Description only: associate real paired PDF arrowheads and line segments.
    No dimension inference, no OCR call, no reference input. Uncertain rows unchanged.
    """
    import numpy as np
    import fitz
    from pathlib import Path
    from vector_dim import arrow_paths
    if not source or Path(source).suffix.lower()!='.pdf':return []
    rows=data.get('items',[]);changes=[]
    pattern=re.compile(r'^(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中))?(?:图中所标注的|图中标注的|图示|图中|所标注的)?(?P<ref>参考|理论正确)?(?P<kind>距离|长度|宽度|高度|厚度|深度|基本尺寸)(?=为|是|不得|应在)')
    candidates=[r for r in rows if box(r) and pattern.match(r.get('description') or '') and not any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','review_suggestion','manual_confirmation'))]
    if not candidates:return changes
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return changes
        W,H=data.get('image_size_px',(0,0));sx=W/pg.rect.width;sy=H/pg.rect.height
        if not sx or not sy or abs(sx/sy-1)>.02:return changes
        seg,ar=arrow_paths(pg,tuple(pg.rect))
        if len(ar)<2 or not len(seg):return changes
        points=np.asarray([x for x,d,h in ar]);dirs=np.asarray([d for x,d,h in ar]);heights=np.asarray([h for x,d,h in ar]);seglo=seg.min(1);seghi=seg.max(1)
        rb={r['id']:np.array(box(r))/np.array([sx,sy,sx,sy]) for r in rows if box(r)}
        for r in candidates:
            b=rb[r['id']];old=r['description'];m=pattern.match(old);kind=r.get('parsed',{}).get('type')
            if kind!=m['kind'] or kind=='基本尺寸':continue
            # The annotation must sit beside the paired dimension line, and
            # lie between the actual arrowheads. No use of text direction alone.
            x,y=(b[:2]+b[2:])/2;w,h=b[2:]-b[:2];t=min(w,h)
            if t<1 or max(w,h)>40*t:continue
            opts=[]
            for axis in (0,1):
                cross=1-axis;mid=[x,y];u=mid[axis];v=mid[cross]
                if b[axis+2]-b[axis]<1.15*t:continue
                # A normal label is outside the dimension line, not on an arrow.
                sel=np.flatnonzero((abs(points[:,cross]-v)<2.7*t)&(abs(points[:,axis]-u)<max(16*t,150))&(abs(dirs[:,axis])>.995)&(heights>.35*t)&(heights<2.0*t))
                if len(sel)>140:continue
                for i in sel:
                    for j in sel:
                        if points[j,axis]<=points[i,axis] or np.dot(dirs[i],dirs[j])>-.995:continue
                        p,q=points[i],points[j];L=q[axis]-p[axis];c=(p[cross]+q[cross])/2;ah=(heights[i]+heights[j])/2
                        if not .8<heights[i]/heights[j]<1.25 or abs(p[cross]-q[cross])>.10*ah or L<max(t,1.0*ah):continue
                        if not p[axis]+.1*t<=u<=q[axis]-.1*t or not .48*t<abs(c-v)<2.1*t:continue
                        if b[axis]<p[axis]-.3*t or b[axis+2]>q[axis]+.3*t:continue
                        # Continuous dimension line between arrow tips; require
                        # real perpendicular extension strokes at both ends.
                        valid=(abs(seg[:,:,cross]-c).max(1)<.10*ah)&(seghi[:,axis]>p[axis])&(seglo[:,axis]<q[axis]);iv=sorted((max(a,p[axis]),min(z,q[axis])) for a,z in zip(seglo[valid,axis],seghi[valid,axis]));merged=[]
                        for a,z in iv:
                            if merged and a<=merged[-1][1]+.1*ah:merged[-1][1]=max(merged[-1][1],z)
                            else:merged.append([a,z])
                        if sum(z-a for a,z in merged)<.85*L:continue
                        def ext(end):
                            mask=(abs(seg[:,:,axis]-end).max(1)<.16*ah)&(seghi[:,cross]-seglo[:,cross]>1.1*ah)&(seglo[:,cross]<c+.6*ah)&(seghi[:,cross]>c-.6*ah)
                            return bool(mask.any())
                        if not ext(p[axis]) or not ext(q[axis]):continue
                        # Avoid pairing a label to a dimension line another
                        # annotation can more plausibly own.
                        if any(other is not r and (z:=rb.get(other['id'])) is not None and p[axis]<=(z[axis]+z[axis+2])/2<=q[axis] and abs((z[cross]+z[cross+2])/2-c)<abs(v-c)*.83 for other in rows):continue
                        score=abs(v-c)/t+.25*abs(u-(p[axis]+q[axis])/2)/max(t,L)
                        opts.append((score,axis,p,q))
            opts.sort(key=lambda x:x[0]);uniq=[]
            for o in opts:
                if not any(o[1]==q[1] and np.linalg.norm(o[2]-q[2])+np.linalg.norm(o[3]-q[3])<.35*t for q in uniq):uniq.append(o)
            if not uniq or len(uniq)>1 and uniq[1][0]-uniq[0][0]<.30:continue
            score,axis,p,q=uniq[0];direction='水平' if axis==0 else '竖直'
            new=(m['view'] or '图中')+'两尺寸界线之间的'+(m['ref'] or '')+direction+kind+old[m.end():]
            if new==old:continue
            r['description']=r['parsed']['description']=new
            r.setdefault('evidence',{})['description_h004']={'previous':old,'rule':'原PDF成对箭头、连续尺寸线及两侧尺寸界线吻合','arrow_tip_px':[[float(p[0]*sx),float(p[1]*sy)],[float(q[0]*sx),float(q[1]*sy)]],'direction':direction}
            changes.append(r['id'])
    return changes


def finish_context(data):
    """Use only explicit annotation text or the actual relative positions of
    repeated independent annotations. Do not invent the measured component.
    """
    rows=data.get('items',[]);audit=[];same=defaultdict(list)
    generic=re.compile(r'^(?:(?:图中所标注的|图中标注的|图示|图中|所标注的))?(?:参考|理论正确)?(?:距离|长度|宽度|高度|厚度|深度|角度|半径|直径|圆弧半径|圆形轮廓的直径)(?=为|是|不得|应在|：)')
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','review_suggestion','manual_confirmation'))
    def change(r,new,why,extra):
        old=r['description']
        if new==old:return
        r['description']=r['parsed']['description']=new;r.setdefault('evidence',{})['description_context_h004']={'previous':old,'rule':why,**extra};audit.append(r['id'])
    for r in rows:
        p=r.get('parsed') or {};d=r.get('description') or ''
        if not safe(r) or not box(r):continue
        axis=(r.get('evidence') or {}).get('raster_axis_finish') or {}
        part=str(axis.get('part_name') or '').strip()
        base=axis.get('dimension_baseline')
        if part and len(part)<=64 and re.fullmatch(r'[A-Za-z0-9 &/\-\u4e00-\u9fff]+',part) and isinstance(base,(list,tuple)) and len(base)==4 and all(isinstance(v,(int,float)) for v in base) and max(abs(base[0]-base[2]),abs(base[1]-base[3]))>0:
            if re.match(r'^(?:参考)?(?:轴向长度|总长度)为|^图示板件两条横向轮廓间的宽度为',d) and p.get('type') in ('长度','宽度') and part not in d:
                new=(part+d.replace('图示板件','板件',1)) if d.startswith('图示板件') else part+'的'+d
                change(r,new,'已关联的零件名称及真实尺寸线证据',{'part_name':part,'dimension_baseline':base});continue
        if not generic.match(d):continue
        # Existing vector recovery may already have recorded the paired
        # arrow tips on the exact numeric annotation. Retain the actual axis.
        ev=(r.get('evidence') or {}).get('c1240',{}).get('vector',{})
        ar=ev.get('arrows',[])
        if p.get('type') in ('距离','长度','宽度','高度','厚度') and str(ev.get('text'))==str(p.get('value')) and len(ar)==2 and all(isinstance(q,(list,tuple)) and len(q)==2 for q in ar):
            dx,dy=abs(ar[0][0]-ar[1][0]),abs(ar[0][1]-ar[1][1])
            if max(dx,dy)>0:
                label='水平' if dy<dx*.12 else '竖直' if dx<dy*.12 else '斜向'
                clean=re.sub(r'^(?:图中所标注的|图中标注的|图示|图中|所标注的)','',d)
                change(r,'沿图中'+label+'尺寸线的'+clean,'已有配对矢量箭头的方向及原文字值一致',{'arrow_tips_pdf':ar});continue
        # Explicit parenthesized engineering object is part of dimension text,
        # not a nearby view label. Preserve its exact noun and all numeric prose.
        raw=' '.join(str(x) for x in (r.get('raw_texts') or []));v=str(p.get('value') or '')
        match=re.fullmatch(r'\s*'+re.escape(v)+r'\s*(?:±\s*\d+(?:\.\d+)?\s*)?\s*[（(]([\u4e00-\u9fff]{2,14})[)）]\s*',raw) if re.fullmatch(r'\d+(?:\.\d+)?',v) else None
        if match and re.search(r'支架|板座|缓冲座|夹片|轴头|桥壳|加强环|中心线|端面|弹簧座|油管|圆盘|焊缝|孔中心',match[1]) and not re.search(r'不|未|待|检查|要求|注意',match[1]):
            name=match[1];change(r,name+'相关的'+re.sub(r'^(?:图中所标注的|图中标注的|图示|图中|所标注的)','',d),'同一尺寸原文明确写出的工程部件名称',{'raw_text':raw});continue
        key=(p.get('type'),str(p.get('value')),p.get('reference'),p.get('basic'),str(p.get('upper_deviation')),str(p.get('lower_deviation')),str(p.get('quantity')),str(p.get('fit')),str(p.get('datums')))
        # Exact duplicate meaning, not just equal numerical value.
        same[key].append(r)
    for group in same.values():
        if len(group)!=2:continue
        a,b=group;A,B=box(a),box(b);x,y=center(A);u,v=center(B);t=max(size(A),size(B));dx,dy=abs(x-u),abs(y-v)
        if dy<1.8*t and dx>5*t:labels=('左侧','右侧') if x<u else ('右侧','左侧')
        elif dx<1.8*t and dy>5*t:labels=('上方','下方') if y<v else ('下方','上方')
        else:continue
        for r,label,other in zip(group,labels,reversed(group)):
            d=r['description'];new='图中'+label+'标注的'+re.sub(r'^(?:图中所标注的|图中标注的|图示|图中|所标注的)','',d)
            if new!=d:change(r,new,'两项独立同值同类型标注的位置关系，仅表示标注位置，不推断部件左右',{'paired_bbox_px':box(other)})
    return audit


def finish_raster_geometry(data,image):
    """Conservative pixel-local dimension-line geometry for scanned drawings.
    Verify a dark continuous line, perpendicular end strokes and opposed
    arrowhead ink near both ends. Only enrich existing generic linear descriptions.
    """
    import numpy as np
    from scipy import ndimage as ndi
    rows=data.get('items',[]);out=[]
    pat=re.compile(r'^(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中))?(?:图中所标注的|图中标注的|图示|图中|所标注的)?(?P<ref>参考|理论正确)?(?P<kind>距离|长度|宽度|高度|厚度|深度)(?=为|是|不得|应在)')
    W,H=image.size;gray=image.convert('L')
    for r in rows:
        old=r.get('description') or '';m=pat.match(old);b=box(r);p=r.get('parsed') or {}
        if not m or not b or m['kind']!=p.get('type') or any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','manual_confirmation','review_suggestion')):continue
        w,h=b[2]-b[0],b[3]-b[1];t=min(w,h)
        if t<8 or t>150 or max(w,h)<1.4*t:continue
        vertical=h>w;pad=round(7*t);x0=max(0,round(b[0]-pad));y0=max(0,round(b[1]-pad));x1=min(W,round(b[2]+pad));y1=min(H,round(b[3]+pad))
        if (x1-x0)*(y1-y0)>2_500_000:continue
        ink=np.asarray(gray.crop((x0,y0,x1,y1)))<175
        if vertical:ink=ink.T;u0,v0=b[1]-y0,b[0]-x0;u1,v1=b[3]-y0,b[2]-x0
        else:u0,v0=b[0]-x0,b[1]-y0;u1,v1=b[2]-x0,b[3]-y0
        cy=(v0+v1)/2;cx=(u0+u1)/2;ht,wd=ink.shape;opts=[]
        # Thin near-horizontal (or transposed vertical) line from actual ink.
        # Close only tiny antialiasing gaps, not gaps caused by other geometry.
        k=max(2,round(t*.045));lo=max(0,round(v0-1.9*t));hi=min(ht,round(v1+1.9*t))
        for yy in range(lo,hi):
            if not (.43*t<abs(yy-cy)<1.25*t):continue
            if v0+.12*t<yy<v1-.12*t:continue
            row=ink[max(0,yy-1):yy+2].any(0);row=ndi.binary_closing(row,structure=np.ones(k,bool));dd=np.diff(np.r_[False,row,False].astype(np.int8));starts=np.where(dd==1)[0];ends=np.where(dd==-1)[0]
            for l,h2 in zip(starts,ends):
                if l<2 or h2>=wd-2 or not (l+.02*t<u0 and h2-.02*t>u1) or h2-l<1.08*(u1-u0):continue
                if row[l:h2].mean()<.94:continue
                # The line must belong to this label, not to a neighboring
                # annotation sharing the same horizontal/vertical span.
                competing=False
                for other in rows:
                    if other is r or not (ob:=box(other)):continue
                    if vertical:ou=(ob[1]+ob[3])/2-y0;ov=(ob[0]+ob[2])/2-x0
                    else:ou=(ob[0]+ob[2])/2-x0;ov=(ob[1]+ob[3])/2-y0
                    if l<ou<h2 and abs(ov-yy)<abs(cy-yy)*.85:
                        competing=True;break
                if competing:continue
                # Extension strokes cross the dimension line at endpoints.
                tol=max(2,round(t*.12));v=max(4,round(t*1.0));a=max(0,yy-v);z=min(ht,yy+v+1)
                def evidence(xx,sign):
                    # Use an uninterrupted perpendicular stroke and dense
                    # arrow-side ink close to the line (not just the cross stroke).
                    sa=max(0,xx-tol);sb=min(wd,xx+tol+1)
                    cols=ink[a:z,sa:sb]
                    if not cols.size or cols.any(1).mean()<.55:return False
                    dl=max(2,round(t*.18));dh=max(dl+2,round(t*.8));dy=max(2,round(t*.30));px=[xx+sign*dl,xx+sign*dh];xa,xb=sorted(px);xa=max(0,xa);xb=min(wd,xb+1)
                    if xb-xa<2:return False
                    top=ink[max(0,yy-dy):max(0,yy-1),xa:xb];bot=ink[yy+2:min(ht,yy+dy+1),xa:xb]
                    return bool(top.size and bot.size and (top.mean()>.07 and bot.mean()>.07))
                if not (evidence(l,1) and evidence(h2-1,-1)):continue
                opts.append((abs(yy-cy)/t+.1*abs((l+h2)/2-cx)/max(t,h2-l),yy,l,h2))
        opts.sort();uniq=[]
        for q in opts:
            if not any(abs(q[1]-z[1])<.18*t and abs(q[2]-z[2])+abs(q[3]-z[3])<.45*t for z in uniq):uniq.append(q)
        if not uniq or len(uniq)>1 and uniq[1][0]-uniq[0][0]<.30:continue
        _,yy,l,h2=uniq[0];direction='竖直' if vertical else '水平'
        ends=[[x0+yy,y0+l],[x0+yy,y0+h2-1]] if vertical else [[x0+l,y0+yy],[x0+h2-1,y0+yy]]
        new=(m['view'] or '图中')+'两尺寸界线之间的'+(m['ref'] or '')+direction+m['kind']+old[m.end():]
        r['description']=r['parsed']['description']=new;r.setdefault('evidence',{})['description_raster_h004']={'previous':old,'rule':'连续尺寸线、两端垂直笔画与两侧箭头墨迹共同满足','line_end_px':[[int(x),int(y)] for x,y in ends],'direction':direction};out.append(r['id'])
    return out


def finish_endpoint_context(data,source,page=1):
    """H007: association of a real dimension-line pair with printed datum targets.
    Descriptions only; no inference from values, filename, page or reference answers.
    The model runs before this stage so route/cost are unchanged.
    """
    import fitz
    import numpy as np
    from pathlib import Path
    from vector_dim import arrow_paths
    if not source or Path(source).suffix.lower()!='.pdf':return []
    # Match only a generic linear subject, keep the full existing value/prefix/suffix.
    pat=re.compile(r'^(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中))?(?:图中所标注的|图中标注的|图示位置的|图示|图中|所标注的|所示|标注的)?(?P<ref>参考|理论正确)?(?P<kind>距离|长度|宽度|高度|厚度|尺寸)(?=为|是|不得|应在)')
    candidates=[]
    for r in data.get('items',[]):
        p=r.get('parsed') or {};old=r.get('description') or '';m=pat.match(old)
        if not m or not (m['kind']==p.get('type') or (p.get('type')=='基本尺寸' and p.get('basic') is True and m['ref']=='理论正确' and m['kind'] in ('距离','尺寸'))) or not box(r) or r.get('errors') or any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','manual_confirmation','review_suggestion')):continue
        # Honor previous specific descriptions, including accepted model results.
        candidates.append((r,m))
    if not candidates:return []
    W,H=data.get('image_size_px',(0,0));audit=[]
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation or not W or not H:return []
        sx=W/pg.rect.width;sy=H/pg.rect.height
        if abs(sx/sy-1)>.02:return []
        _,ar=arrow_paths(pg,list(pg.rect));paths=pg.get_drawings()
        if not 2<=len(ar)<=900 or len(paths)>15000:return []
        # Separate thin dimension strokes from solid contour strokes. Detection
        # remains valid when there is no strong contour, but does not name it.
        lines=[[],[]];strong=[[],[]];edges=[];rects=[];tris=[]
        for path in paths:
            width=path.get('width') or 0
            if path.get('type')=='s' and path.get('color') and max(path['color'])<.8:
                for it in path['items']:
                    if it[0]=='re' and .6<it[1].width/max(.01,it[1].height)<1.6:rects.append(tuple(it[1]))
                    if it[0]=='qu':
                        quad=it[1];r=quad.rect
                        # CAD exporters may encode an axis-aligned, closed
                        # square datum frame as a quadrilateral, not 're'.
                        if .6<r.width/max(.01,r.height)<1.6 and getattr(quad,'is_rectangular',False) and all(min(abs(p.x-r.x0),abs(p.x-r.x1))<.06 and min(abs(p.y-r.y0),abs(p.y-r.y1))<.06 for p in (quad.ul,quad.ur,quad.ll,quad.lr)):
                            rects.append(tuple(r))
                    if it[0]!='l':continue
                    u,v=np.array(it[1]),np.array(it[2]);dx,dy=abs(u-v);k=0 if dx>dy else 1
                    if width>.65 and max(dx,dy)>.7:edges.append((u,v))
                    if max(dx,dy)<.7 or min(dx,dy)>.07:continue
                    rec=(min(u[k],v[k]),max(u[k],v[k]),(u[1-k]+v[1-k])/2)
                    if width<=.65:lines[k].append(rec)
                    else:strong[k].append(rec)
            elif path.get('type') in ('f','fs') and path.get('fill') and max(path['fill'])<.4:
                pts=[[*it[1],*it[2]] for it in path['items'] if it[0]=='l']
                if len(pts)!=3:continue
                v=np.unique(np.array(pts).reshape(-1,2),axis=0)
                if len(v)!=3:continue
                # Datum triangle: axis-parallel base and comparatively broad
                # shape, unlike long narrow dimension arrowheads.
                for k in (0,1):
                    for i in range(3):
                        a=v[i];b,c=v[[j for j in range(3) if j!=i]]
                        height=abs(a[k]-(b[k]+c[k])/2);breadth=abs(b[1-k]-c[1-k])
                        if 1.8<height<30 and .85<breadth/height<1.65 and abs(b[k]-c[k])<.08*height and abs(a[1-k]-(b[1-k]+c[1-k])/2)<.10*height:
                            tris.append((k,(b+c)/2,a,height))
        def coverage(ls,at,lo,hi,eps,max_gap=None):
            lo,hi=sorted((lo,hi))
            if hi-lo<=eps:return 1.
            spans=sorted((max(lo,l),min(hi,r)) for l,r,c in ls if abs(c-at)<=eps and r>lo and l<hi)
            if not spans:return 0.
            merged=[]
            for l,r in spans:
                if merged and l<=merged[-1][1]+eps:merged[-1][1]=max(r,merged[-1][1])
                else:merged.append([l,r])
            if max_gap is not None and max([merged[0][0]-lo,hi-merged[-1][1]]+[z[0]-a[1] for a,z in zip(merged,merged[1:])])>max_gap:return 0.
            return sum(r-l for l,r in merged)/(hi-lo)
        # Index solid contour segment endpoints for bounded local neighbour tests.
        edge_nodes=defaultdict(list)
        for e,f in edges:
            for q,w in ((e,f),(f,e)):
                edge_nodes[(math.floor(q[0]),math.floor(q[1]))].append((q,w))
        words=pg.get_text('words');datums=[]
        for k,base,apex,h in tris:
            cross=1-k
            for b in rects:
                # A single printed letter inside a closed rectangular datum box.
                names=[t[4] for t in words if re.fullmatch(r'[A-Z]',t[4]) and b[0]-.1*h<(t[0]+t[2])/2<b[2]+.1*h and b[1]-.1*h<(t[1]+t[3])/2<b[3]+.1*h]
                if len(names)!=1 or not .9*h<b[k+2]-b[k]<4.5*h or not .9*h<b[cross+2]-b[cross]<4.5*h:continue
                if not b[cross]+.1*h<apex[cross]<b[cross+2]-.1*h:continue
                direction=1 if apex[k]>base[k] else -1
                edge=b[k] if direction==1 else b[k+2]
                if direction*(edge-apex[k])<-.08*h or abs(edge-apex[k])>12*h:continue
                if coverage(lines[k],apex[cross],apex[k],edge,.07*h)<.91:continue
                datums.append((k,float(base[k]),float(base[cross]),names[0],list(b)))
        boxes={r['id']:np.array(box(r))/np.array([sx,sy,sx,sy]) for r in data.get('items',[]) if box(r)}
        for row,m in candidates:
            b=boxes[row['id']];mid=(b[:2]+b[2:])/2;t=min(b[2:]-b[:2])
            if not 3<t<80:continue
            opts=[]
            for k in (0,1):
                c=1-k
                if b[k+2]-b[k]<1.25*t:continue
                # Both arrows must be on a common dimension line within the
                # printed label height (external or inline text layouts).
                near=[(a,v,h) for a,v,h in ar if abs(v[k])>.998 and abs(a[c]-mid[c])<1.2*t and abs(a[k]-mid[k])<24*t and .28*t<h<1.5*t]
                for a,v,h in near:
                    for q,w,j in near:
                        lo,hi=float(a[k]),float(q[k]);at=float((a[c]+q[c])/2);eps=max(.07*h,.12)
                        if not .18*t<hi-lo<30*t or abs(a[c]-q[c])>eps or abs(v[k]+w[k])>.015 or not .85<h/j<1.18:continue
                        # No intermediate arrow on the same line. Avoid a
                        # fabricated long span across adjacent dimension pairs.
                        if any(lo+.12*h<u[k]<hi-.12*h and abs(u[c]-at)<eps for u,_,_ in near):continue
                        # Both true perpendicular extension lines cross the
                        # dimension tips, at least half an arrow-length.
                        def ext(u):
                            return any(abs(s-u)<eps and l-.7*h<at<r+.7*h and r-l>1.2*h for l,r,s in lines[c])
                        if not ext(lo) or not ext(hi):continue
                        # Outside label: verify actual continuous line from
                        # print edge to nearest arrow base/tip, then between tips
                        # excluding the filled arrow triangles.
                        inside=b[k]<hi and b[k+2]>lo
                        if inside:
                            if not (lo-.25*t<b[k] and b[k+2]<hi+.25*t and abs(mid[c]-at)<1.1*t):continue
                            if any(coverage(lines[k],at,L,R,eps)<.78 for L,R in [(lo+h,min(hi,b[k])),(max(lo,b[k+2]),hi-h)] if R>L+eps):continue
                            if hi-lo<max(1.15*(b[k+2]-b[k]),2*h):continue
                            gap=0
                        else:
                            # The outside dimension line must lie on the
                            # same text baseline, not just pass nearby.
                            if abs(mid[c]-at)>.18*t:continue
                            before=b[k+2]<=lo
                            edge=b[k+2] if before else b[k]
                            end=lo if before else hi
                            direction=-1 if before else 1
                            if (v if before else w)[k]*direction<0:near_tip=end+direction*h
                            else:near_tip=end
                            # actual line begins/ends very near the label edge
                            gap=abs(edge-near_tip)
                            if gap>8*t or coverage(lines[k],at,edge+(-direction)*min(.4*t,gap),near_tip,eps)<.86:continue
                            if coverage(lines[k],at,lo+(h if v[k]<0 else 0),hi-(j if w[k]>0 else 0),eps)<.85:continue
                        # No competing annotation along the textbox-to-arrow span.
                        U=min(b[k],lo);V=max(b[k+2],hi)
                        if any(other!=row['id'] and U<(bb[k]+bb[k+2])/2<V and abs((bb[c]+bb[c+2])/2-at)<.24*t and bb[k+2]-bb[k]>t for other,bb in boxes.items()):continue
                        opts.append((abs(mid[c]-at)/t+.06*gap/t,k,lo,hi,at,h))
            opts.sort();uniq=[]
            for o in opts:
                if not any(o[1]==q[1] and max(abs(o[i]-q[i]) for i in (2,3,4))<.15*t for q in uniq):uniq.append(o)
            if not uniq or len(uniq)>1 and uniq[1][0]-uniq[0][0]<.22:continue
            _,k,lo,hi,at,h=uniq[0];c=1-k;eps=max(.07*h,.12)
            found=[]
            for u in (lo,hi):
                candidates_d=[(name,bx,X,Y) for axis,X,Y,name,bx in datums if axis==k and abs(X-u)<eps and abs(Y-at)>1.1*h and coverage(lines[c]+strong[c],u,Y,at,eps,max_gap=.66*h)>.66]
                labels={x[0] for x in candidates_d};found.append(candidates_d[0] if len(labels)==1 else None)
            direction='水平' if k==0 else '竖直'
            # A datum label is associated with an extension line, not assumed
            # to represent an end face or slot. Two different actual datum
            # labels give a stronger two-ended relation.
            # A real thick contour edge and its non-collinear joined edge
            # must connect by the extension line to the arrow. If there are
            # multiple possible vertices, only report the contour boundary
            # (not the particular vertex, a slot or an imagined end face).
            turns=[]
            for u in (lo,hi):
                hits=[]
                for a,z in edges:
                    if max(abs(a[k]-u),abs(z[k]-u))>eps or abs(a[c]-z[c])<.75*h:continue
                    for v in (a,z):
                        if abs(v[c]-at)<1.1*h or abs(v[c]-at)>25*h:continue
                        if coverage(lines[c]+strong[c],u,v[c],at,eps,max_gap=.65*h)<.85:continue
                        x,y=map(math.floor,v);rad=math.ceil(eps)
                        if any(np.linalg.norm(v-q)<eps and abs(w[k]-q[k])>.45*h for X in range(x-rad,x+rad+1) for Y in range(y-rad,y+rad+1) for q,w in edge_nodes.get((X,Y),())):
                            hits.append([float(v[0]*sx),float(v[1]*sy)])
                turns.append(hits)
            if all(found) and found[0][0]!=found[1][0]:
                subject=f'基准{found[0][0]}与{found[1][0]}对应界线间的'
            elif sum(x is not None for x in found)==1:
                i=0 if found[0] else 1;a=found[i]
                other='轮廓转折边' if turns[1-i] else '另一尺寸界线'
                subject=f'基准{a[0]}对应界线至{other}的'
            elif all(turns):
                subject='两处轮廓转折边之间的'
            else:
                subject='两尺寸界线之间的'
            old=row['description'];new=(m['view'] or '图中')+subject+(m['ref'] or '')+direction+m['kind']+old[m.end():]
            if new==old:continue
            row['description']=row['parsed']['description']=new
            row.setdefault('evidence',{})['description_h007']={'previous':old,'rule':'独立配对箭头、文字连接线、双尺寸界线；基准仅在闭合字母框和填充三角及连线均确认时关联','arrow_tips_px':[[lo*sx,at*sy],[hi*sx,at*sy]] if k==0 else [[at*sx,lo*sy],[at*sx,hi*sy]],'contour_turns_px':turns,'datum_labels':[x[0] if x else None for x in found],'datum_box_px':[[v*(sx if i%2==0 else sy) for i,v in enumerate(x[1])] if x else None for x in found]}
            audit.append(row['id'])
    return audit

def finish_intrinsic(data):
    """Use the intrinsic measured element stated by a confirmed GDT type.
    Never infer the physical part, the datum, or a direction from proximity.
    Preserve all tolerance and datum wording and more specific prior subjects.
    """
    audit=[]
    objects={'平面度':'所指表面','面轮廓度':'所指表面','线轮廓度':'所指线轮廓','圆度':'所指圆形轮廓','圆柱度':'所指圆柱面'}
    generic=r'(?:所指被测要素|图示被测要素|所指被测轮廓|图示轮廓|图中轮廓|所指轮廓|被测要素|轮廓)'
    view=r'(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中)?)'
    for r in data.get('items',[]):
        p=r.get('parsed') or {};typ=p.get('type');old=r.get('description') or ''
        if typ not in objects or not box(r) or r.get('errors') or p.get('value') is None or any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','manual_confirmation','review_suggestion')):continue
        if not re.search(re.escape(typ)+r'公差',old):continue
        m=re.match('^'+view+generic+r'(?=的|相对于|为)',old)
        if m:new=m['view']+objects[typ]+old[m.end():]
        elif re.fullmatch(re.escape(typ)+r'公差为[^。]+。',old):new=objects[typ]+'的'+old
        else:continue
        if old==new:continue
        r['description']=p['description']=new
        r.setdefault('evidence',{})['description_intrinsic_h010']={'previous':old,'rule':'已识别形位公差类型本身限定被测要素，不推断具体零件或方向','type':typ}
        audit.append(r['id'])
    return audit
