# -*- coding: utf-8 -*-
"""Last-stage, local-evidence-only engineering wording and type normalization.

Never uses drawing names, inspection numbers, or reference answers. Does not
create, remove, or relocate a dimension. No OCR/model calls or image rendering.
"""
import re
import math
from decimal import Decimal, InvalidOperation

LINEAR = {'长度','宽度','高度','厚度','深度','距离','基本尺寸','尺寸'}
# Labels must be part of the same physical annotation, not simply somewhere
# on the drawing. The named dimension itself determines the type.
WORDS = [
    (r'中心距|中心间距|孔距|定位距离|轴向距离|径向距离|间距|偏移量|偏心距|CENTER\s*DISTANCE|PITCH|OFFSET', '距离'),
    (r'壁厚|板厚|料厚|厚度|THICKNESS|WALL\s*THICKNESS', '厚度'),
    (r'孔深|槽深|深度|DEPTH|DEEP', '深度'),
    (r'高度|总高|定位高|HEIGHT', '高度'),
    (r'槽宽|宽度|总宽|WIDTH', '宽度'),
    (r'总长|长度|轴向长|伸出长|LENGTH', '长度'),
]
PARTS = r'(?:油管线束支架|制动油管支架|减震器支架|制动钳支架|弹簧板座|弹簧座|缓冲座|油管夹片|U型油管支架|线束支架|加强环|夹片|焊接螺柱|轴头|桥壳|衬套|圆盘|凸台|台阶|圆柱段|通孔|盲孔|沉孔|圆孔|矩形槽|键槽|槽|孔|端面|中心线|轴线|壁|板)'
GENERIC = re.compile(r'^(?P<view>(?:上组|下组)?(?:[A-Z](?:-[A-Z])?(?:向视图|剖视图|局部放大图)|主视图|俯视图|端视图|侧视图|上方视图|下方视图)中)?(?:图中所标注的|图中标注的|图中所示的|图示的|图中|图示|所标注的|标注的|所指的)?(?P<subject>理论正确(?:尺寸|距离|长度|宽度|高度|厚度|深度|角度|半径|直径)|参考(?:尺寸|距离|长度|宽度|高度|厚度|深度|角度|半径|直径)|水平方向的距离|竖直方向的距离|水平距离|竖直距离|尺寸|长度|宽度|高度|厚度|深度|距离|角度|半径|直径|圆形轮廓的直径|圆弧半径)(?=为|是|不得|应在|，)')
VIEW = re.compile(r'^(?:SECTION\s*([A-Z](?:\s*[-–]\s*[A-Z])?)|DETAIL\s*([A-Z])|VIEW\s*([A-Z])|([A-Z](?:\s*[-–]\s*[A-Z])?)\s*剖视图|([A-Z])\s*(?:向视图|向)|(?:局部放大图|局部图)\s*([A-Z]))(?:\s*\(?\d+\s*:\s*\d+\)?)?$', re.I)
def _box(x):
    b=x.get('bbox_px')
    return b if isinstance(b,(list,tuple)) and len(b)==4 and b[2]>b[0] and b[3]>b[1] else None
def _center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def _overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
def _norm(s):return re.sub(r'\s+','',str(s or '')).upper()
def _mentions(t,v):
    return bool(v and re.fullmatch(r'\d+(?:\.\d+)?',v) and re.search(r'(?<![\d.])'+re.escape(v)+r'(?![\d.])',t))
def _meaning(s):
    # Explicit type words must not be negated or used as a table heading.
    if not s or re.search(r'未|不明|待确认|待核|可能|疑似|NOT\s+|UNKNOWN',s,re.I):return None
    kinds={typ for words,typ in WORDS if re.search(words,s,re.I)}
    return next(iter(kinds)) if len(kinds)==1 else None
def _view(t):
    m=VIEW.fullmatch(t.strip())
    if not m:return None
    i=next(i for i,x in enumerate(m.groups()) if x is not None)
    return re.sub(r'\s+','',m.groups()[i]).replace('–','-').upper()+('剖视图','局部放大图','向视图','剖视图','向视图','局部放大图')[i]
def _quality(l):
    c=l.get('confidence')
    if c is None:return True # PDF native line, no OCR score
    try:return float(c)>=.88
    except (ValueError,TypeError):return False

def finish(data,lines=()):
    rows=data.get('items',[]); audit=[]
    obs=[]; seen=set()
    for l in lines:
        b=_box(l);t=str(l.get('text') or '').strip()
        if not b or not t or not _quality(l):continue
        key=(_norm(t),tuple(round(v/4) for v in b))
        if key in seen:continue
        seen.add(key);obs.append((t,b))
    views=[(_view(t),b) for t,b in obs if _view(t)]
    # Collapse PDF/OCR copies of the same view title.
    uniq=[]
    for n,b in views:
        if not any(n==m and _overlap(b,q)>.45 for m,q in uniq):uniq.append((n,b))
    # Anchors are pre-existing view-specific descriptions, not newly edited
    # rows, so contextual propagation cannot cascade across views.
    anchors=[]
    for r in rows:
        m=re.match(r'^((?:上组|下组)?[A-Z](?:-[A-Z])?(?:向视图|剖视图|局部放大图))中',r.get('description') or '')
        if m and _box(r):anchors.append((m[1],_box(r)))
    for row in rows:
        p=row.get('parsed') or {}; typ=p.get('type'); old=row.get('description') or p.get('description') or ''
        if not old or any(row.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','manual_confirmation','review_suggestion')):continue
        b=_box(row); v=str(p.get('value') or '').strip('()（）°'); g=GENERIC.match(old)
        feature=str(p.get('feature') or '').strip(); desc=old;why=[]; newtype=typ
        # Physical type is independent of basic/reference flags. Only an
        # explicit name from a previous geometry pass or same located label
        # can replace a generic class. Never infer length/width by orientation.
        local=[]
        if b:
            for t,q in obs:
                if _overlap(b,q)<.55 or not _mentions(t,v):continue
                if re.search(r'[\u4e00-\u9fff]|[A-Za-z]{3,}',t) and not re.search(r'备注|工作单元表|图号|序号|工艺|TABLE|NOTE',t,re.I):local.append(t)
        known=_meaning(feature)
        # A final specific description has priority over a stale early feature.
        # Only a generic row or the same explicit named feature may change type.
        relative_endpoints=bool(re.search(r'(?:至|距|到).{0,24}(?:中心线|轴线|基准面|基准线|端面|孔中心)',old))
        type_allowed=bool(g or (feature and feature in old)) and not relative_endpoints
        # A later description must not override an earlier measurement
        # relation whose endpoints were already identified. Also supports
        # reprocessing prior results carrying the evidence of that change.
        prior=(row.get('evidence') or {}).get('semantic_final') or {}
        restore_distance=(typ=='高度' and relative_endpoints and prior.get('previous_type')=='距离' and '距离' in str(prior.get('previous_description') or ''))
        observed={_meaning(t) for t in local}-{None}
        if type_allowed and typ in ('距离','基本尺寸','尺寸') and known and (not observed or observed=={known}):
            # A recognized feature explicitly names the measurement. Preserve
            # any more specific contextual description and all numeric fields.
            newtype=known
        elif type_allowed and typ in ('距离','基本尺寸','尺寸') and len(observed)==1 and not known:
            newtype=next(iter(observed))
        if restore_distance:
            newtype='距离';desc=prior['previous_description']
            why.append('已确认测量界线优先于旧高度名称')
        if newtype!=typ:
            why.append('尺寸名称的直接文字或已确认几何特征')
            if g:
                s=g['subject']; rep=('理论正确' if p.get('basic') else '参考' if p.get('reference') else '')+newtype
                desc=desc[:g.start('subject')]+rep+desc[g.end('subject'):]
            elif typ=='距离' and feature and newtype=='高度' and '中心线' in old:
                # Preserve the already identified measurement endpoints.
                desc=desc.replace('的距离为','的高度为',1)
        # Natural context from the same located dimension label. Require a
        # unique named part; a second nearby annotation cannot qualify.
        g=GENERIC.match(desc)
        if g:
            labels=set()
            for t in local:
                # An explicit label with ':' immediately before the value,
                # or a dimension name attached to a named part.
                for m in re.finditer(PARTS,t):
                    tail=t[m.end():]
                    if re.match(r'\s*(?:总成)?(?:的)?(?:中心距|定位距离|距离|高度|厚度|宽度|长度|深度|角度|直径|半径)?\s*[:：]\s*'+re.escape(v)+r'(?![\d.])',tail):
                        labels.add(m[0])
                    elif re.match(r'\s*(?:的)?(?:中心距|定位距离|高度|厚度|宽度|长度|深度|角度|直径|半径)\s*'+re.escape(v)+r'(?![\d.])',tail):
                        labels.add(m[0])
            if len(labels)==1:
                name=next(iter(labels)); subject=g['subject']
                if name not in desc:
                    desc=(g['view'] or '')+name+'的'+subject+desc[g.end():]
                    why.append('与尺寸框重合的原图部件标签')
            elif feature and re.search(PARTS,feature) and not re.search(r'疑似|待核|待确认',feature):
                # Earlier geometry parser already linked a concrete feature.
                # Do not duplicate a view name or dimension noun.
                s=feature.rstrip('的')
                if not re.search(r'(?:尺寸|距离|中心距|长度|宽度|高度|厚度|深度|角度|半径|直径)$',s):
                    s+='的'+g['subject']
                if (p.get('basic') and '理论正确' not in s) or (p.get('reference') and '参考' not in s):
                    s=('理论正确' if p.get('basic') else '参考')+s
                desc=(g['view'] or '')+s+desc[g.end():] if not re.search(r'视图|放大图',s) else s+desc[g.end():]
                why.append('沿用已有定位几何特征')
        # Compact explicitly labelled view: a title below the annotation
        # with no competing title and at least two nearby dimension marks.
        # Do not attach an arbitrary nearest section identifier.
        g=GENERIC.match(desc)
        if g and not g['view'] and b and uniq and not re.search(r'视图|放大图',desc):
            x,y=_center(b); h=min(b[2]-b[0],b[3]-b[1])
            choices=[]
            for n,q in uniq:
                tx,ty=_center(q);s=max(h,min(q[2]-q[0],q[3]-q[1]))
                dx=abs(x-tx);dy=ty-y
                if 1.0*s<dy<7*s and dx<4*s:
                    choices.append((math.hypot(dx,dy),n,s,q))
            choices.sort()
            if len(choices)==1:
                _,n,s,q=choices[0];tx,ty=_center(q)
                nearby=[r for r in rows if _box(r) and abs(_center(_box(r))[0]-tx)<4*s and s<ty-_center(_box(r))[1]<7*s]
                if len(nearby)>=2 and not any(m!=n and math.dist(_center(k),(x,y))<12*s for m,k in uniq):
                    desc=n+'中'+desc[g.start('subject'):]
                    why.append('独立视图标题及同视图邻近标注')
        # Reuse existing line/contour evidence from the actual recognition
        # pipeline instead of a second expensive whole-page geometry scan.
        g=GENERIC.match(desc)
        e=(row.get('evidence') or {}).get('linear_semantics_s3') or {}
        if g and newtype==e.get('after'):
            name=None
            if e.get('method')=='perpendicular_between_verified_diameter_callouts' and newtype=='长度':
                name='图示直径标注之间的轴向长度'
            elif e.get('method')=='paired_pdf_arrows_and_parallel_contours':
                if newtype=='厚度':name='两侧平行轮廓间的厚度'
                elif newtype=='宽度':name='两侧平行轮廓间的宽度'
                elif newtype=='高度':name='两侧平行轮廓间的高度'
            if name:
                if p.get('basic'):name='理论正确'+name
                if p.get('reference'):name='参考'+name
                desc=(g['view'] or '')+name+desc[g.end():]
                why.append('尺寸箭头及相邻直径/平行轮廓证据')
        # A tight, isolated cluster of two independently assigned view
        # anchors can supply the view name for a generic annotation.
        g=GENERIC.match(desc)
        if g and not g['view'] and b and len(anchors)>=2:
            c=_center(b);h=min(b[2]-b[0],b[3]-b[1])
            close=sorted((math.dist(c,_center(q)),n) for n,q in anchors)
            if len(close)>=2 and close[0][1]==close[1][1] and close[1][0]<5*h:
                other=min((d for d,n in close if n!=close[0][1]),default=1e12)
                if other>max(2.2*close[1][0],9*h):
                    desc=close[0][1]+'中'+desc[g.start('subject'):]
                    why.append('两个独立同视图定位证据，邻近且无竞争视图')
        # A diameter describes a circular dimension, and an R dimension a
        # circular arc. No blind-hole, shaft or fillet hypothesis is added
        # unless already proven by the source evidence.
        g=GENERIC.match(desc)
        if g:
            subject=g['subject'];prefix=g['view'] or ''
            rep=None
            if newtype=='直径' and subject in ('直径','参考直径','理论正确直径'):
                rep='所指圆形轮廓的'+subject
            elif newtype=='半径' and subject in ('半径','参考半径','理论正确半径'):
                rep='所指圆弧的'+subject
            if rep:
                desc=prefix+rep+desc[g.end():]
                why.append('按明确直径/半径符号说明实际测量对象，不推断孔或轴')
        # Reuse actual dimension-line geometry, not character orientation.
        g=GENERIC.match(desc)
        if g and newtype=='距离' and g['subject'] in ('距离','参考距离','理论正确距离'):
            ev=row.get('evidence') or {}
            geom=(ev.get('worksheet_evidence') or {}).get('geometry') or (ev.get('industrial_fragment') or {}).get('geometry') or {}
            orientation=geom.get('orientation')
            arrows=geom.get('arrow_centers') or []
            if orientation in ('horizontal','vertical') and len(arrows)>=2:
                direction='水平' if orientation=='horizontal' else '竖直'
                subject=g['subject'].replace('距离',direction+'距离')
                desc=(g['view'] or '')+'两条尺寸界线之间的'+subject+desc[g.end():]
                why.append('原尺寸线双箭头的真实方向')
        # Explicit model association belongs to the description, not a new
        # dimension. Never infer the applicable model from the filename.
        condition=p.get('model_condition')
        if p.get('reference') and condition and str(condition) not in desc:
            desc=desc.rstrip('。')+'，适用型号'+str(condition)+'。'
            why.append('保留已识别的型号条件')
        # Improve literal wording without changing the engineering object.
        # Never turn a circular outline into a hole without evidence.
        desc=desc.replace('矩形特征','矩形轮廓').replace('单个圆形特征','圆形轮廓').replace('圆形特征','圆形轮廓').replace('的的','的')
        # Preserve explicitly recognized quantity in prose; applies equally
        # to late recovered dimensions. Avoid compound holes/GDT quantities.
        q=p.get('quantity')
        if type(q) is int and q>1 and newtype in LINEAR|{'角度','半径','直径','倒角'} and not re.search(r'\d+\s*(?:处|个|孔|组|×|x)|[两二三四五六七八九十]+(?:处|个|孔|组)|共\s*\d+|两段|上下两|左右两|均为',desc):
            desc=f'{q}处同类标注，'+desc
            why.append('补全已识别的标注数量')
        # Symmetric tolerances are more readable as ±, but do not touch
        # asymmetric deviations, range limits, or degree-minute units.
        up,lo=p.get('upper_deviation'),p.get('lower_deviation')
        if up is not None and lo is not None:
            u,l=str(up),str(lo)
            def valnum(z):
                m=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)([°′\']?)',z.strip())
                return (Decimal(m[1]),m[2]) if m else (None,None)
            try:
                a,au=valnum(u);c,cu=valnum(l)
                if a is not None and c is not None and a>0 and a==-c and au==cu:
                    num=re.escape(u);neg=re.escape(l)
                    # Only replace the exact deviations already in the prose,
                    # not a tolerance belonging to another compound feature.
                    pat=r'上偏差为?\s*'+num+r'(?:\s*mm|°|′)?[，、；,]\s*下偏差为?\s*'+neg+r'(?:\s*mm|°|′)?(?=[。；，,]|$)'
                    suffix='' if au else ('°' if newtype=='角度' else ' mm' if p.get('unit') in ('mm',None,'') else ' '+str(p['unit']))
                    desc,n=re.subn(pat,'公差为±'+u.lstrip('+')+suffix,desc,count=1)
                    if n:why.append('对称上下偏差按原标注统一表达')
            except (InvalidOperation,ValueError,TypeError):pass
        if desc!=old or newtype!=typ:
            row['description']=p['description']=desc;p['type']=newtype
            row.setdefault('evidence',{})['semantic_final']={'previous_type':typ,'previous_description':old,'reasons':why or ['术语自然化']}
            audit.append({'id':row.get('id'),'old_type':typ,'new_type':newtype,'reasons':why or ['术语自然化']})
    return audit


def reconcile_local_annotations(data, lines=(), image=None, *, recognizer=None, source=None, page=1):
    """H033: reconcile incomplete/conflicting readings at the same ink.
    No drawing names, reference files, inspection-number rules or fixed values.
    Runs before final numbering. Never collapse separate physical callouts.
    """
    from copy import deepcopy
    rows=data.get('items',[]); audit=[]
    scalar=r'\d+(?:\.\d+)?'
    linear={'距离','长度','宽度','高度','厚度','深度','尺寸','待确认'}
    def safe(r):
        return not any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override','manual_confirmation','review_suggestion'))
    def simple(r):
        p=r.get('parsed') or {}
        return (safe(r) and p.get('type') in linear and re.fullmatch(scalar,str(p.get('value','')))
                and p.get('quantity') in (None,1,'1') and not any(p.get(k) for k in ('fit','datums','modifiers','reference','basic','limit_mode','through','components'))
                and all(p.get(k) is None for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit')))
    def union(a,b):return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    def conf(l):
        try:return float(l.get('confidence') or 0)
        except (TypeError,ValueError):return 0
    def valueeq(a,b):
        try:return Decimal(str(a))==Decimal(str(b))
        except (InvalidOperation,ValueError):return False
    def assign(r, p, desc, b, raw, proof):
        before=deepcopy(r.get('parsed',{}))
        p.update(description=desc,status='review')
        r.update(parsed=p,description=desc,bbox_px=b,raw_texts=[raw],needs_human_review=True)
        r.setdefault('evidence',{})['local_annotation_h033']={'before':before,**proof}
        audit.append({'id':r.get('id'),'before':before.get('value'),'after':p.get('value'),**proof})
    obs=[(str(l.get('text','')).strip(),_box(l),conf(l)) for l in lines if _box(l)]
    prefixes=[(t,b) for t,b,c in obs if c>=.90 and re.fullmatch(r'R[azqt]',t,re.I)]
    nums=[(t,b) for t,b,c in obs if c>=.95 and re.fullmatch(scalar,t)]
    # Explicit prefix, tightly aligned to the lone number. Require a unique
    # owner of both fragments. This beats ambiguous inferred linear geometry.
    proposals=[]
    for r in rows:
        if not simple(r) or not _box(r):continue
        p=r['parsed'];b=_box(r);v=str(p['value']);candidates=[]
        for t,nb in nums:
            if not valueeq(v,t) or _overlap(b,nb)<.75:continue
            for pref,pb in prefixes:
                for rot in (0,1,-1):
                    def tr(q):
                        x,y,X,Y=q
                        return q if rot==0 else [y,-X,Y,-x] if rot==1 else [-Y,x,-y,X]
                    a,n=tr(pb),tr(nb);h=n[3]-n[1]
                    if not (.65*h<=a[3]-a[1]<=1.5*h and -.1*h<=n[0]-a[2]<=1.2*h and abs(a[3]-n[3])<=.3*h and a[2]-a[0]>=.75*h):continue
                    # Competing scalar or explicit roughness row at the same
                    # physical annotation: leave to the established fusion.
                    full=union(pb,nb)
                    if any(o is not r and _box(o) and _overlap(full,_box(o))>.55 for o in rows):continue
                    candidates.append((pref[0].upper()+pref[1].lower(),full,nb,pb))
        if candidates:
            a=candidates[0]
            if all(x[0]==a[0] and _overlap(x[1],a[1])>.8 for x in candidates):
                proposals.append((r,a))
    for r,(prefix,b,nb,pb) in proposals:
        if sum(_overlap(b,q[1])>.5 for _,q in proposals)!=1:continue
        p=deepcopy(r['parsed']);v=str(p['value'])
        p.pop('geometry_evidence',None)
        p.update(type='表面粗糙度',value=prefix+' '+v,unit='μm',context='roughness',display_value=prefix+' '+v,feature=None,raw_text=prefix+' '+v,normalized_text=prefix+' '+v)
        assign(r,p,f'图示所指表面的粗糙度参数为{prefix} {v} μm。',b,prefix+' '+v,
               {'rule':'独立高置信粗糙度前缀与数字同基线相邻','prefix_bbox':pb,'numeral_bbox':nb})
    # Only suppress an actual parenthesized general legend when the same
    # parameter is independently annotated outside the legend. Different
    # surfaces with equal Ra/Rz are not duplicates by value alone.
    if image is not None:
        import number_finish as nf
        def legend_pair(b):
            """Physical bracket enclosure of symbol plus text (not merely text).
            Local component arcs; permits several adjacent legend marks."""
            import numpy as np
            from scipy import ndimage as ndi
            x,y,X,Y=b;h=min(X-x,Y-y)
            if not 8<h or Y-y>1.3*(X-x):return False
            l=max(0,int(x-12*h));t=max(0,int(y-3*h));R=min(image.width,math.ceil(X+12*h));B=min(image.height,math.ceil(Y+4*h))
            a=np.asarray(image.crop((l,t,R,B)).convert('L'))<150
            lab,n=ndi.label(a,np.ones((3,3),bool));left=[];right=[]
            for i,sl in enumerate(ndi.find_objects(lab),1):
                if sl is None:continue
                ys,xs=sl;hh=ys.stop-ys.start;w=xs.stop-xs.start
                if not (1.65*h<hh<5.5*h and .045<w/hh<.48 and abs((ys.start+ys.stop)/2+t-(y+Y)/2)<1.65*h):continue
                c=lab[sl]==i
                thirds=[np.where(c[int(hh*u):max(int(hh*u)+1,int(hh*v))])[1] for u,v in ((0,.24),(.37,.63),(.76,1))]
                if any(len(q)==0 for q in thirds):continue
                a0,m,a1=[float(q.mean()) for q in thirds];delta=(a0+a1)/2-m
                if xs.stop+l<x and delta>.16*w:left.append((xs.stop+l,ys.start+t,hh))
                if xs.start+l>X and delta<-.16*w:right.append((xs.start+l,ys.start+t,hh))
            return any(.75<h1/h2<1.33 and abs(y1-y2)<.35*h1 and rx-lx<22*h
                       for lx,y1,h1 in left for rx,y2,h2 in right)
        rough=[r for r in rows if r.get('parsed',{}).get('type')=='表面粗糙度' and _box(r)]
        remove=set()
        def norm_rough(s):return re.sub(r'\s+','',str(s)).lower()
        for r in rough:
            if not safe(r) or r.get('source_number') is not None:continue
            b=_box(r);v=r['parsed']['value'];h=min(b[2]-b[0],b[3]-b[1])
            other=[o for o in rough if o is not r and norm_rough(o['parsed']['value'])==norm_rough(v) and math.dist(_center(b),_center(_box(o)))>5*h]
            if not other:continue
            angles=(90,270) if b[3]-b[1]>1.3*(b[2]-b[0]) else (0,180)
            if not (legend_pair(b) or any(nf._parenthesis_pair(image,b,a) for a in angles)):continue
            # The independently annotated counterpart must not itself be a
            # parenthesized legend. Do not remove if ownership is ambiguous.
            direct=[o for o in other if not legend_pair(_box(o)) and not any(nf._parenthesis_pair(image,_box(o),a) for a in ((90,270) if _box(o)[3]-_box(o)[1]>1.3*(_box(o)[2]-_box(o)[0]) else (0,180)))]
            if len(direct)!=1:continue
            remove.add(id(r));audit.append({'id':r.get('id'),'rule':'原图括号汇总粗糙度与独立标注重复','retained_id':direct[0].get('id'),'value':v})
        rows[:]=[r for r in rows if id(r) not in remove]
    # Four physical, aligned rows in a metric/inch limit block. The two
    # independently printed unit pairs must agree at their printed precision.
    # A truncated OCR read is not manufactured: a complete alternative is required.
    observations=[]
    for line in lines:
        for l in [line,*line.get('ocr_alternatives',[])]:
            b=_box(l);t=_norm(l.get('text'))
            m=re.fullmatch(r'(\d+\.\d+)(MM|IN)?',t)
            if not b or conf(l)<.94 or not m or b[2]-b[0]<1.2*(b[3]-b[1]):continue
            if not any(t==a and _overlap(b,q)>.85 for a,q in observations):
                observations.append((t,b))
    def consistent(mm,inch):
        a,b=Decimal(mm),Decimal(inch)
        return abs(a-b*Decimal('25.4'))<=(Decimal(10)**a.as_tuple().exponent+Decimal('25.4')*Decimal(10)**b.as_tuple().exponent)/2
    unit_mm=[(t,b) for t,b in observations if t.endswith('MM')]
    unit_in=[(t,b) for t,b in observations if t.endswith('IN')]
    decimals=[(t,b) for t,b in observations if not t.endswith(('MM','IN'))]
    for r in rows if unit_mm and unit_in else []:
        if not simple(r) or not _box(r):continue
        p=r['parsed'];b=_box(r);top=str(p['value']);h=b[3]-b[1]
        if not re.fullmatch(r'\d+\.\d+',top) or b[2]-b[0]<1.5*h:continue
        if not any(t==top and _overlap(b,q)>.82 for t,q in observations):continue
        def near(q,prev):
            return abs(q[0]-b[0])<.8*h and .55*h<_center(q)[1]-_center(prev)[1]<1.65*h and .6*h<q[3]-q[1]<1.6*h
        opts={}
        for t,q in unit_mm:
            if not near(q,b):continue
            lo=t[:-2]
            if Decimal(lo)>=Decimal(top):continue
            for u,z in decimals:
                if not near(z,q) or not consistent(top,u):continue
                for v,k in unit_in:
                    if not near(k,z) or not consistent(lo,v[:-2]) or Decimal(v[:-2])>=Decimal(u):continue
                    full=union(union(b,q),union(z,k))
                    if any(o is not r and _box(o) and _overlap(full,_box(o))>.55 for o in rows):continue
                    opts[(lo,u,v[:-2])]=full
        if len(opts)!=1:continue
        (lo,u,v),full=next(iter(opts.items()))
        p=deepcopy(p);raw=f'{top} {lo}MM {u} {v}IN'
        p.pop('geometry_evidence',None)
        p.update(value=top+'/'+lo,unit='mm',limit_mode='limits',upper_limit=top,lower_limit=lo,inch_value=u+'/'+v,raw_text=raw,normalized_text=raw,display_value=None)
        assign(r,p,f'所标注尺寸的上、下极限分别为{top} mm和{lo} mm（{u}/{v} in）。',full,raw,{'rule':'四行双单位标注位置一致且上下极限分别通过单位换算校验','verified_fields':['value','upper_limit','lower_limit','upper_deviation','lower_deviation','limit_mode']})
    # Two inconsistent weak OCR numbers with overlapping actual text boxes
    # are one unresolved physical label, not two dimensions. Reread only
    # this crop; accept a complete unambiguous mark from both preparations.
    def weak(r):
        p=r.get('parsed',{});e=p.get('geometry_evidence') or {}
        return simple(r) and r.get('source_number') is None and _box(r) and e.get('kind')=='nearby_axis_line'
    weak_rows=[r for r in rows if weak(r)]
    done=set(); dropped=set(); reader=recognizer
    for r in weak_rows:
        if id(r) in done or len(done)>=16:continue
        b=_box(r);group=[q for q in weak_rows if _overlap(b,_box(q))>.70]
        if len(group)<2 or len({q['parsed']['value'] for q in group})<2:continue
        if any(id(q) in done for q in group):continue
        done.update(map(id,group));full=b
        for q in group:full=union(full,_box(q))
        if any(o not in group and _box(o) and _overlap(full,_box(o))>.4 for o in rows):continue
        if source:
            try:
                from vector_dim import reference_stroke_readback
                read=reference_stroke_readback(source,page,data.get('image_size_px',(0,0)),full)
            except Exception:
                read=None
            if read:
                t,z=read;v=t.strip('()')
                retain=max(group,key=lambda q:_overlap(_box(q),z))
                p=deepcopy(retain['parsed']);p.update(type='距离',value=t,reference=True,unit='mm',raw_text=t,normalized_text=t,display_value=None)
                assign(retain,p,f'图示两尺寸界线之间的参考距离为{v} mm。',z,t,{'rule':'原PDF完整括号轮廓与内部数字笔画一致','verified_fields':['value','reference'],'candidates':[q['parsed']['value'] for q in group]})
                for q in group:
                    if q is not retain:dropped.add(id(q));audit.append({'id':q.get('id'),'rule':'同一文字位置的冲突候选已合并','retained_id':retain.get('id')})
                continue
        if image is None:continue
        try:
            import number_finish as nf
            if reader is None:reader=nf._reader()
            x,y,X,Y=full;h=min(X-x,Y-y);pad=max(2,round(.12*h))
            crop=image.crop((max(0,int(x)-pad),max(0,int(y)-pad),min(image.width,math.ceil(X)+pad),min(image.height,math.ceil(Y)+pad))).convert('L')
            reads=[]
            for angle in ((90,270) if Y-y>X-x else (0,180)):
                pair=[]
                for prep in (nf._prep,nf._prep_alt):
                    ans=reader(prep(crop,angle))
                    if ans and ans[1]>=.90:
                        t=_norm(ans[0]).replace('（','(').replace('）',')')
                        if re.fullmatch(r'\('+scalar+r'\)|'+scalar,t):pair.append(t)
                if len(pair)==2 and pair[0]==pair[1]:reads.append(pair[0])
            if len(set(reads))!=1:continue
            t=reads[0];ref=t.startswith('(');v=t.strip('()')
            # A plain reread must agree with at least one independent original
            # OCR alternative. A complete parenthesized value is richer than
            # the conflicting integer fragments; don't infer missing brackets.
            if not ref and not any(valueeq(v,q['parsed']['value']) for q in group):continue
            retain=max(group,key=lambda q: max((c for s,z,c in obs if _overlap(_box(q),z)>.8 and s==str(q['parsed']['value'])),default=0))
            p=deepcopy(retain['parsed']);p.update(type='距离',value=t if ref else v,reference=ref,unit='mm',raw_text=t,normalized_text=t,display_value=None)
            assign(retain,p,f'图中标注的{"参考" if ref else ""}距离为{v} mm。',full,t,
                   {'rule':'重叠冲突整数局部双预处理复读一致','candidates':[q['parsed']['value'] for q in group]})
            for q in group:
                if q is not retain:dropped.add(id(q));audit.append({'id':q.get('id'),'rule':'同一文字位置的冲突候选已合并','retained_id':retain.get('id')})
        except Exception as exc:
            # Optional OCR runtime unavailable; do not invent a correction.
            audit.append({'id':r.get('id'),'rule':'冲突复读未执行，保留原候选','error_type':type(exc).__name__})
            continue
    rows[:]=[r for r in rows if id(r) not in dropped]
    return audit
