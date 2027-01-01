# -*- coding: utf-8 -*-
"""H012: compact title/process metadata and guarded visual description slots.
No reference data, filenames, drawing keys, or numeric corrections.
"""
import re, math
from PIL import Image
from decimal import Decimal, InvalidOperation

# Only engineering noun phrases, never personnel, IDs, revision, dates, or notes.
LABEL=re.compile(r'^(?:TITLE|DESCRIPTION|PART\s*NAME|PART\s*DESCRIPTION|BENENNUNG|零件名称|产品名称|图名|工序描述|工序名称)\s*[:：]?$' ,re.I)
NOUN=re.compile(r'桥壳(?:本体)?(?:总成)?|弹簧板座|油管线束支架|轴承座|支架|加强环|壳盖|板座|法兰|齿轮|联轴器|密封环|套筒|垫片|阀体|轴套|底板|背板|连接板|圆盘|点固焊|点固|焊接|装配|加工|BACK\s*PLATE|COUPLING|V\s*BAND|FLANGE|BRACKET|HOUSING|LEVER|SHAFT|BUSHING|BEARING|COVER|PLATE|GRIPPER|ADAPTER|RING|CLAMP|DISC|DISK|SPACER|BODY|WASHER|GEAR|ASSEMBLY|DICHTRING|HALTER|HEBEL|WELLE|GEHÄUSE|PLATTE',re.I)
def compact_title(region_documents,size):
    W,H=size; found=[]
    for doc in region_documents or []:
        groups=doc.get('groups',[])
        for g in groups:
            t=str(g.get('assembled_text') or '').strip();b=g.get('bbox_px')
            if not isinstance(b,list) or len(b)!=4:continue
            is_process=t.startswith(('工序描述','工序名称'))
            # Title recognition uses the existing region classifier; process
            # worksheets have explicit top-row labels, not CAD title blocks.
            if not (g.get('region_type')=='title_revision' or is_process and b[1]<.20*H):continue
            label,sep,value=re.split(r'[:：]',t,maxsplit=1)[0],None,''
            if ':' in t or '：' in t:label,value=re.split(r'[:：]',t,maxsplit=1);sep=True
            if not LABEL.fullmatch(label.strip()):continue
            options=[]
            if sep and value.strip():options=[(0,value,b)]
            else:
                for q in groups:
                    if q is g:continue
                    qb=q.get('bbox_px');s=str(q.get('assembled_text') or '').strip()
                    if not isinstance(qb,list) or len(qb)!=4 or len(s)>110 or not NOUN.search(s):continue
                    if not is_process and q.get('region_type')!='title_revision':continue
                    dy=abs((qb[1]+qb[3]-b[1]-b[3])/2)
                    same=dy<max(b[3]-b[1],qb[3]-qb[1])*.7 and 0<=qb[0]-b[2]<W*(.40 if is_process else .12)
                    below=not is_process and -.005*H<=qb[1]-b[3]<.04*H and qb[0]>=b[0]-.02*W and qb[0]-b[0]<.16*W
                    if same or below:options.append((dy/H+abs(qb[0]-b[0])/W,s,qb))
            options.sort(key=lambda x:x[0])
            if not options:continue
            _,s,qb=options[0]
            # Ambiguous neighbouring labels with dissimilar engineering nouns
            # are not used. No free-form title text is sent.
            words=list(dict.fromkeys(m.group(0).upper() if m.group(0).isascii() else m.group(0) for m in NOUN.finditer(s)))[:6]
            if words:
                found.append({'label':'process' if is_process else 'part_title','terms':words,'bbox_px':qb,'source':doc.get('source')})
    terms=list(dict.fromkeys(w for f in found for w in f['terms']))[:10]
    return {'terms':terms,'evidence':found[:6]}

VIEW=r'(?P<view>(?:(?:上组|下组|上方|下方)?(?:[A-Z](?:-[A-Z])?(?:局部放大图|剖视图|向视图)|主视图|俯视图|端视图|侧视图|视图)中))?'
GENERIC=re.compile('^'+VIEW+r'(?:(?:图中所标注的|图中标注的|图示位置的|图示|图中|所标注的|所指|标注的|所示|的))*'
    r'(?:(?:圆形轮廓|圆柱特征|圆弧|两尺寸界线之间|两条尺寸界线之间|两尺寸界线间|两处轮廓转折边之间|两侧平行轮廓间|两平行轮廓间|两平行板面间)(?:的)?)?'
    r'(?P<flag>参考|理论正确)?(?P<direction>水平|竖直|横向|竖向|轴向|斜向)?(?P<kind>距离|长度|宽度|高度|厚度|深度|直径|半径|角度|尺寸)(?=为|是|不得|应在|：)')
# Concrete descriptions stay untouched. No semantic reclassification.
# New labels name visible objects only; no hidden features/tolerance inference.
CHOICES={
 '直径':['两侧相对轮廓所限定','引线所指圆形实体轮廓','内圆轮廓','外圆轮廓','圆孔','圆柱外轮廓','圆形要素中心分布圆'],
 '半径':['引线所指实体圆弧','内凹圆弧','外凸圆弧','圆角过渡','圆形要素中心分布圆'],
 '角度':['两直线轮廓之间','两中心线之间','斜面与基准方向之间'],
 '距离':['两轮廓边之间','两端面之间','孔中心与轮廓边之间','两孔中心之间','轴线与轮廓边之间','两台阶边之间'],
 '长度':['两轮廓边之间','两端面之间','台阶两端之间','槽的纵向轮廓之间'],
 '宽度':['两轮廓边之间','槽的两侧边之间','凸台两侧边之间','板件两侧轮廓之间'],
 '高度':['两轮廓边之间','凸台顶面与底面之间','台阶上下轮廓之间'],
 '厚度':['两轮廓边之间','板件两表面之间','壁的内外轮廓之间'],
 '深度':['两轮廓边之间','槽口与槽底之间','孔口与孔底之间'],
}
# Full local dimensional geometry is needed to auto-adopt relation labels.
LINEAR={'距离','长度','宽度','高度','厚度','深度','角度'}
# More specific center/part terms are suggestions unless independently proven.
CAUTIOUS={'圆形要素中心分布圆','两孔中心之间','孔中心与轮廓边之间','轴线与轮廓边之间','两中心线之间','斜面与基准方向之间','孔口与孔底之间'}
def visual_option(row,size):
    p=row.get('parsed') or {};old=row.get('description') or ''
    m=GENERIC.match(old)
    typ=p.get('type')
    if '两处轮廓转折边之间' in old:return None  # do not buy a downgrade of an already anchored relation
    if not m or typ not in CHOICES or typ!=m['kind'] or row.get('errors') or row.get('bbox_scope')=='unresolved_original_number':return None
    if m['direction'] and typ in ('直径','半径','角度'):return None
    e=row.get('evidence') or {};proof=e.get('description_h007') or e.get('description_raster_h004') or e.get('description_h004') or {}
    ends=proof.get('arrow_tips_px') or proof.get('line_end_px') or proof.get('arrow_tip_px')
    if not isinstance(ends,list) or len(ends)!=2 or not all(isinstance(a,(list,tuple)) and len(a)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in a) for a in ends):ends=[]
    # readback must be literal recognised annotation, not a fabricated number.
    raw=str(p.get('raw_text') or ' '.join(map(str,row.get('raw_texts') or [])) or '').strip()
    if not raw or len(raw)>100:return None
    b=row.get('bbox_px')
    if not b:return None
    # Use endpoint evidence to enlarge crop, but not the entire drawing.
    h=min(b[2]-b[0],b[3]-b[1]); pad=max(100,min(650,round(11*h)))
    W,H=size
    bounds=[max(0,min([b[0]]+[a[0] for a in ends])-pad),max(0,min([b[1]]+[a[1] for a in ends])-pad),min(W,max([b[2]]+[a[0] for a in ends])+pad),min(H,max([b[3]]+[a[1] for a in ends])+pad)]
    # Prefer local two-endpoint proof or interpretable single-object geometry.
    turns=proof.get('contour_turns_px') or []
    # An extension line is not a physical contour. Only the prior
    # independent vector topology can establish an object witness.
    boundary=e.get('hybrid_boundaries_h019') if typ in LINEAR and typ!='角度' else None
    if boundary and not (len(turns)==2 and all(turns)):
        turns=boundary['points_px'];ends=boundary['arrow_tips_px']
        xy=ends+[q for ss in turns for q in ss]
        bounds=[max(0,min(bounds[0],min(q[0] for q in xy)-h)),max(0,min(bounds[1],min(q[1] for q in xy)-h)),min(W,max(bounds[2],max(q[0] for q in xy)+h)),min(H,max(bounds[3],max(q[1] for q in xy)+h))]
    arc=e.get('hybrid_geometry_h019') if typ in ('直径','半径') else None
    if arc:
        # Only cover the relevant source geometry, not the entire page.
        xy=[arc['tip_px'],arc['leader_point_px']]+arc['contour_points_px']
        bounds=[max(0,min(bounds[0],min(q[0] for q in xy)-h)),max(0,min(bounds[1],min(q[1] for q in xy)-h)),min(W,max(bounds[2],max(q[0] for q in xy)+h)),min(H,max(bounds[3],max(q[1] for q in xy)+h))]
    strong_turns=len(turns)==2 and all(isinstance(q,list) and q for q in turns)
    rank=0 if arc else 0 if ends and strong_turns and typ in LINEAR and typ!='角度' else 1 if typ in ('直径','半径') else 2
    return {'kind':'visual_slots','choices':CHOICES[typ],'proof':{'arrow_tips_px':ends,'contour_turns_px':turns,'rank':rank,'linked_arc':arc,'linked_boundaries':bool(boundary)},'context_bbox_px':bounds}
def raw_value_agrees(row,raw):
    # The recognised annotation itself must contain the local nominal value.
    # Compound/model-series strings remain suggestions; no reference lookup.
    p=row.get('parsed') or {}
    try:
        nominal=Decimal(str(p.get('value')).strip().rstrip('°'))
        if not nominal.is_finite():return False
        text=str(raw)
        # R directly preceding the nominal radius is a dimension prefix,
        # not a variable identifier; do not remove letters from other types.
        if p.get('type')=='半径':
            text=re.sub(r'^([\s(（]*)[Rr](?=\s*\d)',r'\1',text)
        nums=re.findall(r'(?<![A-Za-z0-9.])[-+−]?\d+(?:[.,]\d+)?',text)
        return any(Decimal(x.replace('−','-').replace(',','.'))==nominal for x in nums)
    except (InvalidOperation,ValueError,TypeError):return False

def check_visual(row,task,answer,image,b,shape,polygon=None,other_boxes=(),proposal_only=False):
    """Validate format and witnesses in the original image. This is not
    independent semantic ground truth; label as vision-assisted preview."""
    opt=task['semantic_option'];p=row.get('parsed') or {};typ=p.get('type')
    if typ=='半径' and p.get('basic') and not opt['proof'].get('linked_arc') and not proposal_only:
        return '理论正确半径缺独立实体圆弧证据',None
    feat=answer.get('feature');pts=answer.get('points')
    if feat not in opt['choices']:return '对象不在受控术语中',None
    if feat in CAUTIOUS and not proposal_only:return '中心/基准或隐藏结构需独立本地证据',None
    if not isinstance(pts,list) or len(pts)!=2:return '需要两个可见轮廓证据点',None
    W,H=shape; bw,bh=b[2]-b[0],b[3]-b[1];orig=[]
    for pt in pts:
        if not isinstance(pt,list) or len(pt)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in pt):return '证据点无效',None
        u,v=pt
        if not 0<=u<W or not 0<=v<H:return '证据点在裁图外',None
        x,y=b[0]+u*bw/W,b[1]+v*bh/H
        if polygon:
            from PIL import ImageDraw
            mask=Image.new('L',(3,3),0)
            ImageDraw.Draw(mask).polygon([(a-x+1,c-y+1) for a,c in polygon],fill=255)
            if mask.getpixel((1,1))!=255:return '证据点超出用户选区',None
        a=task['bbox_px'];margin=max(3,min(a[2]-a[0],a[3]-a[1])*.13)
        if a[0]-margin<=x<=a[2]+margin and a[1]-margin<=y<=a[3]+margin:return '证据点落在标注文字上',None
        if any(q[0]<=x<=q[2] and q[1]<=y<=q[3] for q in other_boxes):return '证据点落在其他尺寸标注上',None
        # On original image, not synthetic red bounding rectangle.
        rad=max(3,min(14,round(margin)))
        roi=image.crop((max(0,int(x-rad)),max(0,int(y-rad)),min(image.width,int(x+rad+1)),min(image.height,int(y+rad+1)))).convert('L')
        if not roi.size[0] or not roi.size[1] or sum(roi.histogram()[:145])<max(3,roi.width*roi.height*.025):return '证据点附近无真实图线',None
        orig.append([round(x,1),round(y,1)])
    if math.dist(*orig)<max(12,min(task['bbox_px'][2]-task['bbox_px'][0],task['bbox_px'][3]-task['bbox_px'][1])*.65):return '两个证据点过近',None
    ends=opt['proof'].get('arrow_tips_px') or []
    if proposal_only:
        # A draft is not semantic truth. Require actual original ink and, if
        # available, the projection onto the independently confirmed tips.
        if typ in LINEAR and len(ends)==2:
            axis=0 if abs(ends[0][0]-ends[1][0])>abs(ends[0][1]-ends[1][1]) else 1
            tol=max(12,min(abs(ends[0][axis]-ends[1][axis])*.12,min(task['bbox_px'][2]-task['bbox_px'][0],task['bbox_px'][3]-task['bbox_px'][1])*1.5))
            if not all(abs(a-c)<=tol for a,c in zip(sorted(q[axis] for q in orig),sorted(q[axis] for q in ends))):return '候选对象与本地尺寸端点不对应',None
        return '',orig
    if typ in LINEAR:
        if len(ends)!=2:return '缺少本地尺寸端点关系，仅保留视觉建议',None
        axis=0 if abs(ends[0][0]-ends[1][0])>abs(ends[0][1]-ends[1][1]) else 1
        span=abs(ends[0][axis]-ends[1][axis]);tol=max(12,min(span*.12, min(task['bbox_px'][2]-task['bbox_px'][0],task['bbox_px'][3]-task['bbox_px'][1])*1.5))
        if not all(abs(a-c)<=tol for a,c in zip(sorted(q[axis] for q in orig),sorted(q[axis] for q in ends))):return '视觉对象与本地尺寸端点投影不对应',None
        if typ=='角度':return '夹角对象缺少独立角度线关联，只保留建议',None
        # Pixel ink and axis projections alone can match extension lines,
        # exactly the false-semantic case observed during H012. Both ends
        # must coincide with independent, connected contour turns in H007.
        turns=(row.get('evidence') or {}).get('description_h007',{}).get('contour_turns_px') or []
        if len(turns)!=2 or not all(turns):return '实体轮廓与尺寸界线尚不能区分，仅保留视觉建议',None
        sorted_pts=sorted(orig,key=lambda q:q[axis])
        tol=max(10,min(35,min(task['bbox_px'][2]-task['bbox_px'][0],task['bbox_px'][3]-task['bbox_px'][1])*.7))
        if not all(any(math.dist(q,p)<=tol for p in ts) for q,ts in zip(sorted_pts,turns)):
            return '视觉证据不在已独立确认的轮廓转折点，仅保留建议',None
        if feat=='两轮廓边之间':return '本地已有更具体轮廓转折描述，无须覆写',None
    else:
        # The two visual points can land on the same extension/leader.
        # Do not infer inner/outer-radius topology without an independent
        # existing feature proof (handled by the local_feature route).
        return '圆弧或内外圆实体归属缺少独立本地证据，仅保留建议',None
    return '',orig
def apply_visual(row,task,feature,points,evidence):
    m=GENERIC.match(row.get('description') or '')
    if not m:return False
    p=row['parsed'];old=row['description']
    new=(m['view'] or '图示')+feature+'的'+(m['flag'] or '')+(m['direction'] or '')+m['kind']+old[m.end():]
    if new==old:return False
    row['description']=p['description']=new
    row.setdefault('evidence',{})['hybrid_visual_h012']={'previous':old,'feature':feature,'visual_evidence':evidence,'points_px':points,'local_arrow_tips_px':task['semantic_option']['proof']['arrow_tips_px'],'human_confirmed':False}
    return True

def proposed_description(row,feature):
    old=row.get('description') or ''
    m=GENERIC.match(old)
    if not m or feature not in CHOICES.get(row.get('parsed',{}).get('type'),[]):return None
    return (m['view'] or '图示')+feature+'的'+(m['flag'] or '')+(m['direction'] or '')+m['kind']+old[m.end():]

def draft_readback_agrees(row,raw):
    """Only for suggestions: a model-series pair must explicitly contain the
    two model:value groups in original order. No partial numeric hit."""
    if raw_value_agrees(row,raw):return True
    p=row.get('parsed') or {}
    if p.get('reference') is not True:return False
    v=str(p.get('value') or '')
    m=re.fullmatch(r'(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)',v)
    if not m:return False
    found=re.findall(r'\d+(?:/\d+)+\s*[:：]\s*(\d+(?:\.\d+)?)',str(raw))
    try:return len(found)==2 and [Decimal(x) for x in found]==[Decimal(x) for x in m.groups()]
    except InvalidOperation:return False

def strictly_better_draft(row,feature):
    old=row.get('description') or ''
    if '两处轮廓转折边之间' in old and feature=='两轮廓边之间':return False
    if '轮廓转折边至' in old and feature=='两轮廓边之间':return False
    if '两轮廓边之间' in old and feature=='两轮廓边之间':return False
    return bool(proposed_description(row,feature) and proposed_description(row,feature)!=old)

# H016: model semantic recognition and light independent pixel linkage.
# Geometry checks establish target association, not the semantic identity
# of a hole/slot/face. Explicitly disclose vision-assisted unconfirmed text.
def check_assisted(row,task,answer,image,b,shape,polygon=None,other_boxes=()):
    """Accept a controlled visible feature with model-provided measurable
    annotation/contour witnesses, without requiring prior local feature ID."""
    import numpy as np
    opt=task['semantic_option'];typ=row['parsed'].get('type');feat=answer.get('feature')
    if typ=='半径' and row['parsed'].get('basic') and not opt['proof'].get('linked_arc'):
        return '理论正确半径缺独立实体圆弧证据',None
    if feat in CAUTIOUS:return '中心、基准或隐藏结构仍需人工核验',None
    if not strictly_better_draft(row,feat):return '没有增加明确对象或关系',None
    arc=opt['proof'].get('linked_arc')
    if arc and answer.get('arc_choice')==0 and polygon is None:
        neutral={'直径':'引线所指圆形实体轮廓','半径':'引线所指实体圆弧'}.get(typ)
        if feat==neutral:
            # Verify candidate was entirely visible in the actual sent crop.
            points=[arc['tip_px'],arc['leader_point_px']]+arc['contour_points_px']
            if all(b[0]<=x<b[2] and b[1]<=y<b[3] for x,y in points):
                return '',{'points_px':[arc['tip_px'],arc['contour_points_px'][1]],'anchors_px':[arc['tip_px'],arc['leader_point_px']],'rule':'原始矢量引线与实体圆弧；模型确认对象，不推断内外侧','local_arrows':True}
        return '圆弧候选只证明引线所指实体，不能推断内外或孔',None
    # Original checks: image bounds, selection, text exclusion, actual ink,
    # separated contour points; H016 checks target geometry below.
    weak_task=dict(task,semantic_option=dict(opt,proof=dict(opt['proof'],arrow_tips_px=[])))
    err,pts=check_visual(row,weak_task,answer,image,b,shape,polygon,other_boxes,proposal_only=True)
    if err:return err,None
    a=task['bbox_px'];h=max(8,min(a[2]-a[0],a[3]-a[1]));W,H=shape
    # Original pixels only, local crop. Never use synthetic red boxes.
    ar=np.asarray(image.crop(tuple(b)).convert('L'))<170
    if polygon:
        from PIL import ImageDraw
        mask=Image.new('L',(ar.shape[1],ar.shape[0]),0)
        ImageDraw.Draw(mask).polygon([(x-b[0],y-b[1]) for x,y in polygon],fill=255)
        ar &= np.asarray(mask)>0
    rad=max(2,min(5,round(h*.09)))
    def inside(q,box,pad=0):
        return box[0]-pad<=q[0]<=box[2]+pad and box[1]-pad<=q[1]<=box[3]+pad
    def ink(q):
        x,y=round(q[0]-b[0]),round(q[1]-b[1])
        r=ar[max(0,y-rad):min(ar.shape[0],y+rad+1),max(0,x-rad):min(ar.shape[1],x+rad+1)]
        return r.size>0 and bool(r.any())
    def map_point(q):
        if not isinstance(q,list) or len(q)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in q):return None
        if not 0<=q[0]<W or not 0<=q[1]<H:return None
        p=[b[0]+q[0]*(b[2]-b[0])/W,b[1]+q[1]*(b[3]-b[1])/H]
        if inside(p,a,max(2,h*.1)) or any(inside(p,c) for c in other_boxes):return None
        if polygon:
            from PIL import ImageDraw
            mask=Image.new('L',(3,3),0)
            ImageDraw.Draw(mask).polygon([(x-p[0]+1,y-p[1]+1) for x,y in polygon],fill=255)
            if not mask.getpixel((1,1)):return None
        return p if ink(p) else None
    def distance_box(p,q):
        return math.hypot(max(q[0]-p[0],0,p[0]-q[2]),max(q[1]-p[1],0,p[1]-q[3]))
    def support(p,q,skip_text=False):
        length=math.dist(p,q)
        if length<3:return 0.
        n=max(7,min(100,math.ceil(length/max(2,rad))))
        samples=[(p[0]+(q[0]-p[0])*v/n,p[1]+(q[1]-p[1])*v/n) for v in range(n+1)]
        if skip_text:samples=[s for s in samples if not inside(s,a,h*.18)]
        if len(samples)<4:return 0.
        return sum(ink(s) for s in samples)/len(samples)
    local=opt['proof'].get('arrow_tips_px') or []
    # Angles/radial labels may have local line endpoints unrelated to actual
    # arcs; use model arrows in those cases with independent pixel tests.
    use_local=typ in LINEAR and typ!='角度' and len(local)==2
    if use_local:
        anchors=[list(q) for q in local]
        if not all(ink(q) for q in anchors):return '本地箭头附近缺少图线',None
    else:
        qs=answer.get('anchors')
        if not isinstance(qs,list) or len(qs)!=2:return '缺少两个目标尺寸关联点',None
        anchors=[map_point(q) for q in qs]
        if not all(anchors):return '关联点不在原图可见图线上或落入标注',None
    p,q=anchors
    if math.dist(p,q)<max(10,h*.45):return '尺寸关联点过近',None
    scores=[]
    if typ in LINEAR and typ!='角度':
        # Axis from the true independent arrows, or visually located model
        # arrows. Verify line through/near target text and endpoint-to-contour
        # extension; no pre-existing semantic contour required.
        v=np.asarray(q)-p;span=float(np.linalg.norm(v));u=v/span
        normal=np.array([-u[1],u[0]])
        c=np.asarray([(a[0]+a[2])/2,(a[1]+a[3])/2])
        if abs(float((c-p)@normal))>max(24,h*2.8):return '关联尺寸线远离目标标注',None
        proj=float((c-p)@u)
        if not use_local and not -h*1.2<=proj<=span+h*1.2:return '尺寸箭头未关联目标标注',None
        if not use_local:
            score=support(p,q,True);scores.append(score)
            if score<.38:return '目标尺寸线像素关联不足',None
        matched=sorted(pts,key=lambda t:float((np.asarray(t)-p)@u))
        for anchor,point in zip(anchors,matched):
            delta=np.asarray(point)-anchor
            if abs(float(delta@u))>max(10,min(h*.7,span*.13)):return '轮廓点与目标尺寸箭头投影不符',None
            if abs(float(delta@normal))<max(7,h*.25):return '轮廓点与尺寸箭头太近',None
            score=support(anchor,point);scores.append(score)
            if score<.45:return '尺寸端点至轮廓点图线关联不足',None
    elif typ=='直径' and answer.get('dimension_mode')=='span':
        # A diameter stated across an axial view is a two-arrow dimension,
        # not a radial leader. Require text near the measured span AND both
        # physical endpoints associated along the perpendicular extensions.
        v=np.asarray(q)-p;span=float(np.linalg.norm(v));u=v/span
        normal=np.array([-u[1],u[0]])
        c=np.asarray([(a[0]+a[2])/2,(a[1]+a[3])/2])
        offset=abs(float((c-p)@normal));along=float((c-p)@u)
        if offset>max(18,h*2.1) or not -h*.75<=along<=span+h*.75:return '直径双箭头尺寸线未关联目标文字',None
        score=support(p,q,True);scores.append(score)
        if score<.50:return '直径双箭头之间缺少连续尺寸线',None
        match=sorted(pts,key=lambda t:float((np.asarray(t)-p)@u))
        for anchor,point in zip(anchors,match):
            delta=np.asarray(point)-anchor
            if abs(float(delta@u))>max(7,min(h*.50,span*.08)):return '直径轮廓点与双箭头投影不符',None
            if math.dist(anchor,point)>max(6,h*.26):
                score=support(anchor,point);scores.append(score)
                if score<.55:return '直径箭头至轮廓的界线不连续',None
            # Actual transverse boundary: require a distinct stroke across the
            # point, not merely an arrow or isolated dimension-line ink.
            length=max(12,h*.65);pt=np.asarray(point)
            side=max(support(pt,pt+normal*length),support(pt,pt-normal*length));scores.append(side)
            if side<.70:return '直径端点缺少可见横向实体边',None
            if math.dist(anchor,point)>max(6,h*.26):
                # On an extension stroke alone the normal direction is
                # already ink. Require a second physical corner direction.
                corner=max(support(pt,pt+u*length),support(pt,pt-u*length));scores.append(corner)
                if corner<.70:return '直径点落在单一尺寸界线上，缺少实体转折证据',None
    elif typ in ('半径','直径'):
        # First anchor is leader arrow at contour; second is near the text.
        if min(math.dist(p,x) for x in pts)>max(9,h*.8):return '径向引线未指向所述轮廓',None
        if distance_box(q,a)>max(18,h*2.4):return '径向引线未关联目标文字',None
        elbow=map_point(answer.get('elbow'))
        paths=[(p,elbow),(elbow,q)] if elbow else [(p,q)]
        scores=[support(x,y,True) for x,y in paths]
        if min(scores)<.42:return '径向引线图线关联不足',None
    elif typ=='角度':
        if max(distance_box(p,a),distance_box(q,a))>max(70,h*9):return '角度箭头离目标标注过远',None
        match=min([pts,pts[::-1]],key=lambda xs:sum(math.dist(x,y) for x,y in zip(anchors,xs)))
        vecs=[]
        for anchor,point in zip(anchors,match):
            v=np.asarray(point)-anchor;length=float(np.linalg.norm(v))
            if length<max(10,h*.50):return '角度轮廓点和箭头过近',None
            vecs.append(v/length);scores.append(support(anchor,point))
        if min(scores)<.45:return '角度两边图线关联不足',None
        try:nominal=float(str(row['parsed']['value']).rstrip('°'))
        except (ValueError,TypeError):return '角度数值不可独立核对',None
        actual=math.degrees(math.acos(float(np.clip(vecs[0]@vecs[1],-1,1))))
        if min(abs(actual-nominal),abs(180-actual-nominal))>max(4,min(12,nominal*.16)):return '视觉两边方向与标注角度不一致',None
    else:return '该类型未启用视觉直接采纳',None
    return '',{'points_px':pts,'anchors_px':[[round(v,1) for v in x] for x in anchors],
               'ink_support':[round(v,3) for v in scores],'local_arrows':use_local,
               'rule':'原图墨迹、目标标注尺寸线/引线关联；工程对象由视觉模型判断，未人工确认'}

def apply_assisted(row,task,feature,witness,evidence):
    old=row.get('description') or '';new=proposed_description(row,feature)
    if not new or new==old:return False
    row['description']=row['parsed']['description']=new
    row.setdefault('evidence',{})['hybrid_visual_h016']={'previous':old,'feature':feature,'visual_evidence':evidence,**witness,'human_confirmed':False,'source':'vision_assisted'}
    return True
