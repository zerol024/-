# -*- coding: utf-8 -*-
"""H029: bounded missing linear-annotation recovery, independent of reference answers."""
import math,re,copy
from decimal import Decimal
from PIL import Image,ImageDraw,ImageOps,ImageEnhance

NUM=r'\d{1,6}(?:\.\d{1,6})?'
RAW=re.compile(r'^(?:[Ø]?'+NUM+r')(?:±'+NUM+r'|[+-]'+NUM+r'/[+-]?'+NUM+r')?$')
UNCLEAR=re.compile(r'疑似|可能|不确定|不清|无法|猜测|未知|待确认|大概')
NOUN=re.compile(r'孔|槽|端面|中心线|轴线|中心|边缘|台阶|凸台|侧面|底面|顶面|轮廓|内壁|外壁|法兰|支架|板|座|圆柱|圆弧|凹口')
END=re.compile(r'^[\u4e00-\u9fffA-Z、与及]{2,28}$')

def inside(b,polygon,size):
    if not b or len(b)!=4:return False
    if not 0<=b[0]<b[2]<=size[0] or not 0<=b[1]<b[3]<=size[1]:return False
    if not polygon:return True
    x,y,X,Y=[math.floor(v) if i<2 else math.ceil(v) for i,v in enumerate(b)]
    mask=Image.new('L',(X-x+1,Y-y+1));ImageDraw.Draw(mask).polygon([(a-x,c-y) for a,c in polygon],fill=255)
    return mask.getextrema()==(255,255)

def norm(s):
    from engineering_rules import normalize
    return re.sub(r'\s+','',normalize(str(s or '')))

def gap(a,b):
    return math.hypot(max(a[0]-b[2],b[0]-a[2],0),max(a[1]-b[3],b[1]-a[3],0))

def duplicate(b,rows,core):
    # Spatial conflict, not equality of dimensions: equal dimensions in different views are legal.
    for r in rows:
        q=r.get('bbox_px')
        if not q or len(q)!=4:continue
        if core.overlap(b,q)>.12:return True
        h=max(1,min(b[2]-b[0],b[3]-b[1],q[2]-q[0],q[3]-q[1]))
        if gap(b,q)<.22*h:return True
    return False

def evidence_boxes(ctx):
    forbidden=[]
    for doc in ctx.get('regions',[]):
        for g in doc.get('groups',[]):
            if g.get('region_type') in ('title_revision','drawing_border','technical_note','technical_notes','other_metadata','view_label','table','part_table','parameter_table','table_cell') or g.get('routing') in ('excluded','exclude','metadata','ignored'):
                b=g.get('bbox_px')
                if b and len(b)==4:forbidden.append({'bbox_px':b})
        for q in doc.get('technical_evidence',[]):
            b=q.get('bbox_px')
            if b and len(b)==4:forbidden.append({'bbox_px':b})
        for q in doc.get('profile_regions',[]):
            if isinstance(q,(list,tuple)) and len(q)==3 and re.search(r'table|title|metadata|表|标题',str(q[:2]),re.I):
                if isinstance(q[2],(list,tuple)) and len(q[2])==4:forbidden.append({'bbox_px':q[2]})
            if isinstance(q,dict) and re.search(r'table|title|metadata|表|标题',str(q.get('type') or q.get('kind') or q.get('region_type') or ''),re.I):
                b=q.get('bbox_px')
                if b and len(b)==4:forbidden.append({'bbox_px':b})
    return forbidden

def make_tasks(core,data,image,polygon,ctx,old_tasks):
    """Use actual arrow pairs, including bands where OCR found no text. Never tile a clean page."""
    if not ctx or ctx.get('unresolved_numbers') or ctx.get('unit') not in ('mm','in'):return []
    import numpy as np
    from ocr_engine import missing_axis_rois
    from recover import arrow_evidence
    rows=data.get('items',[])
    # Only run a missing-band scan where local image size is bounded. Reuse local detections.
    lines=ctx.get('ocr_lines',[])
    forbidden=evidence_boxes(ctx)
    # Whole-page marker candidates are deliberately conservative: unmatched nearby marker => no new number.
    markers=ctx.get('markers',[])
    f=ctx.get('frames',[])
    def safe(b,axis):
        if not inside(b,polygon,image.size):return False
        rect=[min(b[0],axis[0],axis[2]),min(b[1],axis[1],axis[3]),max(b[2],axis[0],axis[2]),max(b[3],axis[1],axis[3])]
        if not inside(rect,polygon,image.size):return False
        if duplicate(b,rows+forbidden+f,core):return False
        # For numbered drawings, no auto-add if a nearby original bubble could own the dimension.
        h=min(b[2]-b[0],b[3]-b[1])
        if any(gap(b,q['bbox_px'])<5*h for q in markers if q.get('bbox_px')):return False
        if any(core.overlap(b,t['bbox_px'])>.15 for t in old_tasks):return False
        return True
    result=[]
    # Scan at most 12 megapixels, and only padded selection in ROI mode.
    roi=ctx.get('roi') or [0,0,*image.size]
    x,y,X,Y=map(int,roi)
    if (X-x)*(Y-y)>12000000:return []
    tile=image.crop((x,y,X,Y))
    scoped=[]
    for l in lines:
        b=l.get('bbox_px')
        if b and x<=b[0]<b[2]<=X and y<=b[1]<b[3]<=Y:
            scoped.append(dict(l,bbox_px=[b[0]-x,b[1]-y,b[2]-x,b[3]-y]))
    A=np.asarray(tile.convert('L'))<170
    def add(b,axis,raw,kind):
        if not safe(b,axis) or any(core.overlap(b,t['bbox_px'])>.15 for t in result):return
        rect=[min(b[0],axis[0],axis[2]),min(b[1],axis[1],axis[3]),max(b[2],axis[0],axis[2]),max(b[3],axis[1],axis[3])]
        result.append({'id':'H029-M'+str(len(result)+1),'kind':'evidence','type':'待确认','bbox_px':b,'protected_bbox_px':rect,'raw':raw,'description':'','priority':0,'reasons':['未入表的独立双箭头标注区域',kind],'locked_fields':[],'review_fields':['annotation'],'features':[],'missing_axis':axis,'local_direction':'竖直' if axis[0]==axis[2] else '水平','dimension_arrow_points_px':[axis[:2],axis[2:]]})
    # Text already visible but suppressed in local results: only explicit candidate routing.
    probes=0
    for doc in ctx.get('regions',[]):
        for g in doc.get('groups',[]):
            if len(result)>=2 or probes>=8:break
            if g.get('region_type')!='dimension_candidate' or g.get('routing')!='candidate':continue
            b=g.get('bbox_px');raw=norm(g.get('assembled_text'))
            if not b or not RAW.fullmatch(raw) or not inside(b,None,image.size) or duplicate(b,rows+forbidden,core):continue
            if not (x<=b[0]<b[2]<=X and y<=b[1]<b[3]<=Y):continue
            q=[b[0]-x,b[1]-y,b[2]-x,b[3]-y]
            vertical=(q[3]-q[1])>1.3*(q[2]-q[0])
            probes+=1
            proof=arrow_evidence(A.T if vertical else A,[q[1],q[0],q[3],q[2]] if vertical else q)
            if not proof:continue
            aa=proof['line'];axis=[aa[1]+x,aa[0]+y,aa[3]+x,aa[2]+y] if vertical else [aa[0]+x,aa[1]+y,aa[2]+x,aa[3]+y]
            add(list(b),axis,raw,'区域分类与本地箭头证据')
    # Unknown annotation text: locate using isolated two-arrow bands, not model guesses.
    if len(result)<2:
        for q in missing_axis_rois(tile,scoped,limit=6):
            b=[v+(x if i%2==0 else y) for i,v in enumerate(q['bbox'])]
            axis=[v+(x if i%2==0 else y) for i,v in enumerate(q['axis'])]
            add(b,axis,'','OCR未覆盖的双箭头文字带')
            if len(result)>=2:break
    return result

class LocalReader:
    def __init__(self):self.engine=None
    def __call__(self,image,b,vertical,expected):
        # No extra API. Recognition-only on independent glyph crop, two variants.
        if self.engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self.engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
        im=image.crop(tuple(int(v) for v in b)).convert('L')
        votes=[]
        for angle in ((90,270) if vertical else (0,)):
            tile=im.rotate(angle,expand=True) if angle else im
            scale=max(2,min(5,round(48/max(tile.height,1))))
            tile=ImageOps.autocontrast(tile).resize((tile.width*scale,tile.height*scale),Image.Resampling.LANCZOS)
            for v in (tile,ImageEnhance.Contrast(tile).enhance(1.15)):
                v=ImageOps.expand(v,border=max(8,v.height//5),fill=255).convert('RGB')
                raw,_=self.engine(v,use_det=False,use_cls=False,use_rec=True)
                if raw and len(raw)==1:
                    votes.append((norm(raw[0][-2]),float(raw[0][-1])))
        good=[(s,v) for s,v in votes if v>=.88 and RAW.fullmatch(s)]
        return len([v for s,v in good if s==expected])>=2 and max([v for s,v in good if s==expected],default=0)>=.94 and all(s==expected for s,v in good)

def accept(core,data,image,t,a,b,shape,polygon,ctx,reader,witness):
    """Return (new row, reason). No structural invention or partial rows."""
    from engineering_rules import parse_annotation
    raw=norm(a.get('r'))
    if a.get('complete') is not True or type(a.get('quantity')) is not int or a['quantity']!=1 or a.get('reference') is not False or a.get('basic') is not False or 'fit' not in a or a['fit'] is not None:return None,'未确认完整单项标注或存在其他未解析属性'
    if a.get('c')!='high' or not RAW.fullmatch(raw):return None,'未完整复读支持的尺寸格式'
    if t.get('raw') and norm(t['raw'])!=raw:return None,'本地候选和模型复读不一致'
    bb=t['bbox_px']
    if not inside(bb,polygon,image.size) or duplicate(bb,data['items']+evidence_boxes(ctx),core):return None,'位置冲突、超选区或非测量区域'
    e=str(a.get('e') or '')
    if UNCLEAR.search(e) or not re.search(r'箭头|界线|尺寸线',e):return None,'缺少明确尺寸线依据'
    ends=a.get('ends')
    if not isinstance(ends,list) or len(ends)!=2 or any(not isinstance(s,str) or not END.fullmatch(s) or not NOUN.search(s) or UNCLEAR.search(s) or not any(n in e for n in NOUN.findall(s)) for s in ends):return None,'两端对象未明确'
    if any(s in ('轮廓','端面','中心','边缘','中心线','轴线','孔','槽') for s in ends):return None,'测量对象过于笼统'
    # For now only simple linear/diameter dimensions with independently detected paired arrows.
    unit=ctx.get('unit')
    if unit not in ('mm','in'):return None,'原图单位不明确'
    p=parse_annotation(raw,context='dimension',unit=unit)
    if p['status']!='parsed' or p['type'] not in ('长度','直径') or p.get('fit') or p.get('reference') or p.get('basic') or p.get('limit_mode') or p.get('value') is None or Decimal(p['value'])<=0:return None,'类型或结构字段不完整'
    # Do not auto-enroll if any extra ink/annotation could mean this is a partial callout.
    # Nearby separate OCR fragments can be a count, stacked deviation, or suffix;
    # decline rather than treating an isolated nominal as a complete annotation.
    h=min(bb[2]-bb[0],bb[3]-bb[1])
    for l in ctx.get('ocr_lines',[]):
        q=l.get('bbox_px')
        if not q or len(q)!=4:continue
        ov=core.overlap(bb,q)
        if ov>.15:
            # Partially overlapping text that extends beyond the candidate is unsafe.
            if not (bb[0]-2<=q[0]<q[2]<=bb[2]+2 and bb[1]-2<=q[1]<q[3]<=bb[3]+2):return None,'文字框未覆盖完整标注'
        elif gap(bb,q)<.8*h and re.search(r'\d|[±ØΦR°x×+\-()]',str(l.get('text') or '')):
            return None,'附近存在独立公差、数量或其他尺寸片段'
    if not reader(image,bb,t['local_direction']=='竖直',raw):return None,'独立本地局部OCR两次复读未一致'
    tt=dict(t,type='距离')
    points=witness(core,a,tt,b,shape,image,[r['bbox_px'] for r in data['items'] if r.get('bbox_px')]+[bb],polygon)
    if not points:return None,'被测对象点未通过原图及双箭头轴向校验'
    ax=1 if t['local_direction']=='竖直' else 0
    aa=t['missing_axis'];span=abs(aa[ax+2]-aa[ax]);margin=max(6,.10*span)
    if any(abs(v-z)>margin for v,z in zip(sorted(v[ax] for v in points),sorted([aa[ax],aa[ax+2]]))):return None,'实体端点未匹配实际箭头轴'
    for other in data['items']:
        ob=other.get('bbox_px')
        if not ob:continue
        # Another label on the same dimension axis band is too ambiguous to add.
        h=min(bb[2]-bb[0],bb[3]-bb[1])
        oc=[(ob[0]+ob[2])/2,(ob[1]+ob[3])/2]
        if min(aa[ax],aa[ax+2])<=oc[ax]<=max(aa[ax],aa[ax+2]) and abs(oc[1-ax]-(bb[1-ax]+bb[3-ax])/2)<.8*h:return None,'相同尺寸线附近已有尺寸记录'
    p['quantity']=1
    if p['type']=='直径':
        if not all(re.search(r'孔|圆柱|内壁|外壁|外圆|内圆',s) for s in ends):return None,'直径对象不明确'
        feature=ends[0]+'与'+ends[1]+'之间的直径'
    else:
        p['type']='距离';feature=ends[0]+'与'+ends[1]+'之间的'+t['local_direction']+'距离'
    p['feature']=feature
    from engineering_rules import describe
    desc='图示'+describe(p).removeprefix('共1处，')
    p['description']=desc
    rid=t['id']
    row=dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(bb),bbox_scope='whole_annotation',raw_texts=[raw],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=['双箭头证据与局部复读一致；自动补漏，未人工验收'],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[],evidence={'hybrid_missing_h029':{'raw':raw,'axis_px':t['missing_axis'],'ends':ends,'points_px':points,'model_evidence':e,'local_ocr_agrees':True}})
    return row,None

def finish_numbering(data,ai,image,bubble,locate,include_reference,start,page=1,page_count=1,explicit_start=None):
    """Dry-run the two local placement passes before exposing recovered rows."""
    new={r['id'] for r in ai['missing_recovered']}
    existing=[r for r in data['items'] if r['id'] not in new]
    candidates=[r for r in data['items'] if r['id'] in new]
    allowed=[]; rejected={}
    def preview(rows):
        trial=dict(data,items=copy.deepcopy(rows))
        actual=start
        if page_count>1:
            from number_finish import page_number_start
            actual=page_number_start(page,page_count,start,explicit_start,len(rows))
        b,_,_=bubble.build(trial,image,include_reference,actual)
        b,_,_=locate.refine(b,image)
        b,_,_=bubble.build(b,image,include_reference,actual)
        return {r['id'] for r in b['items'] if r.get('number_kind') in ('new_preview','original','reference_only') and r.get('display_number')}
    try:
        base=preview(existing)
        for r in candidates:
            try:
                now=preview(existing+allowed+[r])
                if base|{z['id'] for z in allowed}|{r['id']} <= now:allowed.append(r)
                else:rejected[r['id']]='新气泡不能独立落位或妨碍原有编号'
            except Exception as exc:rejected[r['id']]='编号预检失败：'+type(exc).__name__
    except Exception as exc:
        rejected={r['id']:'编号预检失败：'+type(exc).__name__ for r in candidates}
    data['items']=existing+allowed
    data.setdefault('counts',{})['total']=len(data['items'])
    counted={r['id'] for r in allowed}
    for record in ai['missing_recovered']:
        ident=record['id']
        if ident in counted:record['status']='已采纳，局部气泡预检通过（未人工验收）'
        else:
            record['status']='未采纳：'+rejected.get(ident,'编号未确认')
            ai.setdefault('missing_candidates',[]).append(record)
    ai['missing_recovered']=[r for r in ai['missing_recovered'] if r['id'] in counted]
    for q in list(ai['accepted_details']):
        if q['id'] not in new or q['id'] in counted:continue
        ai['accepted_details'].remove(q);q['not_applied_reason']=rejected.get(q['id'],'编号未确认');ai['proposals'].append(q)
        ai['accepted_count']-=1
        for call in ai['calls']:
            if q['id'] in call['accepted']:call['accepted'].remove(q['id'])
    ai['missing_recovered_count']=len(counted)
