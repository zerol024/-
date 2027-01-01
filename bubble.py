# -*- coding: utf-8 -*-
"""C8: local numbered drawing preview, using C7 results and C6 image identity."""
import argparse, copy, csv, hashlib, json, math, os, re, statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from PIL import Image, ImageDraw, ImageFont, ImageOps
from engineering_rules import display_fields, GDT

ROOT=Path(__file__).resolve().parent
VERSION='V1.4.5-C8.1'
NOTE='识别结果供工程核对使用。'


def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def reset_confirmation_state(data):
    """Clear historical confirmation state; never read stored answers."""
    for item in data.get('items',[]):
        for k in ('human_confirmed','manual_confirmation'):item.pop(k,None)
        item['inspection_confirmed']=False
        if item.get('review_state')=='人工已确认':item['review_state']='未复核'
        review=bool(item.get('preview_rule_status')=='review' or item.get('preview_warnings') or item.get('errors') or item.get('status') in ('review','error'))
        item['needs_human_review']=review
    data['human_confirmed_count']=0
    return 0


def box(b,w,h):
    if not isinstance(b,(list,tuple)) or len(b)!=4:return None
    try:x,y,X,Y=map(float,b)
    except (ValueError,TypeError):return None
    return (x,y,X,Y) if 0<=x<X<=w and 0<=y<Y<=h else None

def overlap(a,b):return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]
def inflate(b,p):return (b[0]-p,b[1]-p,b[2]+p,b[3]+p)
def inside(p,b):return b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3]
def font(size):
    for name in ('arial.ttf','DejaVuSans.ttf','LiberationSans-Regular.ttf'):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    try:return ImageFont.load_default(size=size)
    except TypeError:return ImageFont.load_default()

def line_points(a,b):
    n=max(1,int(math.dist(a,b)))
    return [(round(a[0]+(b[0]-a[0])*i/n),round(a[1]+(b[1]-a[1])*i/n)) for i in range(n+1)]

def place(gray,b,r,obstacles,used_lines,prefer=None):
    w,h=gray.size; cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
    # Candidate positions around the actual annotation, not around the view centre.
    candidates=[]; preferred=[]; pix=gray.load()
    # For rotated labels and stacked deviations the rectangular box has empty corners.
    # Aim at actual dark pixels within the target annotation instead.
    ink_points=[(x,y) for y in range(max(0,math.ceil(b[1])),min(h,math.floor(b[3])+1),2) for x in range(max(0,math.ceil(b[0])),min(w,math.floor(b[2])+1),2) if pix[x,y]<150]
    if not ink_points:return None
    for j in range(5):
        dist=r*(1.65+j*.85)
        for k in range(16):
            ang=2*math.pi*k/16; dx=math.cos(ang);dy=math.sin(ang)
            x=round(cx+dx*((b[2]-b[0])/2+dist));y=round(cy+dy*((b[3]-b[1])/2+dist))
            circle=(x-r-3,y-r-3,x+r+3,y+r+3)
            if circle[0]<1 or circle[1]<1 or circle[2]>=w-1 or circle[3]>=h-1:continue
            if any(overlap(circle,o) for o in obstacles):continue
            hist=gray.crop(tuple(map(int,circle))).histogram(); ink=sum(hist[:225])/max(1,sum(hist))
            if ink>.012:continue
            # Line ends immediately outside the text box; never points to a nearby dimension.
            tx,ty=min(ink_points,key=lambda p:(p[0]-x)**2+(p[1]-y)**2);length=math.hypot(tx-x,ty-y)
            if length<r+max(7,r*.33):continue
            ux=(tx-x)/length;uy=(ty-y)/length
            a=(round(x+ux*r),round(y+uy*r));end=(round(tx-ux*4),round(ty-uy*4))
            pts=line_points(a,end)
            if any(inside(p,o) for p in pts for o in obstacles if o!=b):continue
            if any(p in used_lines for p in pts):continue
            dark=sum(pix[px,py]<180 for px,py in pts if 0<=px<w and 0<=py<h)/max(1,len(pts))
            if dark>.12:continue
            item=(length+dark*100+ink*250,x,y,a,end,pts,circle)
            candidates.append(item)
            # For leadered thread callouts, prefer a clear position below-left of
            # the German annotation text, where the leader exits toward the hole.
            if prefer=='left_below' and dx < -.85 and dy > .20:
                preferred.append(item)
    pool=preferred if preferred else candidates
    return min(pool,key=lambda t:t[0]) if pool else None


def place_m8_callout(gray,b,r,obstacles,used_lines):
    """Place the M8 bubble beside the leader junction, not beneath the text run."""
    w,h=gray.size
    # The German M8 note uses an underlined text run whose diagonal leader
    # leaves from its lower-left corner. Use that junction as the target.
    anchor=(round(b[0]),round(b[3]))
    pix=gray.load()
    choices=[]
    offsets=[(.5,1.8),(.8,2.0),(1.0,2.0),(.8,1.5),(1.5,2.0),(2.0,2.0)]
    for ox,oy in offsets:
        x=round(b[0]-ox*r);y=round(b[3]+oy*r)
        circle=(x-r-3,y-r-3,x+r+3,y+r+3)
        if circle[0]<1 or circle[1]<1 or circle[2]>=w-1 or circle[3]>=h-1:
            continue
        if any(overlap(circle,o) for o in obstacles):
            continue
        hist=gray.crop(tuple(map(int,circle))).histogram()
        ink=sum(hist[:225])/max(1,sum(hist))
        if ink>.025:
            continue
        length=math.dist((x,y),anchor)
        if length<r+5:
            continue
        ux=(anchor[0]-x)/length;uy=(anchor[1]-y)/length
        a=(round(x+ux*r),round(y+uy*r))
        end=(round(anchor[0]-ux*3),round(anchor[1]-uy*3))
        pts=line_points(a,end)
        if any(inside(p,o) for p in pts for o in obstacles if o!=b):
            continue
        if any(p in used_lines for p in pts):
            continue
        score=length+ink*250
        choices.append((score,x,y,a,end,pts,circle))
    return min(choices,key=lambda t:t[0]) if choices else None

def normalize_quantities(data):
    """A single recognized feature has quantity 1; explicit grouped counts remain unchanged."""
    changed = 0
    for item in data.get('items', []):
        parsed = item.get('parsed')
        if not isinstance(parsed, dict):
            continue
        kind = parsed.get('type')
        if kind and kind not in ('待确认','焊接符号') and parsed.get('quantity') is None:
            parsed['quantity'] = 1
            changed += 1
    return changed


def build(data,image,include_reference=False,start=None):
    d=copy.deepcopy(data)
    normalize_quantities(d)
    w,h=image.size; gray=ImageOps.grayscale(image)
    items=d['items']; ids=[i['id'] for i in items]
    if len(ids)!=len(set(ids)):raise ValueError('尺寸ID重复')
    boxes={i['id']:box(i.get('bbox_px'),w,h) for i in items}
    markers=[]; reserved=set(); source_counts=Counter()
    for i in items:
        n=i.get('source_number'); e=(i.get('evidence') or {}).get('numbering') or {}
        if n is not None:
            if not re.fullmatch(r'[0-9]+',str(n)):raise ValueError('原图编号不是数字，需人工核对')
            reserved.add(int(n));source_counts[int(n)]+=1
            for m in (e.get('pdf_numbers') or [])+(e.get('ocr_numbers') or []):
                if re.fullmatch(r'[0-9]+',str(m)):reserved.add(int(m))
        b=box(e.get('bbox_px'),w,h)
        if b:markers.append(b)
    nxt=max(max(reserved,default=0)+1,start or 1)
    obstacles=list(dict.fromkeys([b for b in boxes.values() if b]+markers));used_lines=set()
    canvas=image.copy();draw=ImageDraw.Draw(canvas)
    heights=[min(b[2]-b[0],b[3]-b[1]) for b in boxes.values() if b]
    radius=max(12,round(min(min(w,h)*.035,max(min(w,h)*.009,(statistics.median(heights) if heights else 25)*.55))))
    # Inspection candidates use visual reading order. Reference dimensions are
    # listed after inspection candidates so their sequence remains explicit
    # (but they do not receive a drawing bubble unless include_reference=True).
    def order_key(item):
        isref=item.get('inspection_role')=='reference' or item.get('parsed',{}).get('reference') is True
        b=boxes[item['id']]
        return (1 if isref else 0, b[1] if b else h, b[0] if b else w)
    ordered=sorted(items,key=order_key)
    for i in ordered:
        confirmed = bool(i.get('inspection_confirmed') is True or i.get('human_confirmed') is True)
        review_flag = bool(
            i.get('preview_rule_status') == 'review'
            or i.get('preview_warnings')
            or i.get('errors')
            or i.get('status') in ('review', 'error')
        )
        i.update(display_number=None,number_kind='pending',bubble=None,draw_new=False,
                 needs_human_review=(review_flag and not confirmed),inspection_confirmed=confirmed)
        b=boxes[i['id']];n=i.get('source_number');p=i['parsed'];isref=i.get('inspection_role')=='reference' or p.get('reference') is True
        e=(i.get('evidence') or {}).get('numbering') or {}
        if i.get('status')=='excluded':i['number_kind']='excluded';continue
        if n is not None:
            i['display_number']=str(n);i['number_kind']='original' if source_counts[int(n)]==1 and not any('模型编号建议与本地关联不同' in str(x) for x in i.get('preview_warnings',[])) else 'original_conflict'
            continue
        if isref and not include_reference:
            if b and p.get('value') is not None and p.get('type')!='待确认':
                i['display_number']=str(max(nxt,1))
                i['number_kind']='reference_only'
                nxt+=1
            else:
                i['number_kind']='reference_only'
            continue
        if (i.get('evidence') or {}).get('number_finish_h004'):
            i['number_reason']='独立标注补号等待追加绘制';continue
        if not b or i.get('bbox_scope') not in ('whole_annotation','whole_frame','sub_annotation'):
            i['number_reason']='缺少独立定位框，暂不补号';continue
        if i.get('errors') or '异常' in i.get('review_state','') or p.get('value') is None or p.get('type')=='待确认':
            i['number_reason']='尺寸规则或数值未确定，暂不补号';continue
        if any(boxes[j['id']]==b for j in items if j['id']!=i['id']):i['number_reason']='多个指标共用定位框，暂不补号';continue
        # Do not invent a new marker when upstream sees an unresolved original marker.
        if e.get('status') not in (None,'proposed_new'):
            i['number_reason']='原图编号关联尚未确定';continue
        num=max(nxt,1);label=str(num);f=font(max(12,round(radius*1.2)))
        tb=draw.textbbox((0,0),label,font=f);r=max(radius,math.ceil((tb[2]-tb[0])/2+4))
        raw_text=' '.join(i.get('raw_texts') or []).lower()
        thread_callout = p.get('type')=='螺纹' and re.search(r'\bm\s*\d+(?:[.,]\d+)?\b',raw_text) and ('gewinde' in raw_text or '螺纹' in raw_text or 'thread' in raw_text)
        choice=place_m8_callout(gray,b,r,obstacles,used_lines) if thread_callout else None
        if choice is None: choice=place(gray,b,r,obstacles,used_lines)
        if not choice:i['number_reason']='未找到足够清晰的气泡位置';continue
        _,x,y,a,end,pts,rect=choice
        color=(195,28,34);stroke=max(2,round(r*.075))
        draw.line([a,end],fill=color,width=stroke)
        draw.ellipse((x-r,y-r,x+r,y+r),fill='white',outline=color,width=stroke)
        draw.text((x-(tb[0]+tb[2])/2,y-(tb[1]+tb[3])/2),label,font=f,fill=color)
        i.update(display_number=label,number_kind='new_preview',bubble={'center_px':[x,y],'radius_px':r,'leader_end_px':list(end),'leader_start_px':list(a)},draw_new=True)
        nxt=num+1;obstacles.append(rect);used_lines.update(pts)
    # C12.22 pale anchor fallback
    _fill_pale_pending = _section_pale_bubble().fill_pending
    nxt=_fill_pale_pending(items,boxes,gray,draw,radius,nxt,obstacles,used_lines,font)
    from number_finish import append_preview_bubbles
    nxt=append_preview_bubbles(items,boxes,gray,draw,radius,nxt,obstacles,used_lines,font)
    counts=Counter(i['number_kind'] for i in items); d.update(version=VERSION,counts={'total':len(items),**counts},api_tokens=0,note=NOTE)
    # Preserve original row order in JSON; table sorted by number with pending rows after.
    check=image.copy(); cd=ImageDraw.Draw(check)
    for i in items:
        b=boxes[i['id']]
        if b:cd.rectangle(b,outline=(25,145,80) if i['number_kind'] in ('original','new_preview') else (225,145,20),width=max(2,radius//12))
    reset_confirmation_state(d)
    return d,canvas,check

def write_selection(full, selected, image, root, polygon=None, *, reserved=(), page=1, start=None):
    """Preserve source numbers/coordinates; allocate only selected new labels."""
    from document_numbering import allocate
    d=copy.deepcopy(full); d['items']=copy.deepcopy(selected)
    # Reserve true original labels from the available page evidence, never
    # previously generated labels for dimensions outside the selection.
    originals=list(reserved)
    for item in full['items']:
        if item.get('source_number') is not None:originals.append(item['source_number'])
        if item.get('number_kind') in ('original','original_conflict'):
            originals.append(item.get('display_number'))
    page_allocation=copy.deepcopy(d.get('document_numbering',{}))
    _,d=allocate([(page,d,originals)],minimum=start or 1,
                 policy='selection_fill_gaps' if start is None else 'selection_explicit_start')[0]
    d['page_numbering_before_selection']=page_allocation
    ids={i['id'] for i in d['items']}
    d['counts']={'total':len(ids),**Counter(i['number_kind'] for i in d['items'])}
    d['selection_filter']={'full_count':len(full['items']),'selected_count':len(ids),
                           'coordinate_system':'original_page_pixels','numbering':d['document_numbering']['policy'],
                           'number_changes':copy.deepcopy(d['document_number_changes'])}
    d['location_attempts']=[a for a in d.get('location_attempts',[]) if set(a.get('ids',[]))<=ids]
    d['number_changes']=[a for a in d.get('number_changes',[]) if a.get('id') in ids]
    d['located_count']=sum(bool(i.get('location_evidence')) for i in d['items'])
    reset_confirmation_state(d)
    polygon=polygon or [(0,0),(image.width,0),(image.width,image.height),(0,image.height)]
    left,top=math.floor(min(x for x,y in polygon)),math.floor(min(y for x,y in polygon))
    right,bottom=math.ceil(max(x for x,y in polygon)),math.ceil(max(y for x,y in polygon))
    W,H=right-left,bottom-top
    mask=Image.new('L',(W,H),0)
    ImageDraw.Draw(mask).polygon([(x-left,y-top) for x,y in polygon],fill=255)
    crop=Image.composite(image.crop((left,top,right,bottom)).convert('RGB'),Image.new('RGB',(W,H),'white'),mask)
    canvas=crop.copy(); check=crop.copy()
    draw=ImageDraw.Draw(canvas); cd=ImageDraw.Draw(check); gray=ImageOps.grayscale(crop)
    def local(b):
        if not b or len(b)!=4:return None
        x,y,X,Y=b
        q=(max(0,x-left),max(0,y-top),min(W,X-left),min(H,Y-top))
        return q if q[2]>q[0] and q[3]>q[1] else None
    def translated(b):return (b[0]-left,b[1]-top,b[2]-left,b[3]-top)
    def fits(q):
        return 0<=q[0] and 0<=q[1] and q[2]<=W and q[3]<=H
    def shown(q):
        if not fits(q):return False
        return mask.crop(tuple(map(round,q))).getextrema()==(255,255)
    boxes={i['id']:local(i.get('bbox_px')) for i in d['items']}
    obstacles=[b for b in boxes.values() if b];used=set();overflow=[]
    for i in d['items']:
        b=boxes[i['id']]
        if b:
            i['preview_bbox_px']=list(b)
            cd.rectangle(b,outline=(25,145,80) if i['number_kind'] in ('original','new_preview') else (225,145,20),width=2)
        if not b or not i.get('display_number'):continue
        mark=i.get('bubble')
        inherited=i.get('number_kind') in ('original','original_conflict')
        if inherited:
            orig=(i.get('evidence') or {}).get('numbering',{}).get('bbox_px')
            if not orig or shown(translated(orig)):continue
        elif i.get('number_kind')!='new_preview' or not mark:continue
        label=str(i['display_number'])
        # Leave an original bubble visible if possible; redraw only the presentation
        # when its original marker lies outside the selected image.
        radius=float(mark['radius_px']) if mark else max(10,min(W,H)*.025)
        r=max(9,min(round(radius),max(9,min(W,H)//8)))
        f=font(max(12,round(r*1.2)));tb=draw.textbbox((0,0),label,font=f)
        r=max(r,math.ceil((tb[2]-tb[0])/2+4))
        choice=None
        if mark:
            x,y=mark['center_px'];x-=left;y-=top
            a=tuple(v-o for v,o in zip(mark['leader_start_px'],(left,top)))
            e=tuple(v-o for v,o in zip(mark['leader_end_px'],(left,top)))
            q=(x-r-2,y-r-2,x+r+2,y+r+2)
            if r==round(radius) and fits(q) and fits((min(a[0],e[0]),min(a[1],e[1]),max(a[0],e[0]),max(a[1],e[1]))) and not any(overlap(q,o) for o in obstacles):
                choice=(x,y,a,e,line_points(a,e),q)
        if choice is None:
            pick=place(gray,b,r,obstacles,used)
            if pick:choice=pick[1:]
        if choice is None:
            # A cropped view can be too tight for full-page placement's strict
            # clearance. Search nearby blank space before using a white gutter.
            # Keep annotation boxes protected and prefer the shortest leader.
            cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            options=[]
            for rr in dict.fromkeys([r,max(9,round(r*.85))]):
                for ring in (1.4,2.2,3.2,4.5,6.0):
                    for k in range(24):
                        angle=k*math.pi/12;dx,dy=math.cos(angle),math.sin(angle)
                        x=round(cx+dx*((b[2]-b[0])/2+rr*ring))
                        y=round(cy+dy*((b[3]-b[1])/2+rr*ring))
                        q=(x-rr-2,y-rr-2,x+rr+2,y+rr+2)
                        if not fits(q) or any(overlap(q,o) for o in obstacles):continue
                        hist=gray.crop(tuple(map(round,q))).histogram()
                        ink=sum(hist[:200])/max(1,sum(hist))
                        if ink>.075:continue
                        tx=max(b[0],min(x,b[2]));ty=max(b[1],min(y,b[3]))
                        L=math.hypot(tx-x,ty-y)
                        if L<=rr+1:continue
                        a=(round(x+(tx-x)*rr/L),round(y+(ty-y)*rr/L))
                        e=(round(tx),round(ty));pts=line_points(a,e)
                        crosses=sum(any(inside(v,o) for o in obstacles if o!=b) for v in pts)
                        if crosses>0:continue
                        overlap_count=sum(v in used for v in pts)
                        dark=sum(gray.getpixel(v)<170 for v in pts if 0<=v[0]<W and 0<=v[1]<H)
                        options.append((L+ink*170+dark*1.5+overlap_count*3+(r-rr)*2,rr,x,y,a,e,pts,q))
                    if options:break
            if options:
                _,r,x,y,a,e,pts,q=min(options,key=lambda x:x[0])
                f=font(max(12,round(r*1.2)));tb=draw.textbbox((0,0),label,font=f)
                choice=(x,y,a,e,pts,q)
        if choice is None:
            overflow.append((i,b,r,label));continue
        x,y,a,e,pts,q=choice
        color=(195,28,34);stroke=max(2,round(r*.075))
        draw.line([a,e],fill=color,width=stroke)
        draw.ellipse((x-r,y-r,x+r,y+r),fill='white',outline=color,width=stroke)
        draw.text((x-(tb[0]+tb[2])/2,y-(tb[1]+tb[3])/2),label,font=f,fill=color)
        obstacles.append(q);used.update(pts)
        i['preview_bubble']={'center_px':[x,y],'radius_px':r,'leader_start_px':list(a),'leader_end_px':list(e)}
    # In a very tight selection, keep all identifiers visible in a white gutter
    # (never reveal pixels outside the selected original drawing).
    if overflow:
        overflow.sort(key=lambda z:(z[1][1]+z[1][3])/2)
        R=max(z[2] for z in overflow); step=2*R+8
        newsize=(W+2*R+18,max(H,step*len(overflow)+8))
        def extend(im):
            out=Image.new('RGB',newsize,'white');out.paste(im,(0,0));return out
        canvas,check=extend(canvas),extend(check);draw=ImageDraw.Draw(canvas)
        for j,(i,b,r,label) in enumerate(overflow):
            x,y=W+R+9,4+R+j*step
            f=font(max(12,round(r*1.2)));tb=draw.textbbox((0,0),label,font=f)
            a=(x-r,y);e=((b[0]+b[2])/2,(b[1]+b[3])/2)
            draw.line([a,e],fill=(195,28,34),width=2)
            draw.ellipse((x-r,y-r,x+r,y+r),fill='white',outline=(195,28,34),width=2)
            draw.text((x-(tb[0]+tb[2])/2,y-(tb[1]+tb[3])/2),label,font=f,fill=(195,28,34))
            i['preview_bubble']={'center_px':[x,y],'radius_px':r,'leader_start_px':list(a),'leader_end_px':list(e)}
    d['selection_filter'].update(preview_origin_px=[left,top],crop_size_px=[W,H],preview_size_px=list(canvas.size),
                                 preview_coordinate_system='crop_local_pixels',overflow_bubbles=len(overflow))
    return write(d,canvas,check,root),d


def write(d,canvas,check,root):
    folder=Path(root)/(Path(d['image_name']).stem+'_'+datetime.now().strftime('%H%M%S')+'_'+uuid4().hex[:4]);folder.mkdir(parents=True)
    save(folder/'result.json',d);save(folder/'summary.json',{**d['counts'],'human_confirmed':d.get('human_confirmed_count',0)});canvas.save(folder/'bubble.png');check.save(folder/'check.png')
    headers=['序号','类型','值','上公差','下公差','数量','描述','编号状态','复核状态']
    labels={'original':'原图编号','original_conflict':'原图编号待核对','new_preview':'新增预览编号','pending':'暂不编号','reference_only':'参考记录','excluded':'排除'}
    def values(i):
        p=i['parsed'];t,v=display_fields(p)
        if p.get('type') in GDT.values() and v is not None:
            # The value column carries the complete tolerance-frame notation;
            # the description separately explains the engineering meaning.
            try:
                if p.get('zone') == 'diameter':
                    v = 'Ø' + format(float(p.get('value')), '.2f')
            except (TypeError, ValueError):
                pass
            mods=''.join(p.get('modifiers') or [])
            datums=' '.join(p.get('datums') or [])
            if mods:
                v=str(v)+(mods if mods.startswith(('Ⓜ','Ⓛ','Ⓡ')) else ' '+mods)
            if datums:v=str(v)+' | '+datums
        review_label = '人工已确认' if i.get('inspection_confirmed') or i.get('human_confirmed') else ('待复核' if i.get('needs_human_review') or i.get('preview_rule_status') == 'review' or i.get('preview_warnings') else '规则通过')
        return [i['display_number'],t,v,p.get('upper_deviation'),p.get('lower_deviation'),p.get('quantity'),i['description'],labels[i['number_kind']]+('：'+i['number_reason'] if i.get('number_reason') else ''),review_label]
    def fmt(x):return str(x if x is not None else '—').replace('|','\\|').replace('\n',' ')
    rows=sorted((i for i in d['items'] if i['number_kind']!='excluded'),key=lambda i:(i['display_number'] is None,int(i['display_number'] or 0)))
    with (folder/'table.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f);cw.writerow(headers+['参考尺寸']);cw.writerows(values(i)+[i.get('inspection_role')=='reference'] for i in rows)
    lines=['# 编号尺寸表（预览）',NOTE]
    for ref,title in [(False,'检测指标候选'),(True,'参考尺寸')]:
        lines+=['','## '+title,'| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]
        lines+=['| '+' | '.join(map(fmt,values(i)))+' |' for i in rows if (i.get('inspection_role')=='reference')==ref]
    (folder/'table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return folder





# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 pale_bubble.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_pale_bubble():
    """Conservative fallback for faint annotation anchors; never alters source images."""
    import math
    import numpy as np

    def place(gray,b,r,obstacles,used_lines,prefer=None,extended=False):
        w,h=gray.size; x0,y0,x1,y1=b;cx=(x0+x1)/2;cy=(y0+y1)/2
        xlo,ylo=max(0,math.floor(x0)),max(0,math.floor(y0));xhi,yhi=min(w,math.ceil(x1)),min(h,math.ceil(y1))
        patch=np.asarray(gray.crop((xlo,ylo,xhi,yhi)))
        if patch.size<6:return None
        # Even faint glyphs must contain measurable, spatially localized ink.
        yy,xx=np.where(patch<min(245,float(np.percentile(patch,15))+12))
        if len(xx)<3:return None
        points=list(zip((xx+xlo).tolist(),(yy+ylo).tolist()))
        if len(points)>700:points=points[::math.ceil(len(points)/700)]
        pix=gray.load();choices=[]
        def overlap(a,b):return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]
        def inside(p,b):return b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3]
        for j in range(9,23) if extended else range(9):
            dist=r*(1.55+j*.65)
            for k in range(64 if extended else 32):
                ang=2*math.pi*k/32;dx,dy=math.cos(ang),math.sin(ang)
                x=round(cx+dx*((x1-x0)/2+dist));y=round(cy+dy*((y1-y0)/2+dist))
                rect=(x-r-3,y-r-3,x+r+3,y+r+3)
                if rect[0]<1 or rect[1]<1 or rect[2]>=w-1 or rect[3]>=h-1 or any(overlap(rect,o) for o in obstacles):continue
                # Check full bubble square, keeping the original limit for drawing ink.
                hist=gray.crop(rect).histogram();ink=sum(hist[:225])/max(1,sum(hist));faint=sum(hist[:245])/max(1,sum(hist))
                if ink>.012 or faint>.025:continue
                tx,ty=min(points,key=lambda p:(p[0]-x)**2+(p[1]-y)**2);length=math.hypot(tx-x,ty-y)
                if length<r+max(7,r*.33):continue
                ux,uy=(tx-x)/length,(ty-y)/length
                a=(round(x+ux*r),round(y+uy*r));end=(round(tx-ux*4),round(ty-uy*4))
                n=max(1,math.ceil(math.dist(a,end)));pts=[(round(a[0]+(end[0]-a[0])*i/n),round(a[1]+(end[1]-a[1])*i/n)) for i in range(n+1)]
                if any(inside(p,o) for p in pts for o in obstacles if tuple(o)!=tuple(b)):continue
                if any(p in used_lines for p in pts):continue
                dark=sum(pix[px,py]<180 for px,py in pts)/max(1,len(pts))
                faint_line=sum(pix[px,py]<225 for px,py in pts)/max(1,len(pts))
                if dark>.12 or faint_line>.18:continue
                score=length+100*dark+70*faint_line+250*ink
                choices.append((score,x,y,a,end,pts,rect))
            # Favor nearby bubbles and bound search time.
            if choices and j>=2:break
        return min(choices,key=lambda t:t[0]) if choices else None

    def fill_pending(items,boxes,gray,draw,radius,nxt,obstacles,used_lines,font):
        """Second pass: preserve existing numbers/positions, append new preview bubbles."""
        for i in items:
            if i.get('number_kind')!='pending' or i.get('number_reason')!='未找到足够清晰的气泡位置':continue
            b=boxes.get(i['id'])
            if not b or i.get('errors') or i.get('source_number') is not None:continue
            label=str(nxt);f=font(max(12,round(radius*1.2)));tb=draw.textbbox((0,0),label,font=f)
            r=max(radius,math.ceil((tb[2]-tb[0])/2+4));choice=place(gray,b,r,obstacles,used_lines)
            if not choice:
                # Dense drawing: try a modestly smaller readable bubble only
                # when the same clear-background and leader checks still pass.
                f2=font(max(12,round(radius*.95)));tb2=draw.textbbox((0,0),label,font=f2)
                r2=max(10,round(radius*.78),math.ceil((tb2[2]-tb2[0])/2+3))
                if r2<r:
                    choice=place(gray,b,r2,obstacles,used_lines)
                    if choice:r,f,tb=r2,f2,tb2
            if not choice:
                # Only retry failed placements. Extend the radial search while
                # retaining the exact original ink, obstacle and leader checks.
                choice=place(gray,b,r,obstacles,used_lines,extended=True)
                if not choice and r2<r:
                    choice=place(gray,b,r2,obstacles,used_lines,extended=True)
                    if choice:r,f,tb=r2,f2,tb2
            if not choice:continue
            _,x,y,a,end,pts,rect=choice;color=(195,28,34);stroke=max(2,round(r*.075))
            draw.line([a,end],fill=color,width=stroke)
            draw.ellipse((x-r,y-r,x+r,y+r),fill='white',outline=color,width=stroke)
            draw.text((x-(tb[0]+tb[2])/2,y-(tb[1]+tb[3])/2),label,font=f,fill=color)
            i.update(display_number=label,number_kind='new_preview',bubble={'center_px':[x,y],'radius_px':r,'leader_end_px':list(end),'leader_start_px':list(a)},draw_new=True)
            i.pop('number_reason',None)
            nxt+=1;obstacles.append(rect);used_lines.update(pts)
        return nxt
    return _MergedNamespace(**locals())


# ===== 原 locate.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_locate():
    """C9: split verified compound-hole text rows into candidate sub-boxes, then redraw locally."""
    import argparse, copy, json, math, re
    from collections import defaultdict
    from pathlib import Path
    from decimal import Decimal, InvalidOperation
    from PIL import Image, ImageOps
    import bubble

    ROOT=Path(__file__).resolve().parent
    VERSION='V1.4.5-C9'
    PAIR_TYPES={('主孔直径','主孔深度'),('沉孔直径','沉孔深度')}
    NUM=r'[0-9]+(?:[.,][0-9]+)?'
    ROW=re.compile(r'^(?:(?P<qty>[0-9]+)\s*[xX×]\s*)?(?P<cb>⌴\s*)?[Ø⌀Φφ∅]\s*(?P<dia>'+NUM+r')\s*[↧↓]\s*(?P<depth>'+NUM+r')$')

    def number(x):
        return Decimal(str(x).replace(',','.'))

    def glyph_runs(gray,b):
        x,y,X,Y=map(int,(math.floor(b[0]),math.floor(b[1]),math.ceil(b[2]),math.ceil(b[3])))
        c=gray.crop((x,y,X,Y)); w,h=c.size; p=c.load()
        # Strict horizontal, clean text only. A column needs at least two dark pixels.
        if h<12 or w<3*h or w>25*h:return None
        runs=[]
        for j in range(w):
            if sum(p[j,k]<150 for k in range(h))>=2:
                if runs and runs[-1][1]==j:runs[-1][1]=j+1
                else:runs.append([j,j+1])
        return (x,y,X,Y),runs

    def split_pair(gray,items,b):
        """Require matching reviewed text, matching values, expected glyph count and clear separators.
    This is geometric alignment, not independent character recognition."""
        bytype={i['parsed']['type']:i for i in items}
        kinds=tuple(next((k for k in bytype if k==t),None) for t in ('主孔直径','主孔深度'))
        if None in kinds:kinds=('沉孔直径','沉孔深度')
        if set(bytype)!=set(kinds):return None,'不支持的子指标组合'
        dia,dep=[bytype[k] for k in kinds]
        if any(i.get('source_number') is not None or i.get('errors') or i.get('status')=='excluded' for i in items):return None,'已有编号或规则异常，不拆框'
        if any((i.get('review_suggestion') or {}).get('action') not in ('keep','correct') for i in items):return None,'缺少已返回的符号复核证据'
        suggestions=[(i.get('review_suggestion') or {}).get('raw_text','').strip() for i in (dia,dep)]
        if suggestions[0]!=suggestions[1]:return None,'复核文字不一致'
        m=ROW.fullmatch(suggestions[0]);
        if not m:return None,'标注格式不属于支持的水平复合孔'
        if (kinds[0]=='沉孔直径')!=bool(m['cb']):return None,'沉孔符号与类型不一致'
        if m['qty'] and m['cb']:return None,'带数量的沉孔前缀暂不处理'
        try:
            if any(number(m[k])!=number(i['parsed']['value']) for k,i in [('dia',dia),('depth',dep)]):return None,'复核文字与数值不一致'
            if m['qty'] and any(int(m['qty'])!=int(i['parsed']['quantity']) for i in items):return None,'数量不一致'
            # Original OCR may miss symbols but must agree on all numeric tokens in order.
            expected=[number(v) for v in ([m['qty']] if m['qty'] else [])+[m['dia'],m['depth']]]
            for i in items:
                raw=' '.join(i.get('raw_texts') or [])
                if [number(v) for v in re.findall(NUM,raw)]!=expected:return None,'原始文字数值序列不一致'
        except (InvalidOperation,ValueError,TypeError):return None,'数值格式无效'
        result=glyph_runs(gray,b)
        if not result:return None,'文字区域不满足水平行条件'
        (x,y,X,Y),runs=result; h=Y-y
        prefix=(len(m['qty'])+1 if m['qty'] else 0)+(1 if m['cb'] else 0)+1
        nd,nh=len(m['dia']),len(m['depth']); pos=prefix+nd
        if len(runs)!=prefix+nd+1+nh:return None,'文字像素分段数量不符，不猜测位置'
        # Check expected punctuation/digit silhouettes and clear spaces around depth symbol.
        for txt,offset in ((m['dia'],prefix),(m['depth'],pos+1)):
            for j,ch in enumerate(txt):
                l,r=runs[offset+j];width=r-l
                if ch in ',.':
                    if width>h*.30:return None,'小数符号宽度异常'
                elif not h*.10<=width<=h*.90:return None,'数字宽度异常'
        before=runs[pos][0]-runs[pos-1][1];after=runs[pos+1][0]-runs[pos][1]
        if min(before,after)<max(3,h*.20):return None,'深度符号边界不清晰'
        # Separate the two features at real pixel gaps, including each feature's symbols.
        # Start at the diameter sign, not the quantity or counterbore prefix.
        a=[x+runs[prefix-1][0],y,x+runs[pos-1][1],Y]
        c=[x+runs[pos][0],y,x+runs[-1][1],Y]
        if bubble.overlap(a,c):return None,'子框发生重叠'
        return {dia['id']:a,dep['id']:c},'按原始文字与复核文字一致的数字序列、字符像素间隙定位（待人工核对）'

    def refine(data,image):
        d=copy.deepcopy(data); gray=ImageOps.grayscale(image); groups=defaultdict(list); changes=[]; attempts=[]
        for i in d['items']:
            if i.get('bbox_scope')=='whole_text_group' and (i.get('evidence') or {}).get('group_id'):
                b=bubble.box(i.get('bbox_px'),*image.size)
                if b:groups[((i['evidence']['group_id']),b)].append(i)
        for (group,b),items in groups.items():
            if len(items)!=2 or tuple(sorted(i['parsed']['type'] for i in items)) not in {tuple(sorted(k)) for k in PAIR_TYPES}:
                attempts.append({'group':group,'ids':[i['id'] for i in items],'status':'pending','reason':'非支持的双指标组合'});continue
            boxes,reason=split_pair(gray,items,b)
            if not boxes:
                attempts.append({'group':group,'ids':[i['id'] for i in items],'status':'pending','reason':reason});continue
            # Refuse a candidate box overlapping an unrelated annotation.
            others=[bubble.box(i.get('bbox_px'),*image.size) for i in d['items'] if i['id'] not in boxes]
            if any(bubble.overlap(v,o) for v in boxes.values() for o in others if o):
                attempts.append({'group':group,'ids':list(boxes),'status':'pending','reason':'子框与其他标注重叠'});continue
            for i in items:
                i['location_evidence']={'previous_bbox_px':i['bbox_px'],'previous_bbox_scope':i['bbox_scope'],'method':'review_text_pixel_alignment','reason':reason,'human_confirmed':False}
                i['bbox_px']=boxes[i['id']];i['bbox_scope']='sub_annotation';i['needs_human_review']=True
                changes.append(i['id'])
            attempts.append({'group':group,'ids':list(boxes),'status':'located_preview','reason':reason,'boxes':boxes})
        return d,changes,attempts

    def run(path,ip,output,include_reference=None,start=None):
        data=bubble.load(path)
        accepted_versions = {'V1.4.5-C8', 'V1.4.5-C8.1'}
        if data.get('version') not in accepted_versions:
            raise ValueError('需要 C8/C8.1 版本的 bubble result.json')
        if not data.get('image_sha256') or bubble.sha(ip)!=data['image_sha256']:raise ValueError('原图哈希不匹配，拒绝定位')
        image=Image.open(ip).convert('RGB')
        if list(image.size)!=data['image_size_px']:raise ValueError('原图尺寸不匹配')
        d,changes,attempts=refine(data,image)
        old={i['id']:i.get('display_number') for i in d['items']}
        for i in d['items']:
            for k in ('number_reason','display_number','number_kind','bubble','draw_new'):i.pop(k,None)
        ref=data.get('reference_numbering',False) if include_reference is None else include_reference
        # Existing original numbers remain intact. Preview numbers are regenerated.
        d,canvas,check=bubble.build(d,image,ref,start)
        d.update(version=VERSION,location_input=str(path),location_input_sha256=bubble.sha(path),reference_numbering=ref,location_attempts=attempts,located_count=len(changes),api_tokens=0)
        d['number_changes']=[{'id':i['id'],'before':old[i['id']],'after':i['display_number']} for i in d['items'] if old[i['id']]!=i['display_number']]
        folder=bubble.write(d,canvas,check,output)
        bubble.save(folder/'location.json',{'located_count':len(changes),'attempts':attempts,'number_changes':d['number_changes'],'api_tokens':0})
        print('独立定位预览：',len(changes),'项；仍待定位组合：',sum(a['status']=='pending' for a in attempts))
        print('指标候选：',d['counts']['total'],'继承原编号：',d['counts'].get('original',0),'新增气泡：',d['counts'].get('new_preview',0),'暂不编号：',d['counts'].get('pending',0),'仅参考记录：',d['counts'].get('reference_only',0))
        print('结果目录：',folder);print('API Token: 0。子框为定位预览，未人工确认；未改变原始识别数值。')
        return folder,d
    return _MergedNamespace(**locals())
