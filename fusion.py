# -*- coding: utf-8 -*-
"""Offline PDF/OCR evidence matching. No API, no final measurements or numbering."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import re
import unicodedata
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
VERSION = 'V1.4.5-C2'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def valid(b, size):
    return isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in b) and 0 <= b[0] < b[2] <= size[0] and 0 <= b[1] < b[3] <= size[1]


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None


def norm(s):
    # Formatting only. Never equate O/0/diameter or erase tolerance signs.
    s = unicodedata.normalize('NFC', s)
    s = re.sub(r'(?<=\d),(?=\d)', '.', s)
    return re.sub(r'\s+', '', s).replace('×', 'X').replace('x', 'X').replace('−', '-')


def validate(d, kind):
    size = d.get('image_size_px')
    if not isinstance(size,list) or len(size)!=2 or any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0 for x in size):
        raise ValueError('缺少图像尺寸')
    if kind == 'geometry':
        if d.get('source') != 'geometry' or not all(isinstance(d.get(k),list) for k in ('markers','frames')): raise ValueError('请输入 geometry_result.json')
        return size
    if d.get('source') != kind or not isinstance(d.get('groups'),list) or not d.get('region_version'):
        raise ValueError('请输入对应来源的 region_result.json：'+kind)
    ids=[g['group_id'] for g in d['groups']]
    lines=[i for g in d['groups'] for i in g['source_line_ids']]
    if len(ids)!=len(set(ids)) or len(lines)!=len(set(lines)) or len(lines)!=d['input_line_count']:
        raise ValueError('来源ID不完整或重复')
    return size


def fuse(pdf=None, ocr=None, geometry=None, *, same_page=False):
    sources={k:d for k,d in [('pdf_text_layer',pdf),('ocr',ocr),('geometry',geometry)] if d is not None}
    if not (pdf or ocr): raise ValueError('至少输入一种文字来源')
    sizes=[validate(d,k) for k,d in sources.items()]
    size=sizes[0]
    if any(s!=size for s in sizes): raise ValueError('图像尺寸不一致，不允许直接融合；请用同一原始图像重新提取')
    if len(sources)>1 and not same_page: raise ValueError('请确认各文件来自同一页、同一像素坐标系，再加 --same-page')
    if pdf and ocr and pdf.get('profile')!=ocr.get('profile'): raise ValueError('区域模板不一致，请统一后再融合')
    text_sources={k:d for k,d in sources.items() if k!='geometry'}
    active={}; excluded=[]
    for k,d in text_sources.items():
        for g in d['groups']:
            key=('P' if k=='pdf_text_layer' else 'O')+':'+g['group_id']
            if g['routing'] in ('metadata','notes'):
                excluded.append({'evidence_id':key,'source':k,'group':g})
            else: active[key]=g
    # Spatial edges only; equal numbers on different parts must not match.
    edges=defaultdict(set)
    for p,a in active.items():
        if not p.startswith('P:') or not valid(a.get('bbox_px'),size): continue
        for o,b in active.items():
            if not o.startswith('O:') or not valid(b.get('bbox_px'),size): continue
            x,y=a['bbox_px'],b['bbox_px']
            if intersection(x,y)/min(area(x),area(y)) >= .55:
                edges[p].add(o); edges[o].add(p)
    seen=set(); groups=[]
    for key in active:
        if key in seen: continue
        stack=[key]; component=[]
        while stack:
            k=stack.pop()
            if k in seen: continue
            seen.add(k); component.append(k); stack.extend(sorted(edges[k]-seen))
        component.sort()
        p=[active[k] for k in component if k.startswith('P:')]; o=[active[k] for k in component if k.startswith('O:')]
        pt=[g['assembled_text'] for g in p]; ot=[g['assembled_text'] for g in o]
        agreed=None
        if len(p)==len(o)==1:
            if norm(pt[0])==norm(ot[0]): status='agree'; agreed=pt[0]
            else: status='conflict'
        elif p and o: status='split_match'
        else: status='pdf_only' if p else 'ocr_only'
        boxes=[active[k]['bbox_px'] for k in component if valid(active[k].get('bbox_px'),size)]
        groups.append({'id':f'T{len(groups)+1:03d}','status':status,'agreed_text':agreed,'pdf_text':pt,'ocr_text':ot,'bbox_px':union(boxes),'geometry_ids':[], 'needs_review':True,'evidence':[{'id':k,'group':active[k]} for k in component]})
    # Geometry attachment is containment evidence, not numbering or GD&T recognition.
    shapes=[]
    if geometry:
        profile=next(iter(text_sources.values())).get('profile_regions',[])
        for kind in ('markers','frames'):
            for shape in geometry[kind]:
                b=shape.get('bbox_px'); sid=shape['candidate_id']; links=[]
                if not valid(b,size): route='invalid_box'
                elif any(k in ('title_revision','drawing_border','technical_note') and intersection(b,r)/area(b)>=.95 for k,_,r in profile): route='outside_drawing'
                else:
                    route='candidate'
                    for g in groups:
                        hits=[]
                        for e in g['evidence']:
                            for f in e['group'].get('source_fragments',[]):
                                fb=f.get('bbox_px')
                                if valid(fb,size) and intersection(fb,b)/area(fb)>=.75:
                                    hits.append({'evidence_id':e['id'],'line_id':f['line_id'],'text':f['text']})
                        if hits:
                            links.append({'text_group_id':g['id'],'fragments':hits}); g['geometry_ids'].append(sid)
                shapes.append({'id':sid,'category':kind,'routing':route,'shape':shape,'text_links':links,'needs_review':True})
    assert sum(len(g['evidence']) for g in groups)==len(active)
    return {'version':VERSION,'image_size_px':size,'source_counts':{k:len(d['groups']) for k,d in text_sources.items()},'source_info':{k:{a:v for a,v in d.items() if a not in ('groups','markers','frames')} for k,d in sources.items()},'counts':dict(Counter(g['status'] for g in groups)),'active_evidence_count':len(active),'excluded_evidence_count':len(excluded),'text_groups':groups,'excluded_evidence':excluded,'geometry':shapes,'geometry_counts':dict(Counter(s['routing'] for s in shapes)),'api_tokens':0}


LABEL={'agree':'文字一致','conflict':'文字不一致','split_match':'拆分方式不同/待核对','pdf_only':'仅PDF','ocr_only':'仅OCR'}


def save(result, folder):
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={k:v for k,v in result.items() if k not in ('text_groups','excluded_evidence','geometry','source_info')}
    (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=['# 文字证据融合检查（不是最终检测表）','','|组ID|PDF文字|OCR文字|匹配状态|重叠图形候选|','|---|---|---|---|---|']
    def cell(s): return str(s).replace('|','\\|').replace('\n',' ')
    for g in result['text_groups']:
        rows.append('| '+' | '.join(map(cell,[g['id'],' / '.join(g['pdf_text']) or '—',' / '.join(g['ocr_text']) or '—',LABEL[g['status']],', '.join(g['geometry_ids']) or '—']))+' |')
    rows+=['','## 几何候选（非已确认编号）','','|候选ID|形状|状态|框内文字|','|---|---|---|---|']
    for s in result['geometry']:
        t=' / '.join(f['text'] for l in s['text_links'] for f in l['fragments'])
        rows.append('| '+' | '.join(map(cell,[s['id'],s['shape']['kind'],s['routing'],t or '—']))+' |')
    (folder/'report.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')








# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 annotation_assembler.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_annotation_assembler():
    """V1.4.5-B: conservative spatial assembly of existing PDF/OCR text JSON.
Offline experiment; no API, no OCR rerun, no changes to input or Demo.
"""
    import argparse
    import json
    import math
    import re
    from collections import Counter
    from datetime import datetime
    from pathlib import Path
    from uuid import uuid4
    from engineering_rules import normalize, parse_annotation, VERSION as RULE_VERSION
    from engineering_rules import _section_rule_batch_test; classify = _section_rule_batch_test().classify

    VERSION = 'V1.4.5-B'
    ROOT = Path(__file__).resolve().parent
    N = r'(?:\d+(?:\.\d+)?|\.\d+)'
    Q = r'\d+\s*[xX×]'
    P = r'(?:S?Ø|SR|R|M)'
    BASE = re.compile(r'(?:'+Q+r'\s*)?(?:'+P+r'\s*)?'+N+r'(?:\s*°)?(?:\s*±\s*'+N+r')?',re.I)
    STACK_BASE = re.compile(r'(?:'+Q+r'\s*)?(?:'+P+r'\s*)?'+N+r'°?',re.I)

    def valid_box(b):
        return isinstance(b,list) and len(b)==4 and all(isinstance(x,(float,int)) and math.isfinite(x) for x in b) and b[2]>b[0] and b[3]>b[1]

    def horizontal(line):
        b=line['bbox_px']; d=line.get('direction'); p=line.get('polygon_px')
        if not valid_box(b): return False
        if d and abs(d[1])>0.15: return False
        if p and len(p)>=2:
            dx=p[1][0]-p[0][0]; dy=p[1][1]-p[0][1]
            if abs(dy)>0.2*max(abs(dx),1): return False
        return True

    def height(b): return b[3]-b[1]
    def cy(b): return (b[1]+b[3])/2
    def union(rows):
        bs=[r['bbox_px'] for r in rows if valid_box(r.get('bbox_px'))]
        return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)] if bs else None

    def assemble(data, unit=None):
        if data.get('source') not in ('pdf_text_layer','ocr') or not isinstance(data.get('lines'),list):
            raise ValueError('请提供 text_layer.json 或 ocr_result.json，而非 rule_batch.json')
        rows=[]
        for i,r in enumerate(data['lines'],1):
            if not isinstance(r.get('text'),str): raise ValueError(f'第{i}行缺少text')
            rows.append(dict(r,line_id=r.get('line_id',i),s=normalize(r['text']),bbox_px=r.get('bbox_px')))
        if len({r['line_id'] for r in rows})!=len(rows): raise ValueError('文字行ID重复')
        usable=[i for i,r in enumerate(rows) if horizontal(r)]
        used=set(); groups=[]
        def neighbor(i,side,pattern):
            b=rows[i]['bbox_px']; h=height(b); options=[]
            for j in usable:
                if j==i: continue
                a=rows[j]['bbox_px']; scale=max(h,height(a)); ratio=height(a)/h
                if not .6<=ratio<=1.6 or abs(cy(a)-cy(b))>.28*scale: continue
                gap=b[0]-a[2] if side=='left' else a[0]-b[2]
                if -.08*scale<=gap<=.65*scale: options.append((gap,j))
            options.sort()
            if not options: return None
            gap,j=options[0]
            if len(options)>1 and options[1][0]-gap<.12*h: return None
            return j if j not in used and re.fullmatch(pattern,rows[j]['s'],re.I) else None
        def add(ids, text, kind, flags=()):
            if len(set(ids))!=len(ids) or any(i in used for i in ids): return False
            src=[rows[i] for i in ids]; used.update(ids)
            context,why=classify(text)
            if kind=='stacked_deviation' and context=='unknown' and re.search(r'[ØR°M]',text,re.I): context='dimension'
            result=parse_annotation(text,context=context,unit=unit if context in ('dimension','gdt') else None)
            reasons=list(flags)
            if any(r.get('needs_review') for r in src): reasons.append('来源OCR已标记待复核')
            status={'parsed':'candidate','review':'review','excluded':'excluded'}[result['status']]
            if reasons and status!='excluded': status='review'
            groups.append(dict(kind=kind,source_line_ids=[r['line_id'] for r in src],source_fragments=[{'line_id':r['line_id'],'text':r['text'],'bbox_px':r['bbox_px'],'confidence':r.get('confidence')} for r in src],assembled_text=text,bbox_px=union(src),status=status,review_reasons=reasons+result['review_reasons'],rule_result=result))
            return True
        # Merge only explicit prefix/quantity/brackets using nearest horizontal neighbors.
        for i in usable:
            if i in used or not BASE.fullmatch(rows[i]['s']): continue
            ids=[i]; s=rows[i]['s']; left=i
            if re.match(r'^\d|^\.',s) and not re.match(Q,s,re.I):
                j=neighbor(left,'left',P)
                if j is not None: ids.insert(0,j); left=j; s=rows[j]['s']+s
            if re.match(P,s,re.I):
                j=neighbor(left,'left',Q)
                if j is not None: ids.insert(0,j); left=j; s=rows[j]['s']+s
            l=neighbor(left,'left',r'\('); r=neighbor(i,'right',r'\)')
            if l is not None and r is not None:
                ids=[l]+ids+[r]; s='('+s+')'
            if len(ids)>1: add(ids,s,'horizontal_fragments',['空间组合候选，尚未验证区域和图形语义'])
        # Recover vertically stacked digits from rotated dimension labels.
        # OCR engines sometimes emit each character of a 90-degree dimension as a
        # separate row (e.g. the visible 38 becomes "8" and "3"). Require strong
        # horizontal alignment and near-touching vertical boxes; read bottom-to-top
        # because the original dimension text is rotated in the drawing.
        digit_rows = [i for i in usable if i not in used and
                      re.fullmatch(r'\d', rows[i]['s']) and valid_box(rows[i].get('bbox_px'))]
        stack_proposals = []
        for pos, i in enumerate(digit_rows):
            a = rows[i]['bbox_px']; aw, ah = a[2]-a[0], a[3]-a[1]
            for j in digit_rows[pos+1:]:
                if j in used:
                    continue
                b = rows[j]['bbox_px']; bw, bh = b[2]-b[0], b[3]-b[1]
                x_overlap = max(0, min(a[2], b[2])-max(a[0], b[0]))
                x_ratio = x_overlap / max(1, min(aw, bw))
                x_center_gap = abs((a[0]+a[2]-b[0]-b[2])/2)
                y_gap = max(0, max(a[1], b[1])-min(a[3], b[3]))
                if x_ratio < .78 or x_center_gap > .18*max(aw,bw):
                    continue
                if y_gap > .30*max(ah,bh):
                    continue
                # The union must be a vertically arranged annotation, not a
                # horizontal number split into adjacent characters.
                ub = [min(a[0],b[0]), min(a[1],b[1]), max(a[2],b[2]), max(a[3],b[3])]
                if (ub[3]-ub[1]) < 1.12*(ub[2]-ub[0]):
                    continue
                stack_proposals.append((i,j))
        stack_counts = Counter(k for pair in stack_proposals for k in pair)
        for i,j in stack_proposals:
            if stack_counts[i] != 1 or stack_counts[j] != 1 or i in used or j in used:
                continue
            ids = sorted((i,j), key=lambda k: cy(rows[k]['bbox_px']), reverse=True)
            text = ''.join(rows[k]['s'] for k in ids)
            if not 2 <= len(text) <= 3:
                continue
            add(ids, text, 'vertical_stack',
                ['纵向旋转数字按自下而上顺序组合；已保留原始字符框，需结合尺寸线核对'])

        # Only pair stacked deviations with an explicit signed upper and signed/zero lower.
        # Accept possible OCR 0-for-diameter bases without correcting their text.
        proposals=[]
        for i in usable:
            if i in used or not (STACK_BASE.fullmatch(rows[i]['s']) or re.fullmatch(Q+r'\s*0'+N,rows[i]['s'],re.I)): continue
            b=rows[i]['bbox_px']; h=height(b); up=[]; down=[]
            for j in usable:
                if j==i or j in used: continue
                a=rows[j]['bbox_px']; gap=a[0]-b[2]; dy=(cy(a)-cy(b))/h
                if not -.08*h<=gap<=1.25*h or not .45<=height(a)/h<=1.6: continue
                t=rows[j]['s']
                if -.95<=dy<=-.18 and re.fullmatch(r'[+-]'+N+r'°?',t): up.append(j)
                if .18<=dy<=1.0 and re.fullmatch(r'(?:[+-]'+N+r'|0(?:\.0+)?)°?',t): down.append(j)
            pairs=[]
            for u in up:
                for d in down:
                    a,c=rows[u]['bbox_px'],rows[d]['bbox_px']
                    if abs((a[0]+a[2]-c[0]-c[2])/2)<=.55*h and a[3]<=c[1]+.12*h: pairs.append((u,d))
            if len(pairs)==1: proposals.append((i,*pairs[0]))
        counts=Counter(j for p in proposals for j in p)
        for i,u,d in proposals:
            if any(counts[j]!=1 for j in (i,u,d)): continue
            s=rows[i]['s']+' '+rows[u]['s']+'/'+rows[d]['s']
            flags=['上下偏差空间组合，需确认同属一个尺寸；斜杠仅为解析分隔符']
            if not re.search(r'[ØR°M]',rows[i]['s'],re.I): flags.append('尺寸类型未确认，可能缺少角度或直径符号，不自动补符号')
            add([i,u,d],s,'stacked_deviation',flags)
        for i,r in enumerate(rows):
            if i not in used: add([i],r['text'],'single_line',[] if valid_box(r['bbox_px']) else ['缺少有效坐标'])
        groups.sort(key=lambda g:min(g['source_line_ids']))
        for i,g in enumerate(groups,1): g['group_id']=f'G{i:03d}'
        merged=[g for g in groups if len(g['source_line_ids'])>1]
        assert len([j for g in groups for j in g['source_line_ids']])==len(rows)
        return dict(module_version=VERSION,rule_version=RULE_VERSION,source=data['source'],image_name=data.get('image_name'),pdf_name=data.get('pdf_name'),page_number=data.get('page_number'),image_size_px=data.get('image_size_px'),coordinate_system=data.get('coordinate_system'),unit_hint=unit,input_line_count=len(rows),group_count=len(groups),merged_group_count=len(merged),merged_line_count=sum(len(g['source_line_ids']) for g in merged),status_counts=dict(Counter(g['status'] for g in groups)),groups=groups)
    return _MergedNamespace(**locals())
