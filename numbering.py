# -*- coding: utf-8 -*-
"""V1.4.5-C3: local, provisional marker-to-annotation association.
No API, no source edits. Requires engineering_rules.py for syntax checks.
Optional Pillow visualization is a review image, NOT final bubble drawing.
"""
import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from engineering_rules import parse_annotation

VERSION = 'V1.4.5-C3'
OUTPUT = Path(__file__).resolve().parent / 'number_results'
NUMBER = re.compile(r'[0-9]{1,6}')
SHAPES = {'hexagon', 'circle', 'double_circle'}


def center(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)


def score(a, b):
    dx = max(a[0]-b[2], b[0]-a[2], 0)
    dy = max(a[1]-b[3], b[1]-a[3], 0)
    c, d = center(a), center(b)
    return math.hypot(dx, dy) + .2*min(abs(c[0]-d[0]), abs(c[1]-d[1]))


def valid_number(s):
    return isinstance(s, str) and NUMBER.fullmatch(s.strip()) is not None and int(s)>0


def texts(t):
    return t.get('pdf_text', []) + t.get('ocr_text', [])


def integer_geometry(t):
    """A bare number requires independent dimension-line evidence."""
    # A nearby line alone might be a table or a part contour. Require the
    # independently extracted PDF and OCR value to agree, or an explicit
    # arrow-pair proof. Single-source weak candidates remain available to recovery.
    same = (t.get('status')=='agree' and len(t.get('pdf_text',[]))==len(t.get('ocr_text',[]))==1
            and t['pdf_text'][0].strip()==t['ocr_text'][0].strip())
    for ev in t.get('evidence', []):
        g=ev.get('group', {})
        p=g.get('rule_result') or {}
        geom=g.get('geometry_evidence') or p.get('geometry_evidence') or {}
        if g.get('routing')=='candidate' and g.get('region_type')=='dimension_candidate' and geom and (same or geom.get('kind')=='dimension_arrow_pair'):
            return True
    return False


def annotation_candidate(t):
    # Syntax only: no claim that a number is an actual measured characteristic.
    if t.get('geometry_ids'):
        return False
    evidence=[e.get('group', {}) for e in t.get('evidence', [])]
    if evidence and all(e.get('routing') in ('metadata','notes') for e in evidence):
        return False
    for s in texts(t):
        if re.match(r'^\s*\d+[.)]\s+[A-Za-z]{2,}',s):
            continue
        if not any(c.isdigit() for c in s):
            continue
        try:
            r = parse_annotation(s, context='dimension')
            if r['status'] == 'parsed' and r['value'] is not None:
                return True
        except (ValueError, ArithmeticError):
            pass
    # Preserve fragmented single dimensions (including angular minutes and
    # compound tolerances) for later parsing, but not prose or list paragraphs.
    for raw in texts(t):
        raw=raw.strip()
        raw=re.sub(r'^[\u4e00-\u9fff]{1,12}[:：]\s*','',raw)
        if re.fullmatch(r'[0-9ØøRrMm+±−.()\s×xX°º′\'″"土士/%,-]+',raw) and re.search(r'\d\s*°|\d\s+[+-]\d',raw):
            return True
    return False


def associate(data, start=None):
    if not str(data.get('version','')).startswith('V1.4.5-C2'):
        raise ValueError('请选择 fusion.py 生成的 result.json（V1.4.5-C2）')
    groups = data['text_groups']
    by_id = {t['id']:t for t in groups}
    dims = [t for t in groups if annotation_candidate(t)]
    markers, ignored = [], []
    reserved = set()
    for g in data['geometry']:
        sh = g['shape']
        if g['routing'] != 'candidate' or g['category'] != 'markers' or sh['kind'] not in SHAPES:
            ignored.append({'id':g['id'],'reason':'非编号目标区域或其他几何候选'})
            continue
        linked = [by_id[l['text_group_id']] for l in g['text_links'] if l['text_group_id'] in by_id]
        # Use only numeric source fragments actually linked inside the contour.
        evidence = {'pdf':set(),'ocr':set()}
        for l in g['text_links']:
            for f in l['fragments']:
                s=f['text'].strip(); prefix=f['evidence_id'].split(':')[0]
                if valid_number(s) and prefix in ('P','O'):
                    evidence['pdf' if prefix=='P' else 'ocr'].add(s)
        p,o=sorted(evidence['pdf']),sorted(evidence['ocr'])
        if not p and not o:
            ignored.append({'id':g['id'],'reason':'轮廓内无有效数字证据，不能当成原图编号'})
            continue
        reserved.update(map(int,p+o))
        number = p[0] if len(p)==1 else (o[0] if not p and len(o)==1 else None)
        state = 'agree' if len(p)==len(o)==1 and p==o else ('single_source' if len(p+o)==1 else 'conflict')
        if len(linked)!=1:
            state='conflict'
        markers.append(dict(id=g['id'], number=number, number_status=state, pdf_numbers=p, ocr_numbers=o,
                            bbox_px=sh['bbox_px'], shape=sh['kind'], text_group_ids=[t['id'] for t in linked]))
    duplicate = Counter(int(m['number']) for m in markers if m['number'] is not None)
    # Ranking uses edge distance plus a small alignment penalty, scaled by marker height.
    ranks={}
    for m in markers:
        h=max(1,m['bbox_px'][3]-m['bbox_px'][1]);
        ranks[m['id']]=sorted((score(m['bbox_px'],t['bbox_px'])/h,t['id']) for t in dims)
    firsts=Counter(r[0][1] for r in ranks.values() if r and r[0][0]<=2.5)
    occupied=set(); uncertain=set(); rows=[]
    for m in markers:
        r=ranks[m['id']]; best=r[0] if r else None
        close=[x for x in r if x[0]<=2.5]
        margin=r[1][0]-r[0][0] if len(r)>1 else float('inf')
        reasons=[]
        if m['number_status']!='agree':reasons.append('编号文字单一来源或冲突，核对原图')
        if m['number'] is None or duplicate[int(m['number'])]>1:reasons.append('编号缺失或重复')
        target=None
        if best and best[0]<=2.5 and margin>=.12 and firsts[best[1]]==1:
            target=best[1];occupied.add(target)
            if by_id[target]['status']!='agree':reasons.append('尺寸文字来源冲突或拆分不同')
        else:
            reasons.append('尺寸距离过远、多个候选接近或竞争同一尺寸')
            uncertain.update(tid for _,tid in close)
        rows.append(dict(**m,dimension_id=target,dimension_text=texts(by_id[target]) if target else [],
                         candidates=[{'id':tid,'score':round(v,4)} for v,tid in r[:3]],
                         status='proposed_link' if target else 'unresolved_link',review_reasons=reasons,
                         needs_review=True,draw_new=False))
    # No new number for a dimension potentially claimed by an unresolved original marker.
    # Reserve both OCR and PDF readings, never fill an apparent hole in old numbering.
    next_num=max(reserved,default=0)+1
    if start is not None:next_num=max(start,next_num)
    new=[]; remaining=[]
    unresolved_markers=any(r['status']=='unresolved_link' for r in rows)
    for t in sorted(dims,key=lambda t:(center(t['bbox_px'])[1],center(t['bbox_px'])[0],t['id'])):
        if t['id'] in occupied:continue
        # Only propose numbering for reliable syntax, not standalone unverified integers.
        raw=t.get('agreed_text') or (t['pdf_text'][0] if len(t['pdf_text'])==1 else (t['ocr_text'][0] if len(t['ocr_text'])==1 else ''))
        if unresolved_markers or t['id'] in uncertain or (re.fullmatch(r'\s*\d+\s*',raw) and not integer_geometry(t)):
            remaining.append({'id':t['id'],'texts':texts(t),'reason':'存在未关联原号或纯整数语义不明，暂不编号'})
            continue
        new.append(dict(number=str(next_num),dimension_id=t['id'],dimension_text=texts(t),bbox_px=t['bbox_px'],
                        status='proposed_new',draw_new=False,needs_review=True,reference_hint=raw.strip().startswith('(')))
        next_num+=1
    return dict(version=VERSION,image_size_px=data['image_size_px'],source_info=data.get('source_info',{}),
                counts=dict(marker_candidates=len(markers),proposed_links=len(occupied),unresolved_links=sum(r['status']=='unresolved_link' for r in rows),
                            marker_conflicts=sum(m['number_status']=='conflict' for m in markers),single_source=sum(m['number_status']=='single_source' for m in markers),
                            dimension_candidates=len(dims),proposed_new=len(new),pending_dimensions=len(remaining),ignored_shapes=len(ignored)),
                original_links=rows,new_numbers=new,pending_dimensions=remaining,ignored_shapes=ignored,
                other_text_groups=[t for t in groups if t['id'] not in {d['id'] for d in dims} and t['id'] not in {i for m in markers for i in m['text_group_ids']}],
                reserved_numbers=sorted(reserved),api_tokens=0,note='所有关联及新增号仅为候选；不作为检验结论，不重绘原图编号。')


def write_report(r,path):
    s=['# 编号关联检查（全部为候选）','','|原图编号候选|尺寸文字（保留两来源）|编号证据|关联状态|待核对原因|','|---|---|---|---|---|']
    for m in sorted(r['original_links'],key=lambda m:int(m['number'] or '0')):
        s.append('|{}|{}|PDF: {} / OCR: {}|{}|{}|'.format(m['number'] or '待定',' / '.join(dict.fromkeys(m['dimension_text'])) or '待定',','.join(m['pdf_numbers']) or '—',','.join(m['ocr_numbers']) or '—','候选关联' if m['dimension_id'] else '未关联','；'.join(m['review_reasons']) or '常规核对'))
    s+=['','## 建议新增编号（尚未绘制，参考尺寸不等于检验指标）','','|建议号|尺寸文字|参考尺寸提示|','|---|---|---|']
    for x in r['new_numbers']:s.append(f"|{x['number']}|{' / '.join(dict.fromkeys(x['dimension_text']))}|{'是' if x['reference_hint'] else '否'}|")
    s+=['','## 暂不编号的尺寸候选','']+[f"- {x['id']}：{x['texts']}，{x['reason']}" for x in r['pending_dimensions']]
    path.write_text('\n'.join(s)+'\n',encoding='utf-8')


def draw_check(data,r,image_path,out):
    from PIL import Image, ImageDraw
    im=Image.open(image_path).convert('RGB')
    if list(im.size)!=data['image_size_px']:raise ValueError('图片尺寸不一致，拒绝绘制检查图')
    d=ImageDraw.Draw(im); by_id={t['id']:t for t in data['text_groups']}
    def anchor(a,b):
        c=center(a);return (min(max(c[0],b[0]),b[2]),min(max(c[1],b[1]),b[3]))
    for m in r['original_links']:
        a=m['bbox_px'];color='#e68a00' if m['review_reasons'] else '#00865a';d.rectangle(a,outline=color,width=4)
        if m['dimension_id']:
            b=by_id[m['dimension_id']]['bbox_px'];d.rectangle(b,outline=color,width=4);d.line([anchor(b,a),anchor(a,b)],fill=color,width=4)
    for n in r['new_numbers']:d.rectangle(n['bbox_px'],outline='#2672cb',width=5)
    im.save(out)







# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 numbered_extra.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_numbered_extra():
    """Recover explicitly evidenced numeric basic/reference dimensions on numbered pages.
Never infer a part dimension from a marker number; never use drawing names or answers.
Keep original associations and all unresolved review flags. C12.26.
"""
    import copy,json,math,re,unicodedata
    from collections import Counter
    from pathlib import Path

    VERSION='C12.26'
    NUM=r'\d+(?:\.\d+)?'
    LABEL=re.compile(r'(?:(?:[Ø⌀ΦφR])\s*)?('+NUM+r')(?:\s*°)?',re.I)
    REF=re.compile(r'\(\s*(?P<prefix>[Ø⌀ΦφR])?\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<angle>°)?\s*\)',re.I)
    BAD_REGIONS={'drawing_border','title_revision','technical_note','other_metadata','view_label','duplicate_fragment','number_marker','marker','table','title_block'}

    def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    def text(s):return unicodedata.normalize('NFKC',str(s or '')).strip().replace('−','-').replace(',','.').replace(' ','')
    def box(x):
        b=x.get('bbox_px') if isinstance(x,dict) else x
        if not isinstance(b,(list,tuple)) or len(b)!=4:return None
        try:
            b=tuple(map(float,b));return b if all(map(math.isfinite,b)) and b[2]>b[0] and b[3]>b[1] else None
        except (TypeError,ValueError):return None

    def area(b):return (b[2]-b[0])*(b[3]-b[1])
    def overlap(a,b):
        if not a or not b:return 0.
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/min(area(a),area(b))
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def numeric(s):
        m=LABEL.fullmatch(text(s));return float(m.group(1)) if m else None

    def same_value(s,v):
        try:return numeric(s)==float(v)
        except (TypeError,ValueError):return False

    def source_evidence(t):
        return [e.get('group',{}) for e in t.get('evidence',[]) if isinstance(e,dict)]

    def permitted(t):
        e=source_evidence(t)
        return bool(e) and not any(x.get('routing') in ('metadata','notes') or x.get('region_type') in BAD_REGIONS or x.get('status')=='excluded' for x in e)

    def dual_numeric(t,v):
        # Require the same complete numerical token in both sources, not a guessed substring.
        return all(any(same_value(x,v) for x in t.get(k,[])) for k in ('pdf_text','ocr_text'))

    def full_view(groups):
        labels=set()
        for g in groups:
            if g.get('region_type')!='view_label':continue
            s=str(g.get('assembled_text','')).strip()
            m=re.fullmatch(r'(DETAIL|VIEW|SECTION)\s+([A-Z](?:\s*-\s*[A-Z])?)(?:\s*\(?\s*\d+\s*:\s*\d+\s*\)?)?',s,re.I)
            if m:
                k=m[1].upper();v=re.sub(r'\s+','',m[2]).upper()
                labels.add({'DETAIL':v+'局部放大图','VIEW':v+'向视图','SECTION':v+'剖视图'}[k])
        return next(iter(labels))+'中' if len(labels)==1 else '图示'

    def describe(p,view):
        k=p['type'];v=str(p['value']);u=p.get('unit');suffix='°' if k=='角度' else (' '+u if u else '')
        name='距离' if k in ('长度','距离') else k
        if p.get('basic'):return f'{view}标注的理论正确{name}为{v}{suffix}。'
        if p.get('reference'):return f'{view}标注的{name}方向参考尺寸为{v}{suffix}。'
        return f'{view}标注的{name}为{v}{suffix}。'

    def counts(data):
        rows=data['items'];c=data.setdefault('counts',{});c.update(total=len(rows),reference=sum(x.get('inspection_role')=='reference' for x in rows),source_numbers=sum(x.get('source_number') is not None for x in rows));c.update(Counter(x.get('review_state','未复核') for x in rows))

    def propose(data,root):
        root=Path(root); report={'version':VERSION,'added':[], 'skipped':[], 'basic_existing':[], 'marker_conflicts':[]}
        paths={k:root/k/'result.json' for k in ('number','details','fusion')}
        if not all(p.is_file() for p in paths.values()):raise ValueError('编号、复杂标注或融合中间数据缺失')
        n,det,f=(load(paths[k]) for k in ('number','details','fusion'))
        if not n.get('original_links'):report['reason']='无原检验编号证据，保留旧流程';return [],report
        if any(d.get('image_size_px')!=data.get('image_size_px') for d in (n,det,f)):raise ValueError('中间数据图像尺寸不一致')
        groups=[]
        for p in (root/'region'/'ocr'/'result.json',root/'region'/'pdf'/'result.json'):
            if p.is_file():groups+=load(p).get('groups',[])
        view=full_view(groups); regions={x.get('group_id'):x for x in groups} # OCR groups accessed separately below
        rp=root/'region'/'ocr'/'result.json';ocr={x.get('group_id'):x for x in load(rp).get('groups',[])} if rp.is_file() else {}
        ts=[t for t in f.get('text_groups',[]) if box(t) and permitted(t)]
        markers=[box(m) for m in n['original_links'] if box(m)]
        # Include unassociated geometry markers, rather than risk treating an original number as a dimension.
        for gp in root.glob('geometry/*/geometry_result.json'):
            g=load(gp)
            if g.get('image_size_px')==data.get('image_size_px'):
                markers += [box(m) for m in g.get('markers',[]) if box(m)]
        frames=[box(x) for x in det.get('frames',[]) if box(x)]
        # frames sometimes omit bbox; geometry has the authoritative rectangle.
        for gp in root.glob('geometry/*/geometry_result.json'):
            g=load(gp)
            if g.get('image_size_px')==data.get('image_size_px'):
                frames += [box(x) for x in g.get('frames',[]) if box(x)]
        rows=data.get('items',[]); oldboxes=[box(x) for x in rows if box(x)]
        units=set()
        for x in f.get('source_info',{}).values():
            if isinstance(x,dict):units.update(str(u) for u in x.get('unit_evidence',[]) if u in ('mm','in'))
        units.update(str(x.get('parsed',{}).get('unit')) for x in rows if x.get('parsed',{}).get('unit') in ('mm','in'))
        unit=next(iter(units)) if len(units)==1 else None
        # Source numbers already assigned to another marker's interior are suspicious.
        # Record for review rather than deleting or silently changing original links.
        for row in rows:
            b=box(row)
            if b and row.get('source_number') is not None and any(overlap(b,m)>.85 and area(b)<area(m)*1.1 for m in markers):
                report['marker_conflicts'].append({'id':row.get('id'),'number':row.get('source_number'),'reason':'尺寸文字落在编号轮廓内，需重新核对原编号关联'})
        proposed=[]; known_ids={str(i.get('id')) for i in rows}
        # New items on numbered sheets remain unnumbered until global original-number
        # reservation and association are reliable. They are not silently dropped.
        def add(p,b,t,kind,detail=None):
            v=p['value']; h=max(1,min(b[2]-b[0],b[3]-b[1]))
            if any(overlap(b,m)>.12 or gap(b,m)<.35*h for m in markers):
                report['skipped'].append({'value':v,'rule':kind,'reason':'靠近已有编号，暂不新增'});return
            if any(overlap(b,m)>.25 for m in frames):
                report['skipped'].append({'value':v,'rule':kind,'reason':'与形位公差框重叠'});return
            hits=[r for r in rows if box(r) and overlap(b,box(r))>.55]
            if hits:
                if len(hits)==1 and p.get('basic') and same_value(hits[0].get('parsed',{}).get('value'),v):
                    report['basic_existing'].append({'id':hits[0].get('id'),'value':v,'note':'已有尺寸位置，框格属性建议复核，不重复新增'})
                return
            if any(overlap(b,x)>.35 for x in oldboxes):return
            rid='NREC-'+str(t.get('id'))
            if rid in known_ids:return
            known_ids.add(rid);oldboxes.append(b)
            p=copy.deepcopy(p);p.update(context='dimension',quantity=p.get('quantity') or 1,status='review')
            p['unit']='°' if p['type']=='角度' else p.get('unit') or unit
            p['description']=describe(p,view)
            warning='双源文字与'+('理论正确尺寸方框' if kind=='basic' else '参考尺寸括号')+'一致；原编号关联及结构位置需复核'
            if not p['unit']:warning+='；图纸单位未确认'
            p['review_reasons']=[warning]
            item=dict(id=rid,number=None,source_number=None,suggested_new_number=None,raw_texts=list(dict.fromkeys(t.get('pdf_text',[])+t.get('ocr_text',[]))),parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(b),bbox_scope='unresolved_original_number',reasons=[warning],preview_warnings=[warning],status='review',errors=[],inspection_role='reference' if p.get('reference') else 'candidate',inspection_confirmed=False,draw_new=False,description=p['description'],preview_rule_status='review',review_state='未复核',review_suggestion=None,needs_human_review=True,evidence={'fusion_group':t,'numbered_extra':{'rule':kind,'detail':detail,'source_bbox':list(b),'numbering':'deferred'}})
            proposed.append(item);report['added'].append({'id':rid,'value':v,'type':p['type'],'rule':kind,'bbox_px':list(b)})
        for d in det.get('items',[]):
            if not d.get('basic') or d.get('type') not in ('长度','距离','直径','半径','角度') or d.get('bbox_scope')!='whole_annotation':continue
            if not any('单格矩形轮廓' in str(r) for r in d.get('review_reasons',[])):continue
            val=d.get('value'); b=box(d); norm=text(d.get('normalized_text'))
            if not b or not norm.startswith('[') or not norm.endswith(']') or not LABEL.fullmatch(norm[1:-1]):continue
            if not same_value(norm[1:-1],val):continue
            if d['type'] in ('长度','距离') and '.' not in str(val):continue # bare integer boxes can be marker IDs
            gs=[ocr[x] for x in d.get('source_groups',[]) if x in ocr]
            if not gs or any(g.get('routing') in ('metadata','notes') or g.get('region_type') in BAD_REGIONS for g in gs):continue
            matching=[t for t in ts if overlap(b,box(t))>.70 and dual_numeric(t,val)]
            if len(matching)!=1:continue
            t=matching[0]
            if d['type']=='角度' and not any('°' in text(x) and same_value(x,val) for x in t.get('ocr_text',[])):continue
            p={k:copy.deepcopy(v) for k,v in d.items() if k not in ('bbox_px','bbox_scope','source_groups','group_id')}
            add(p,b,t,'basic',{'group_id':d.get('group_id'),'normalized_text':d.get('normalized_text'),'source_groups':d.get('source_groups')})
        for t in ts:
            if t.get('status')!='agree':continue
            pdf={text(s) for s in t.get('pdf_text',[])}; ocrs={text(s) for s in t.get('ocr_text',[])}
            match=pdf&ocrs
            if len(match)!=1:continue
            token=next(iter(match));m=REF.fullmatch(token)
            if not m or ('.' not in m['value'] and not m['prefix'] and not m['angle']):continue
            if not all(g.get('region_type')=='dimension_candidate' for g in source_evidence(t)):continue
            k='角度' if m['angle'] else '半径' if str(m['prefix']).upper()=='R' else '直径' if m['prefix'] else '距离'
            p=dict(type=k,value=m['value'],unit='°' if k=='角度' else unit,quantity=1,reference=True,basic=False,raw_text=token,normalized_text=token,display_value=token,fit=None,upper_deviation=None,lower_deviation=None,lower_limit=None,upper_limit=None,limit_mode=None,datums=[],modifiers=[],through=False,feature=None)
            add(p,box(t),t,'reference')
        return proposed,report

    def apply(data,image,root):
        from region_classifier import _section_output_scope; scope = _section_output_scope().apply
        new,report=propose(data,root)
        if new:
            # Apply the existing scope rule only to new items, preserving all prior output.
            test={'image_size_px':data.get('image_size_px'),'items':new,'counts':{}}
            removed=scope(test,image,root);accepted=test['items'];ids={x['id'] for x in accepted}
            report['scope_removed']=[{'id':x['id'],'reason':x['reason']} for x in removed]
            report['added']=[x for x in report['added'] if x['id'] in ids]
            data['items'].extend(accepted);counts(data)
        data['c1226_numbered']=report
        print('C12.26 编号分支补充：',len(report['added']),'项；原编号疑点：',len(report['marker_conflicts']),'项',flush=True)
        return report

    # Audit existing per-page display numbers; never mutate diagrams or silently renumber.
    return _MergedNamespace(**locals())


# ===== 原 numbered_finish.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_numbered_finish():
    """C12.29: recover complete geometric-tolerance frames and explicit OCR annotations.
No reference answers, filename templates or fixed drawing coordinates.
Conservative evidence gate; newly recovered rows always require review.
"""
    from pathlib import Path
    import copy, json, math, re, unicodedata
    from collections import Counter
    from decimal import Decimal, InvalidOperation
    VERSION='C12.29'
    N=r'(?:\d+(?:\.\d+)?|\.\d+)'

    def norm(x): return unicodedata.normalize('NFKC',str(x)).replace('−','-').replace('–','-').replace('ø','Ø').replace('⌀','Ø').replace('Φ','Ø').replace('φ','Ø').strip()
    def compact(x):return re.sub(r'\s+','',norm(x))
    def box(x):
        b=x.get('bbox_px')
        return list(b) if isinstance(b,(tuple,list)) and len(b)==4 and b[0]<b[2] and b[1]<b[3] else None

    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
    def overlap(a,b):
        if not a or not b:return 0
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min(area(a),area(b)))
    def union(*bb):return [min(b[0] for b in bb),min(b[1] for b in bb),max(b[2] for b in bb),max(b[3] for b in bb)]
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def inside(b,c):
        x,y=center(b);return c[0]<=x<=c[2] and c[1]<=y<=c[3]
    def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
    def dec(v):
        try:return Decimal(str(v))
        except (InvalidOperation,ValueError,TypeError):return None

    def parsed(typ,v,**kw):
        p=dict(type=typ,value=v,quantity=1,reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],through=False,feature=None,unit='mm',display_value=None,context='dimension',status='review',review_reasons=[]);p.update(kw);return p

    def binary(image,b,margin=.08):
        import numpy as np
        from PIL import Image
        x,y,X,Y=b;h=Y-y;p=max(2,round(h*margin));a=np.asarray(image.crop((round(x)+p,round(y)+p,round(X)-p,round(Y)-p)).convert('L')) if X-x>2*p and Y-y>2*p else np.zeros((0,0),np.uint8)
        return (a<150).astype('uint8')

    def ink_norm(a):
        import numpy as np,cv2
        if not a.size:return None
        # Drop fragments attached to the cell border, retain independent symbol ink.
        n,lab,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8);mask=np.zeros_like(a)
        for i,(x,y,w,h,ar) in enumerate(stats):
            if not i or ar<3 or x==0 or y==0 or x+w>=a.shape[1] or y+h>=a.shape[0]:continue
            mask[lab==i]=1
        ys,xs=np.where(mask)
        if not len(xs) or max(xs)-min(xs)<5 or max(ys)-min(ys)<5:return None
        a=mask[min(ys):max(ys)+1,min(xs):max(xs)+1]
        if not .48<a.shape[1]/a.shape[0]<2.0:return None
        out=np.zeros((64,64),np.uint8);h,w=a.shape;s=54/max(h,w);h,w=max(1,round(h*s)),max(1,round(w*s));out[(64-h)//2:(64-h)//2+h,(64-w)//2:(64-w)//2+w]=(cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)>0).astype('uint8')
        return out

    def templates():
        import numpy as np,cv2
        out={}
        def shape(t,fn):
            a=np.zeros((84,84),np.uint8);fn(a);out.setdefault(t,[]).append(ink_norm(a))
        def line(a,p,q):cv2.line(a,p,q,1,2)
        for rad in (20,24,28):
            shape('圆度',lambda a,r=rad:cv2.circle(a,(42,42),r,1,2))
            for ratio in (.65,.73,.78):shape('同心度',lambda a,r=rad,k=ratio:(cv2.circle(a,(42,42),r,1,2),cv2.circle(a,(42,42),round(r*k),1,2)))
            for f in (1.25,1.40):shape('位置度',lambda a,r=rad,k=f:(cv2.circle(a,(42,42),r,1,2),line(a,(42-round(r*k),42),(42+round(r*k),42)),line(a,(42,42-round(r*k)),(42,42+round(r*k)))))
        for w,h in ((52,44),(60,44),(48,56)):
            shape('垂直度',lambda a,w=w,h=h:(line(a,(42-w//2,64),(42+w//2,64)),line(a,(42,64-h),(42,64))))
        for w in (20,26):shape('平行度',lambda a,w=w:(line(a,(18,68),(18+w,16)),line(a,(42,68),(42+w,16))))
        for r in (12,16,20):
            shape('圆跳动',lambda a,r=r:(line(a,(15,69),(66,18)),line(a,(66,18),(66-r,20)),line(a,(66-r,20),(64,18+r)),line(a,(64,18+r),(66,18))))
            # arrowhead triangle with base perpendicular to the shaft
            shape('圆跳动',lambda a,r=r:(line(a,(15,69),(66,18)),line(a,(66,18),(66-r-2,24)),line(a,(66-r-2,24),(60,18+r+2)),line(a,(60,18+r+2),(66,18))))
        for w in (18,24):shape('平面度',lambda a,w=w:cv2.polylines(a,[np.array([(12,59),(12+w,25),(72,25),(72-w,59)],np.int32)],True,1,2))
        return out

    _T=None
    def symbol(image,b):
        import cv2,numpy as np
        nonlocal _T
        a=ink_norm(binary(image,b))
        if a is None:return None,None
        if _T is None:_T=templates()
        da=cv2.distanceTransform(1-a,cv2.DIST_L2,3);scores=[]
        for typ,variants in _T.items():
            v=[]
            for t in variants:
                if t is None:continue
                dt=cv2.distanceTransform(1-t,cv2.DIST_L2,3)
                v.append(float((da[t>0].mean()+dt[a>0].mean())/2))
            if v:scores.append((min(v),typ))
        scores.sort()
        if scores and scores[0][0]<3.0 and (len(scores)==1 or scores[1][0]-scores[0][0]>.42):return scores[0][1],round(scores[0][0],3)
        return None,scores[:2]

    def raw_rows(root,size):
        out=[]
        for path in [root/'pdf'/'text_layer.json',*root.glob('ocr/*/ocr_result.json')]:
            if not path.is_file():continue
            d=get(path)
            if d.get('image_size_px')!=size:continue
            for l in d.get('lines',[]):
                if box(l):out.append(dict(l,origin='pdf' if path.name=='text_layer.json' else 'ocr'))
        return out

    def char_lines(source,root,size):
        # Native vector characters only, useful when a PDF span crosses multiple cells.
        if not source or Path(source).suffix.lower()!='.pdf' or not (root/'pdf'/'text_layer.json').is_file():return []
        import fitz
        pdf=get(root/'pdf'/'text_layer.json');p=int(pdf.get('page_number',1))-1
        if pdf.get('page_rotation',0)!=0:return []
        with fitz.open(source) as doc:
            page=doc[p];sx,sy=size[0]/page.rect.width,size[1]/page.rect.height;out=[]
            for bl in page.get_text('rawdict')['blocks']:
                for l in bl.get('lines',[]):
                    if abs(l['dir'][0]-1)>.1:continue
                    for sp in l['spans']:
                        for c in sp.get('chars',[]):
                            if not c['c'].strip():continue
                            b=c['bbox'];out.append((c['c'],[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]))
        return out

    def cell_text(b,raw,chars):
        ch=sorted([(x,bb) for x,bb in chars if inside(bb,b)],key=lambda x:x[1][0]);s=''.join(x for x,_ in ch)
        opts=[s] if s else []
        for l in raw:
            c=box(l)
            if not inside(c,b) or not (b[0]-2<=c[0] and c[2]<=b[2]+2 and b[1]-2<=c[1] and c[3]<=b[3]+2):continue
            if l.get('confidence',1)>=.8:opts.append(l['text'])
            for o in l.get('ocr_alternatives',[]):
                cc=box(o)
                if cc and inside(cc,b) and o.get('confidence',0)>=.85 and b[0]-2<=cc[0] and cc[2]<=b[2]+2:opts.append(o['text'])
        return list(dict.fromkeys(compact(s) for s in opts if compact(s)))

    def frame_candidates(root,image,raw,chars,target_boxes=None):
        path=next(iter(root.glob('geometry/*/geometry_result.json')),None)
        if not path:return []
        result=[]
        for f in get(path).get('frames',[]):
            if target_boxes is not None and (not box(f) or not any(gap(m,box(f))<=1.2*(m[3]-m[1]) for m in target_boxes)):continue
            cells=f.get('cell_bboxes_px',[])
            if not 2<=len(cells)<=6:continue
            typ,score=symbol(image,cells[0])
            if not typ:continue
            tt=[cell_text(b,raw,chars) for b in cells];v=[]
            for t in tt[1]:
                # Explicit dual-unit annotation must be metrically consistent.
                m=re.fullmatch('('+N+')MM/('+N+')IN',t,re.I)
                if m and abs(float(m[1])-float(m[2])*25.4)<=.015:v.append((m[1],None,False))
                m=re.fullmatch(r'(Ø|Q|①)?('+N+r')(CZ|\(M\)|Ⓜ|M)?',t,re.I)
                if m:v.append((m[2],m[3],bool(m[1])))
            if not v:continue
            nums={dec(x[0]) for x in v}
            if len(nums)!=1:continue
            val=max(v,key=lambda x:len(x[0]))[0];mods=[];datums=[];datum_m=[];zone=None
            if any(x[1]=='CZ' for x in v):mods.append('CZ')
            # Position tolerance requires independent diameter-mark evidence; do not
            # infer diameter from the position symbol alone. M requires observed circle.
            if typ=='位置度':
                if not any(x[2] for x in v):continue
                zone='diameter'
            if any(x[1] in ('(M)','Ⓜ') for x in v):mods.append('M')
            good=True
            for ts in tt[2:]:
                a=[]
                for t in ts:
                    m=re.fullmatch(r'([A-Z](?:-[A-Z])?)(\(M\)|Ⓜ)?',t)
                    if m:a.append((m[1],bool(m[2])))
                if not a or len({x[0] for x in a})!=1:good=False;break
                n=a[0][0];datums.append(n)
                if any(x[1] for x in a):datum_m.append(n)
            if not good:continue
            if typ in ('平面度','圆度') and datums:continue
            if typ in ('垂直度','平行度','同心度','位置度','圆跳动') and not datums:continue
            # Do not silently discard possible modifiers: ambiguous cell text is
            # retained for review, but don't assert a complete GDT if M is visible
            # in text without independent confirmation of the circle.
            if any(x[1]=='M' for x in v) and 'M' not in mods:continue
            p=parsed(typ,val,quantity=None,datums=datums,modifiers=mods,zone=zone,datum_maximum_material=datum_m,display_value=('Ø' if zone else '')+val,feature=typ)
            result.append(dict(p=p,b=box(f),raw=[' | '.join('/'.join(x) for x in tt)],reason='闭合公差框＋首格几何符号＋各单元独立文字',quality=4,detail={'symbol_score':score,'frame_id':f.get('candidate_id'),'cells':tt}))
        return result

    def parse_token(t):
        s=compact(t);r=False;u='mm'
        if s.endswith('MM'):s=s[:-2];explicit_mm=True
        else:explicit_mm=False
        if s.startswith('(') and s.endswith(')'):r=True;s=s[1:-1]
        m=re.fullmatch(r'R([azq])('+N+r')',s,re.I)
        if m:return parsed('表面粗糙度','R'+m[1].lower()+' '+m[2],unit='μm',display_value='R'+m[1].lower()+' '+m[2]),4
        m=re.fullmatch(r'('+N+r')([+-]'+N+r')?[xX×]('+N+r')°',s)
        if m:
            p=parsed('倒角',m[1]+'×'+m[3]+'°',display_value=m[1]+'×'+m[3]+'°',lower_deviation=m[2] if m[2] and m[2].startswith('-') else None,upper_deviation=m[2] if m[2] and m[2].startswith('+') else None);return p,4
        m=re.fullmatch(r'(?:(\d+)[xX×])?(Ø|R)?('+N+r')(°)?(?:±('+N+r')(?:°)?)?(MAX\.?|MIN\.?)?',s,re.I)
        if m:
            q,pre,v,ang,tol,lim=m.groups()
            if not (pre or ang or tol or lim or r or explicit_mm):return None
            typ='角度' if ang else '直径' if pre=='Ø' else '半径' if pre else '距离' if r else '长度'
            if pre and ang:return None
            if lim and tol:return None
            p=parsed(typ,v,quantity=int(q or 1),reference=r,unit='°' if ang else u,upper_deviation='+'+tol if tol else None,lower_deviation='-'+tol if tol else None)
            if lim:p['limit_mode']='max' if lim.upper().startswith('MAX') else 'min';p['upper_limit' if p['limit_mode']=='max' else 'lower_limit']=v
            disp=(pre or '')+v+('°' if ang else '')+(' '+lim.upper().strip('.') if lim else '')
            p['display_value']='('+disp+')' if r else disp
            return p,3 if pre or ang or tol or lim or r else 2
        return None

    def candidate_tokens(raw,markers,frames,root,image):
        out=[]
        def add(p,b,rawtext,quality,reason):
            if any(overlap(b,x)>.7 for x in markers) or any(overlap(b,x)>.85 for x in frames):return
            if any(x['p']==p and overlap(b,x['b'])>.75 for x in out):return
            out.append(dict(p=p,b=b,raw=rawtext,quality=quality,reason=reason))
        for l in raw:
            b=box(l);texts=[l]+[o for o in l.get('ocr_alternatives',[]) if box(o) and overlap(box(o),b)>.6]
            for a in texts:
                if a.get('confidence',1)<.85:continue
                m=parse_token(a['text'])
                if m:
                    p,q=m;add(p,box(a),[a['text']],q,'完整OCR/PDF尺寸语法')
            # Two independently observed readings of a split roughness prefix and value.
            if compact(l['text']).lower() not in ('ra','rz','rq') or l.get('confidence',1)<.9:continue
            h=b[3]-b[1];opts=[]
            for r in raw:
                c=box(r);t=compact(r['text'])
                if re.fullmatch(N,t) and r.get('confidence',1)>=.95 and 0<=c[0]-b[2]<=2.0*h and abs(center(c)[1]-center(b)[1])<.40*h and .45*h<c[3]-c[1]<1.5*h:opts.append((r,c,t))
            if len(opts)==1:
                r,c,t=opts[0];v=compact(l['text']).capitalize()+' '+t;add(parsed('表面粗糙度',v,unit='μm',display_value=v),union(b,c),[l['text'],r['text']],4,'同一行独立粗糙度前缀及数值')
        # Recover dual-unit stacked limits using two independent inch conversions,
        # alignment and order. This distinguishes limits from independent dimensions.
        stack_raw=list(raw)
        for l in raw:
            for a in l.get('ocr_alternatives',[]):
                if box(a) and a.get('confidence',0)>=.90 and overlap(box(l),box(a))>.6 and re.fullmatch(r'(?:'+N+r')(?:MM|IN)?',compact(a['text']),re.I):stack_raw.append(a)
        for l in stack_raw:
            m=re.fullmatch(N,compact(l['text']));b=box(l)
            if not m or l.get('confidence',1)<.95 or b[3]-b[1]>b[2]-b[0]:continue
            h=b[3]-b[1];v=m[0];x,y=center(b)
            if h<8:continue
            for r in stack_raw:
                mm=re.fullmatch('('+N+')MM',compact(r['text']),re.I);c=box(r)
                if not mm or r.get('confidence',1)<.90 or not .6*h<center(c)[1]-y<1.6*h or abs(c[0]-b[0])>.6*h or dec(v)<=dec(mm[1]):continue
                lo=mm[1];a=[];z=[]
                for k in stack_raw:
                    ktext=compact(k['text']);kb=box(k);yy=center(kb)[1]
                    if abs(kb[0]-b[0])>.8*h:continue
                    p=re.fullmatch(N,ktext);p2=re.fullmatch('('+N+')IN',ktext,re.I)
                    if p and .5*h<yy-center(c)[1]<1.65*h and abs(float(v)-float(p[0])*25.4)<.025:a.append(k)
                    if p2 and 1.3*h<yy-center(c)[1]<2.9*h and abs(float(lo)-float(p2[1])*25.4)<.025:z.append(k)
                if a and z:
                    bb=union(b,c,box(a[0]),box(z[0]));add(parsed('长度',v+'/'+lo,limit_mode='limits',upper_limit=v,lower_limit=lo,display_value=v+'/'+lo),bb,[l['text'],r['text'],a[0]['text'],z[0]['text']],5,'上下极限对齐且毫米/英寸双重换算一致')
        filtered=[]
        for c in out:
            p=c['p'];ambiguous=False
            for other in out:
                if other is c or overlap(c['b'],other['b'])<.72:continue
                q=other['p']
                if p['type']==q['type']=='半径' and p['value']!=q['value']:
                    ambiguous=True;break
                if p['type']==q['type'] and p.get('value')!=q.get('value') and p.get('upper_deviation') is not None and q.get('upper_deviation') is not None:
                    if len(str(q['value']))>len(str(p['value'])) and str(p['value']) in str(q['value']) and len(str(q['upper_deviation']))>=len(str(p['upper_deviation'])):ambiguous=True;break
                if p['type']==q['type'] and p.get('value')==q.get('value') and p.get('upper_deviation') and q.get('upper_deviation') and str(q['upper_deviation']).startswith(str(p['upper_deviation'])) and len(str(q['upper_deviation']))>len(str(p['upper_deviation'])):ambiguous=True;break
            if not ambiguous:filtered.append(c)
        return filtered

    def describe(p):
        typ=p['type'];v=p['value'];q=p.get('quantity') or 1;u='°' if p.get('unit')=='°' else ' μm' if p.get('unit')=='μm' else ' mm';qty=f'{q}处' if q>1 else ''
        if typ in ('圆度','同心度','位置度','垂直度','平行度','圆跳动','平面度'):
            s='所指'+('圆形轮廓' if typ in ('圆度','同心度','圆跳动') else '被测要素');ds=p.get('datums') or []
            if ds:s+='相对于基准'+'、'.join(ds)
            s+='的'+typ+('公差带直径' if p.get('zone')=='diameter' else '公差')+'为'+v+' mm'
            if 'CZ' in p.get('modifiers',[]):s+='，采用公共公差带（CZ）'
            if 'M' in p.get('modifiers',[]):s+='，采用最大实体要求'
            if p.get('datum_maximum_material'):s+='，基准'+'、'.join(p['datum_maximum_material'])+'采用最大实体要求'
            return s+'。'
        if typ=='表面粗糙度':return '所指表面的粗糙度为'+v+' μm。'
        if typ=='倒角':s='所指边缘的倒角为'+v;u=' mm'
        elif p.get('limit_mode')=='limits':return '所标注尺寸的上、下极限分别为'+p['upper_limit']+' mm和'+p['lower_limit']+' mm。'
        else:
            label={'半径':'圆弧半径','直径':'圆形轮廓的直径','长度':'尺寸','距离':'距离','角度':'角度'}.get(typ,typ);verb={'max':'不得超过','min':'不得小于'}.get(p.get('limit_mode'),'为');s=qty+('所指' if qty else '所标注的')+('参考' if p.get('reference') else '')+label+('均' if qty else '')+verb+v+u
        hi,lo=p.get('upper_deviation'),p.get('lower_deviation')
        if hi is not None and lo is not None and dec(hi) is not None and dec(hi)==-dec(lo) and dec(hi)>0:s+='，公差为±'+str(hi).lstrip('+')+u
        else:
            if hi is not None:s+='，上偏差为'+str(hi)+u
            if lo is not None:s+='，下偏差为'+str(lo)+u
        return s+'。'

    def update(old,m,c):
        p=copy.deepcopy(c['p']);b=c['b'];num=m.get('number') if m else None
        if p['type']=='表面粗糙度' and not old:p['quantity']=None
        desc=describe(p);warn='完整标注证据已恢复，结构、编号、数量及公差框修饰符仍需核对';p.update(raw_text=' '.join(c['raw']),normalized_text=' '.join(c['raw']),description=desc,review_reasons=[warn]);row=copy.deepcopy(old) if old else {}
        if old:row['c1229_previous']={k:copy.deepcopy(old.get(k)) for k in ('parsed','description','raw_texts','bbox_px','source_number','evidence')}
        evidence={'numbered_finish':{'reason':c['reason'],'raw':c['raw'],'detail':c.get('detail')}}
        if m:evidence['numbering']=copy.deepcopy(m)
        row.update(id=row.get('id') or 'NF-'+(num if num else f'{round(b[0])}-{round(b[1])}'),number=num,source_number=num,suggested_new_number=None,raw_texts=c['raw'],parsed=p,original_parsed=copy.deepcopy(p),bbox_px=b,bbox_scope='whole_annotation' if m else 'unresolved_original_number',reasons=[warn],evidence=evidence,status='review',inspection_confirmed=False,draw_new=False,errors=[],inspection_role='reference' if p['reference'] else 'candidate',description=desc,preview_rule_status='review',review_state='未复核',preview_warnings=[warn],review_suggestion=None,needs_human_review=True)
        for k in ('display_number','number_kind','bubble','number_reason'):row.pop(k,None)
        return row

    def apply(data,image,root,source=None,scope=None):
        root=Path(root);report={'version':VERSION,'changed':[],'added':[],'rejected':[]};data['c1229_numbered']=report
        np=root/'number'/'result.json';size=data.get('image_size_px');rows=data['items']
        if not np.is_file() or not size or list(image.size)!=size:return report
        nr=get(np);links=[m for m in nr.get('original_links',[]) if m.get('number') is not None and box(m)]
        if not links:return report
        # Only recover a missing row for a uniquely observed original marker.
        # Independent of the removed outline/fallback heuristics or drawing identity.
        numkey=lambda v:str(v).lstrip('0')
        existing={numkey(r['source_number']) for r in rows if r.get('source_number') is not None}
        freq=Counter(numkey(m['number']) for m in links)
        target_links=[m for m in links if freq[numkey(m['number'])]==1
                      and numkey(m['number']) not in existing
                      and (m.get('status')=='unresolved_link' or not m.get('dimension_id'))]
        report['eligible_original_numbers']=[m['number'] for m in target_links]
        if not target_links:return report
        raw=raw_rows(root,size);chars=char_lines(source,root,size);frames=frame_candidates(root,image,raw,chars,[box(m) for m in target_links])
        gp=next(iter(root.glob('geometry/*/geometry_result.json')),None);allframes=[box(x) for x in get(gp).get('frames',[]) if box(x)] if gp else []
        cands=frames+candidate_tokens(raw,[box(m) for m in links],allframes,root,image)
        # All observed markers remain competing spatial evidence; existing rows
        # are never overwritten by this supplement.
        plans=[]
        for m in target_links:
            old=None;mb=box(m);h=mb[3]-mb[1];mx,my=center(mb)
            opts=[]
            for c in cands:
                b=c['b'];g=gap(mb,b)/h;cx,cy=center(b)
                if g>1.2 or overlap(mb,b)>.20:continue
                if any(r is not old and overlap(box(r),b)>.65 for r in rows):continue
                # Reject nearer alternative markers: no numbering by arbitrary nearest text.
                other=[gap(box(o),b)/(box(o)[3]-box(o)[1]) for o in links if o is not m]
                if other and min(other)+.15<g:continue
                score=g+.12*min(abs(cx-mx),abs(cy-my))/h-.14*c['quality']
                opts.append((score,c))
            opts.sort(key=lambda x:x[0]);unique=[]
            for sc,c in opts:
                if any(overlap(c['b'],o['b'])>.70 and c['p']==o['p'] for _,o in unique):continue
                unique.append((sc,c))
            if unique and (len(unique)==1 or unique[1][0]-unique[0][0]>.22 or (unique[0][1]['quality']>unique[1][1]['quality'] and overlap(unique[0][1]['b'],unique[1][1]['b'])>.75)):plans.append((old,m,unique[0][1]))
        for old,m,c in plans:
            if any(b is not m and overlap(x['b'],c['b'])>.65 for a,b,x in plans):continue
            new=update(old,m,c)
            if scope:
                trial={'items':[new],'image_size_px':size,'counts':{}};scope(trial,image,root)
                if not trial['items']:report['rejected'].append(new['id']);continue
            if old:
                idx=next(i for i,r in enumerate(rows) if r is old);rows[idx]=new;report['changed'].append({'number':m['number'],'old':old['parsed'],'new':new['parsed'],'reason':c['reason']})
            else:
                if any(r['id']==new['id'] for r in rows):continue
                rows.append(new);report['added'].append({'number':m['number'],'new':new['parsed'],'reason':c['reason']})
        counts=data.setdefault('counts',{});counts.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows));counts.update(Counter(r.get('review_state','未复核') for r in rows))
        return report
    return _MergedNamespace(**locals())
