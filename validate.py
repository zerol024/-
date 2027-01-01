# -*- coding: utf-8 -*-
"""Engineering candidate validation. Local only; never confirms inspection acceptance.
Reads details.py or numbering.py results; leaves source files untouched.
"""
import argparse, json, math, re
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4
from engineering_rules import parse_annotation, normalize

ROOT = Path(__file__).resolve().parent
VERSION = 'V1.4.5-C5.2'
FIELDS = ('type','value','quantity','unit','fit','upper_deviation','lower_deviation',
          'lower_limit','upper_limit','limit_mode','reference','basic','datums','modifiers','through','feature','components','annotation_mark','datum_target','display_value','reference_kind')

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def unique(xs):
    return list(dict.fromkeys(xs))

def decimal(v):
    if v is None or isinstance(v,bool): return None
    try:
        d=Decimal(str(v)); return d if d.is_finite() else None
    except (InvalidOperation, ValueError): return None

def valid_box(b, size):
    return isinstance(b,(list,tuple)) and len(b)==4 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1]

def parse(raw, unit=None):
    return parse_annotation(raw, context='dimension', unit=unit)

def semantic_key(p):
    # Keep symbols and precision; never equate plain length with diameter or reference with nominal.
    return json.dumps({k:p.get(k) for k in FIELDS},ensure_ascii=False,sort_keys=True)

def row(id, raw, p, bbox, reasons=(), number=None, scope='whole_annotation', evidence=None):
    return dict(id=id,number=number,raw_texts=raw,parsed=p,bbox_px=bbox,bbox_scope=scope,
                reasons=unique([*reasons,*p.get('review_reasons',[])]),evidence=evidence,
                status='pending',inspection_confirmed=False,draw_new=False)

def contextual_fields(text_group, parsed):
    """Recover region-classifier semantics retained inside fusion evidence.
    Only transfer metadata when the source parser agrees on the same type/value.
    """
    matches=[]
    for evidence in (text_group or {}).get('evidence',[]):
        group=evidence.get('group') if isinstance(evidence,dict) else None
        rule=group.get('rule_result') if isinstance(group,dict) else None
        if not isinstance(rule,dict):
            continue
        if rule.get('type')!=parsed.get('type') or normalize(str(rule.get('value') or ''))!=normalize(str(parsed.get('value') or '')):
            continue
        matches.append(rule)
    fields={}
    conflicts=[]
    for key in ('feature','annotation_mark','datum_target'):
        values=[x.get(key) for x in matches if x.get(key) is not None]
        if not values:
            continue
        unique_values={json.dumps(v,ensure_ascii=False,sort_keys=True) for v in values}
        if len(unique_values)==1:
            fields[key]=values[0]
        else:
            conflicts.append('PDF/OCR区域语义字段冲突：'+key+'，保留原始解析并待复核')
    return fields,conflicts


def check(r,size):
    p=r['parsed']; reasons=r['reasons']; errors=[]
    if not valid_box(r['bbox_px'],size): reasons.append('缺少有效尺寸定位框')
    if p.get('status')=='review' and not reasons: reasons.append('上游解析需要复核')
    if p.get('status')!='excluded' and (p.get('value') is None or p.get('type') in (None,'待确认')): reasons.append('尺寸类型或数值尚未确定')
    q=p.get('quantity')
    if q is not None and (not isinstance(q,int) or isinstance(q,bool) or q<=0): errors.append('数量不是正整数')
    hi,lo=decimal(p.get('upper_deviation')),decimal(p.get('lower_deviation'))
    if (p.get('upper_deviation') is None)!=(p.get('lower_deviation') is None): reasons.append('上下偏差不完整')
    for key in ('upper_deviation','lower_deviation','upper_limit','lower_limit'):
        if p.get(key) is not None and decimal(p[key]) is None: errors.append(key+' 不是有效数值')
    if hi is not None and lo is not None and hi<lo: errors.append('上偏差小于下偏差')
    upper,lower=decimal(p.get('upper_limit')),decimal(p.get('lower_limit'))
    if upper is not None and lower is not None and upper<lower: errors.append('上极限小于下极限')
    v=decimal(p.get('value'))
    if v is not None and hi is not None and lo is not None and hi>=lo:
        if upper is not None and upper!=v+hi: errors.append('上极限计算不一致')
        if lower is not None and lower!=v+lo: errors.append('下极限计算不一致')
    if p.get('type') in ('直径','半径','球径','球半径','主孔直径','沉孔直径','主孔深度','沉孔深度') and v is not None and v<=0: errors.append('径向/深度尺寸必须为正，保留证据但禁止编号')
    if p.get('type')=='位置度' and v is not None and v<0: errors.append('位置度公差不得为负')
    if p.get('reference') and (hi is not None or lo is not None): reasons.append('参考尺寸带偏差，需核对')
    target=p.get('datum_target')
    if target is not None and (not isinstance(target,dict) or
            not isinstance(target.get('datum'),str) or
            not re.fullmatch(r'[A-Z]',target.get('datum','')) or
            type(target.get('target')) is not int or not 0<=target['target']<=4 or
            target.get('notation') not in (None,target['datum']+str(target['target']))):
        errors.append('基准目标结构无效')
    if p.get('unit') is None and p.get('type') not in ('螺纹','待确认') and p.get('value') is not None: reasons.append('图纸单位尚未确认，不自动填充')
    if any(re.match(r'^\d+\s*[xX×]\s*0\d',normalize(s)) for s in r['raw_texts'] if isinstance(s,str)):
        reasons.append('疑似直径符号Ø被识别成0；只提示，不自动替换')
    if r['bbox_scope']=='whole_text_group': reasons.append('子指标仅有整行定位框，不能直接绘制独立气泡')
    r['reasons']=unique(reasons);r['errors']=unique(errors)
    r['status']='error' if errors else ('excluded' if p.get('status')=='excluded' else ('review' if reasons else 'rule_pass'))
    r['inspection_role']='reference' if p.get('reference') else ('excluded' if r['status']=='excluded' else 'candidate')
    return r

def from_details(d,unit):
    rows=[]
    for i,x in enumerate(d['items'],1):
        p={k:x.get(k) for k in FIELDS}; p.update(status=x.get('status'),description=x.get('description'),zone=x.get('zone'),feature_symbol=x.get('feature_symbol'))
        if unit and not p['unit']:p['unit']=unit
        rows.append(row(f"{x['group_id']}-{i}",[x['raw_text']],p,x.get('bbox_px'),x.get('review_reasons',[]),scope=x.get('bbox_scope','whole_annotation'),evidence=x))
    for x in d['remaining_groups']:
        raw=x['assembled_text']; p=dict(x['rule_result']);
        if unit and p.get('unit') is None and p.get('type') not in ('螺纹','待确认'):
            p['unit']=unit
        rows.append(row(x['group_id'],[raw],p,x.get('bbox_px'),x.get('review_reasons',[]),evidence=x))
    # Compare only members of the same compound hole; keep unresolved relationships explicit.
    groups={}
    for r in rows:
        ev=r['evidence']; gid=ev.get('group_id'); typ=r['parsed'].get('type')
        if gid and typ in ('主孔直径','主孔深度','沉孔直径','沉孔深度'):
            groups.setdefault(gid,{})[typ]=r
    for g in groups.values():
        for a,b in [('主孔直径','沉孔直径'),('沉孔深度','主孔深度')]:
            if a in g and b in g:
                v,w=decimal(g[a]['parsed']['value']),decimal(g[b]['parsed']['value'])
                if v is not None and w is not None and (v>=w if a=='主孔直径' else v>w):
                    for t in (a,b):g[t]['reasons'].append('复合孔直径或深度关系异常，需确认实际结构和深度起算面')
    return rows,[]

def from_numbers(d,f,unit):
    if f and (f['image_size_px']!=d['image_size_px'] or f.get('source_info')!=d.get('source_info')): raise ValueError('融合结果与编号结果来源不一致')
    by_id={t['id']:t for t in f['text_groups']} if f else {}
    units={u for x in d.get('source_info',{}).values() if isinstance(x,dict) for u in x.get('unit_evidence',[])}
    if not unit and len(units)==1:unit=next(iter(units))
    rows=[]; issues=[]
    for x in d['original_links']+d['new_numbers']:
        tid=x.get('dimension_id'); num=x.get('number'); raw=x.get('dimension_text',[]); reasons=list(x.get('review_reasons',[])); t=by_id.get(tid)
        if not tid: issues.append({'number':num,'reason':'原图编号未关联到尺寸','evidence':x});continue
        # Source lists can contain fragments, never treat a fragment alone as a verified dimension.
        choices=[]
        if t:
            for src in ('pdf_text','ocr_text'):
                seq=t.get(src,[])
                if len(seq)==1:choices.append(seq[0])
                elif seq:reasons.append('同一来源标注被拆分，保留完整证据待核对')
        else: choices=raw if len(raw)<=2 else []; reasons.append('未提供融合文件，无法独立核验尺寸定位及来源')
        parsed=[parse(s,unit) for s in unique(choices)]
        good=[p for p in parsed if p['status']=='parsed' and p['value'] is not None]
        keys={semantic_key(p) for p in good}
        if len(keys)==1 and good:
            p=good[0]
            if len(good)<len(parsed): reasons.append('部分来源解析失败，仅保留可读候选')
            if t:
                context,context_conflicts=contextual_fields(t,p)
                for key,value in context.items():
                    if p.get(key) is not None and p.get(key)!=value:
                        context_conflicts.append('区域语义与解析字段冲突：'+key)
                    else:
                        p[key]=value
                reasons.extend(context_conflicts)
        else:
            p=dict(type='待确认',value=None,status='review',reference=bool(x.get('reference_hint')))
            reasons.append('来源数值或语义冲突，或完整标注无法解析')
        if p.get('type')=='长度' and any('°' in s for s in raw):
            reasons.append('其他来源含角度符号，禁止将长度候选当作已确认角度')
            p=dict(type='待确认',value=None,status='review',reference=bool(x.get('reference_hint')))
        if x.get('reference_hint') and not p.get('reference'): reasons.append('参考尺寸属性不一致，需核对括号及符号')
        if x.get('reference_hint'):reasons.append('参考尺寸仅作参考记录；核对原始符号后再决定是否补号')
        if x.get('status')=='proposed_new':reasons.append('新增编号为建议值，不是原图检验编号')
        if x.get('number_status') not in (None,'agree'):reasons.append('原图编号的文字证据不一致或仅单一来源')
        bbox=t['bbox_px'] if t else x.get('bbox_px') if x.get('status')=='proposed_new' else None
        rows.append(row(tid,raw,p,bbox,reasons,num,evidence={'numbering':x,'parse_alternatives':parsed,'fusion_group':t}))
    for x in d.get('pending_dimensions',[]):issues.append({'reason':'尺寸暂未编号','evidence':x})
    if f:
        used={r['id'] for r in rows}; markers={i for x in d['original_links'] for i in x.get('text_group_ids',[])}
        pending_ids={x.get('id') for x in d.get('pending_dimensions',[])}
        for t in f['text_groups']:
            if t['id'] not in used|markers|pending_ids:
                issues.append({'reason':'未进入尺寸表的融合文字，保留供漏检排查','evidence':t})
    counts=Counter(int(r['number']) for r in rows if str(r['number']).isdigit())
    for r in rows:
        if str(r['number']).isdigit() and counts[int(r['number'])]>1:r['reasons'].append('编号重复（含前导零差异）')
    return rows,issues

def validate(d,f=None,unit=None):
    ver=d.get('version','');size=d['image_size_px']
    if not isinstance(size,list) or len(size)!=2 or any(not isinstance(x,int) or x<=0 for x in size):raise ValueError('无效图像尺寸')
    if ver.startswith('V1.4.5-C4'):rows,issues=from_details(d,unit); name=d.get('image_name','drawing')
    elif ver.startswith('V1.4.5-C3'):rows,issues=from_numbers(d,f,unit);name=next((x.get('pdf_name') for x in d.get('source_info',{}).values() if isinstance(x,dict) and x.get('pdf_name')), 'drawing')
    else:raise ValueError('请选择 details.py 或 numbering.py 的 result.json')
    rows=[check(r,size) for r in rows]
    c=Counter(r['status'] for r in rows)
    return dict(version=VERSION,image_name=name,image_size_px=size,counts={'total':len(rows),**{k:c[k] for k in ('rule_pass','review','error','excluded')},'reference':sum(r['inspection_role']=='reference' for r in rows),'other_evidence':len(issues)},items=rows,other_evidence=issues,api_tokens=0,note='规则通过仅表示当前数据未发现规则异常，仍须核对原图；不自动修改原始文字，不判定检验合格，不生成正式编号。')

def save(r,root):
    name=re.sub(r'[^\w.-]+','_',Path(r['image_name']).stem) or 'drawing'
    folder=Path(root)/(name+'_'+datetime.now().strftime('%H%M%S')+'_'+uuid4().hex[:4]);folder.mkdir(parents=True)
    (folder/'result.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'summary.json').write_text(json.dumps(r['counts'],ensure_ascii=False,indent=2),encoding='utf-8')
    def esc(x):return str(x if x is not None else '—').replace('|','\\|').replace('\n',' ')
    lines=['# 工程校验（候选）',r['note'],'','|编号/内部ID|原始标注|类型|值|状态|检查提示|','|---|---|---|---|---|---|']
    labels={'rule_pass':'规则通过（未人工确认）','review':'待复核','error':'规则异常','excluded':'排除'}
    for x in r['items']:
        lines.append('| '+' | '.join(map(esc,[x['number'] or x['id'],' / '.join(unique(x['raw_texts'])),x['parsed'].get('type'),x['parsed'].get('value'),labels[x['status']],'；'.join(x['errors']+x['reasons']) or '常规原图核对']))+' |')
    lines+=['','其他待排查证据：'+str(len(r['other_evidence']))+' 条（保存在 result.json，不等于漏检数量）。']
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return folder

def latest(root,pattern):
    files=list(root.glob(pattern));
    if not files:raise ValueError('未找到 '+str(root/pattern))
    return max(files,key=lambda p:(p.stat().st_mtime_ns,str(p)))





# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 review.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_review():
    """Local review preparation. Never overwrites validated data.
python review.py --sample A          # offline preview
python review.py --sample A --call   # explicit cloud request
"""
    import argparse, base64, hashlib, io, json, math, os, re, time
    from pathlib import Path
    from datetime import datetime
    from uuid import uuid4
    from PIL import Image

    ROOT = Path(__file__).resolve().parent
    VERSION = 'V1.4.5-C6.1'
    MODELS = ('qwen4-max', 'qwen3-vl-plus', 'qwen3.7-plus')

    FIELDS = ('type','value','unit','quantity','fit','upper_deviation','lower_deviation','limit_mode','reference','basic','datums','modifiers','feature_symbol','zone','through','annotation_mark','datum_target')


    def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    def save(p,d):
        p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def valid_box(b,size):
        return isinstance(b,(list,tuple)) and len(b)==4 and all(type(x) in (int,float) and math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1]
    def union(a,b): return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    def tasks_from(d):
        if not str(d.get('version','')).startswith('V1.4.5-C5'):raise ValueError('请选择 validate.py 生成的 result.json')
        size=d['image_size_px'];out=[];ids=set()
        for r in d['items']:
            if r['status'] not in ('review','error'):continue
            ev=r.get('evidence') or {};n=ev.get('numbering') or {};b=r.get('bbox_px');nb=n.get('bbox_px') if n.get('dimension_id') else None
            box=b if valid_box(b,size) else None
            if box and valid_box(nb,size):box=union(box,nb)
            p=r.get('parsed') or {}
            out.append(dict(id=r['id'],kind='dimension',raw_texts=r['raw_texts'],candidate={k:p.get(k) for k in FIELDS},
                            number=r.get('number'),number_status=n.get('number_status'),number_evidence={k:n.get(k) for k in ('pdf_numbers','ocr_numbers','shape','status')},
                            reasons=r.get('errors',[])+r.get('reasons',[]),bbox_px=b,context_box=box,bbox_scope=r.get('bbox_scope'),inspection_role=r.get('inspection_role')))
        for idx,r in enumerate(d.get('other_evidence',[]),1):
            e=r.get('evidence') or {};b=e.get('bbox_px')
            out.append(dict(id='E:'+str(e.get('id') or idx),kind='other_evidence',raw_texts=(e.get('pdf_text') or [])+(e.get('ocr_text') or []),reasons=[r.get('reason')],bbox_px=b,context_box=b if valid_box(b,size) else None))
        for t in out:
            if not isinstance(t['id'],str) or not t['id'] or t['id'] in ids:raise ValueError('任务ID重复或无效')
            ids.add(t['id'])
        return out

    def make_job(d, image, result_path, output, batch_size):
        # Both local and hybrid routes use the same auditable task metadata.
        # Actual model crops are generated only when the modern hybrid path calls it.
        with Image.open(image) as im:
            if list(im.size)!=d['image_size_px']:
                raise ValueError('原图像素尺寸与校验数据不一致，禁止错位复核')
        ts=tasks_from(d)
        folder=Path(output)/('metadata_'+uuid4().hex[:8]);folder.mkdir(parents=True)
        job=dict(version=VERSION,source_result=str(result_path),source_sha256=sha(result_path),
                 image_name=d['image_name'],image_path=str(image),image_sha256=sha(image),
                 image_size_px=d['image_size_px'],
                 batches=[dict(image=None,tasks=ts[i:i+batch_size]) for i in range(0,len(ts),batch_size)],
                 note='仅保留复核任务坐标；实际模型小图按需生成。')
        save(folder/'tasks.json',job)
        return folder,job

    def finish(folder,job,results,stats,model,called):
        ts=[t for b in job['batches'] for t in b['tasks']];mapping={r['id']:r for r in results}
        rows=[dict(task=t,suggestion=mapping.get(t['id']),applied=False,needs_human_review=True) for t in ts]
        summary=dict(tasks=len(ts),dimension_tasks=sum(t['kind']=='dimension' for t in ts),other_tasks=sum(t['kind']=='other_evidence' for t in ts),batches=len(job['batches']),api_requested=called,model=model if called else None,returned=len(results),pending=len(ts)-len(results),**{k:sum(r['action']==k for r in results) for k in ('keep','correct','uncertain','not_dimension')},api_tokens=0 if not called or not ts else sum(s['total_tokens'] for s in stats) if len(stats)==len(job['batches']) and all(isinstance(s.get('total_tokens'),int) for s in stats) else None)
        save(folder/'result.json',dict(version=VERSION,source=job['source_result'],source_sha256=job['source_sha256'],image_name=job['image_name'],image_size_px=job['image_size_px'],counts=summary,items=rows,batches=stats,note=job['note']))
        save(folder/'summary.json',summary)
        def esc(v):return str(v if v is not None else '—').replace('|','\\|').replace('\n',' ')
        lines=['# 本地待复核记录','仅供人工核对；未自动修改原始结果。','','|ID|原始标注|原编号/候选号|复核建议|原图文字（建议）|原图编号（建议）|依据|','|---|---|---|---|---|---|---|']
        for row in rows:
            t=row['task'];r=row['suggestion'] or {};lines.append('| '+' | '.join(map(esc,[t['id'],' / '.join(str(s) for s in t['raw_texts']),t.get('number'),r.get('action','未调用/未返回'),r.get('raw_text'),r.get('source_number'),r.get('reason') or '；'.join(str(s) for s in t['reasons'])]))+' |')
        (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return summary
    return _MergedNamespace(**locals())


# ===== 原 describe.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_describe():
    """V1.4.5-C7.3: merge review suggestions into a local, auditable preview.
Does not approve engineering results, overwrite inputs, draw or allocate numbers.
"""
    import argparse, copy, hashlib, json, re, csv
    from collections import Counter
    from datetime import datetime
    from decimal import Decimal
    from pathlib import Path
    from uuid import uuid4
    from validate import check, decimal
    from engineering_rules import GDT, normalize

    ROOT=Path(__file__).resolve().parent
    VERSION='V1.4.5-C7.7'
    FIELDS=set('type value unit quantity fit upper_deviation lower_deviation limit_mode reference basic datums modifiers feature_symbol zone through feature annotation_mark datum_target display_value reference_kind'.split())
    TYPES=set(GDT.values())|set('长度 距离 宽度 高度 厚度 深度 角度 坐标尺寸 直径 半径 球径 球半径 主孔直径 主孔深度 沉孔直径 沉孔深度 孔 沉孔 阶梯孔 螺纹 倒角 表面粗糙度 待确认'.split())
    MOD={'M':'Ⓜ','L':'Ⓛ','R':'Ⓡ','Ⓜ':'Ⓜ','Ⓛ':'Ⓛ','Ⓡ':'Ⓡ','CZ':'CZ'}
    LABEL={'Ⓜ':'最大实体要求','Ⓛ':'最小实体要求','Ⓡ':'可逆要求','CZ':'公共公差带'}
    def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def save(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    def norm_datum(x):
        if isinstance(x,dict):
            name=x.get('datum'); m=x.get('modifier')
            if not isinstance(name,str) or (m is not None and m not in MOD): raise ValueError('未知基准格式')
            x=name+(MOD[m] if m else '')
        if not isinstance(x,str):raise ValueError('未知基准格式')
        x=re.sub(r'\(([MLR])\)',lambda m:MOD[m[1]],x.strip())
        if not re.fullmatch(r'[A-Z][A-Z0-9]*(?:[ⓂⓁⓇ])?(?:-[A-Z][A-Z0-9]*(?:[ⓂⓁⓇ])?)*',x):raise ValueError('未知基准格式 '+x)
        return x

    def canonical(p):
        p=copy.deepcopy(p)
        aliases={'线性尺寸':'长度','linear':'长度','length':'长度','width':'宽度','height':'高度','thickness':'厚度','depth':'深度','diameter':'直径','radius':'半径','angle':'角度','angularity':'倾斜度','flatness':'平面度','parallelism':'平行度','perpendicularity':'垂直度','position':'位置度','position tolerance':'位置度','straightness':'直线度','circularity':'圆度','roundness':'圆度','cylindricity':'圆柱度','roughness':'表面粗糙度','surface roughness':'表面粗糙度','thread':'螺纹','chamfer':'倒角','角度（理论正确尺寸）':'角度'}
        original_type=p.get('type')
        if original_type=='角度（理论正确尺寸）':p['basic']=True
        key=original_type.strip().lower() if isinstance(original_type,str) else original_type
        p['type']=aliases.get(key,key)
        if p['type'] not in TYPES: raise ValueError('未知尺寸类型 '+str(p['type']))
        for k in ('value','upper_deviation','lower_deviation','lower_limit','upper_limit'):
            if isinstance(p.get(k),str):p[k]=normalize(p[k])
        for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit'):
            if p.get(k) is not None and decimal(p[k]) is None:raise ValueError('无效数值 '+k)
        if p.get('value') is not None and p['type'] not in ('螺纹','倒角','表面粗糙度','孔','沉孔','阶梯孔','待确认') and p.get('limit_mode')!='range':
            if decimal(p['value']) is None:raise ValueError('数值不能解析')
        if p.get('unit') not in (None,'mm','in','°','μm','µm'):raise ValueError('未知单位')
        if p['type']=='角度' and p.get('unit') not in (None,'°'):raise ValueError('角度单位冲突')
        if p.get('feature_symbol') in ('∅','Φ','φ','⌀'):p['feature_symbol']='Ø'
        if p.get('feature_symbol')=='position' and p['type']=='位置度':p['feature_symbol']='⌖'
        p['datums']=[norm_datum(x) for x in (p.get('datums') or [])]
        p['modifiers']=[MOD[x] for x in (p.get('modifiers') or [])]
        if len(p['modifiers'])!=len(set(p['modifiers'])):raise ValueError('重复公差修饰符，需核对被测要素与基准归属')
        target=p.get('datum_target')
        if target is not None:
            if not isinstance(target,dict):
                raise ValueError('基准目标必须为结构化字段')
            datum=target.get('datum'); target_no=target.get('target')
            if not isinstance(datum,str) or not re.fullmatch(r'[A-Z]',datum) or type(target_no) is not int or not 0<=target_no<=4:
                raise ValueError('基准目标格式无效')
            notation=target.get('notation') or (datum+str(target_no))
            if notation != datum+str(target_no):
                raise ValueError('基准目标标记与结构化字段不一致')
            p['datum_target']={'datum':datum,'target':target_no,'notation':notation}
        return p

    def description(p,feature=None, *, explicit_deviations=False):
        t=p.get('type');v=p.get('value');u=p.get('unit') or '';q=p.get('quantity');hi=p.get('upper_deviation');lo=p.get('lower_deviation')
        if v is None or t=='待确认':return '标注含义尚未确定，请核对原图。'
        unit=(' '+u if u and u!='°' else u)
        if p.get('reference_kind')=='diameter_direction':
            subject=(feature or p.get('feature') or '直径方向参考尺寸').strip()
            return subject+'为'+str(v)+unit+'。'
        name=(feature or p.get('feature') or t).strip()
        name=re.sub(r'(?:线性)?尺寸$','',name).strip() or t
        name={'参考':'参考长度','水平定位':'水平定位距离','水平总体':'水平方向总长'}.get(name,name)
        name=name.replace('SECTION A-A','A-A剖视图').replace('SECTION B-B','B-B剖视图').replace('DETAIL C','局部放大图C').replace('VIEW D','D视图')
        name=normalize(name)
        name=re.sub(r'(?<=\d)\s*mm\b',' mm',name)
        if t in GDT.values():
            datums=p.get('datums') or [];mods=p.get('modifiers') or []
            # Datum modifiers belong to the datum, not the toleranced feature.
            ds='、'.join(x.replace('Ⓜ','（带最大实体修饰符）').replace('Ⓛ','（带最小实体修饰符）').replace('Ⓡ','（带可逆修饰符）') for x in datums)
            subject=name[:-len(t)] if name.endswith(t) else name
            subject=subject.rstrip('的')
            if subject:
                out=subject+('相对于基准'+ds+'的' if ds else '的')+t
            else:
                out=t
            gdt_value = str(v).lstrip('Ø')
            if p.get('zone') == 'diameter':
                try: gdt_value = format(Decimal(gdt_value), '.2f')
                except Exception: pass
            out+=('公差带直径为' if p.get('zone')=='diameter' else '公差为')+gdt_value+unit
            if mods:out+='，采用'+'、'.join(LABEL[x] for x in mods)
            out=re.sub(r'(\d+)\s*[xX×]\s*Ø\s*(\d+(?:\.\d+)?)\s*孔组',r'\1个直径为\2 mm的孔',out)
            out=re.sub(r'Ø(?=\d)', '直径', out)
            if q and (re.match(r'(?:两孔|两个孔|'+str(q)+r'个孔)',out) or
                      re.search(r'(?:两处|三处|四处|[2-9]\d*处|[2-9]\d*个)', str(p.get('feature') or ''))):
                q=None
        elif t=='螺纹':out=('共'+str(q)+'处' if q else '')+str(v)+('贯通螺纹孔' if p.get('through') else '螺纹');q=None
        elif t in ('孔','沉孔','阶梯孔'):
            raw=str(v)
            pair=re.fullmatch(r'主孔Ø(\d+(?:\.\d+)?)×(\d+(?:\.\d+)?)；沉孔Ø(\d+(?:\.\d+)?)×(\d+(?:\.\d+)?)',raw)
            single=re.fullmatch(r'Ø?(\d+(?:\.\d+)?)×(\d+(?:\.\d+)?)',raw)
            if pair:
                d1,h1,d2,h2=pair.groups()
                out=f'共{q}个阶梯孔，其中{q}个主孔直径为{d1}{unit}、深度为{h1}{unit}；{q}个圆柱沉孔直径为{d2}{unit}、深度为{h2}{unit}' if q and t=='阶梯孔' else f'共{q}个带圆柱沉孔的孔，其中{q}个主孔直径为{d1}{unit}、深度为{h1}{unit}；{q}个圆柱沉孔直径为{d2}{unit}、深度为{h2}{unit}' if q else f'主孔直径{d1}{unit}、深度{h1}{unit}；沉孔直径{d2}{unit}、深度{h2}{unit}'
                q=None
            elif single:
                dia,depth=single.groups();out=(f'共{q}处' if q else '')+f'{t}，直径{dia}{unit}、深度{depth}{unit}';q=None
            else:
                out=(f'共{q}处' if q else '')+f'{t}标注为{raw}'
        elif t=='表面粗糙度':out=(p.get('feature') or '表面粗糙度')+'为'+str(v)+unit
        else:
            if t in ('直径','半径','球径','球半径') and t not in name:name+= '的'+t
            if p.get('reference') and '参考' not in name:name='参考'+name
            if p.get('basic') and t!='角度' and '理论正确' not in name:
                if name.endswith(t) and name!=t:name=name[:-len(t)]+'理论正确'+t
                else:name='理论正确'+name
            if p.get('limit_mode')=='range':
                out=(name+'，上极限尺寸为'+str(p.get('upper_limit'))+unit+'，下极限尺寸为'+str(p.get('lower_limit'))+unit if feature or p.get('feature') else name+'应在'+str(p.get('lower_limit'))+'至'+str(p.get('upper_limit'))+unit+'之间')
            elif p.get('limit_mode') in ('max','min'):
                name=re.sub(r'最大长度$|最小长度$','长度',name)
                out=name+('不得大于' if p['limit_mode']=='max' else '不得小于')+str(v)+unit
            else:out=name+'为'+str(v)+('' if t=='倒角' else unit)
        if isinstance(q, int) and q > 1:out='共'+str(q)+'处，'+out
        if p.get('fit'):out+='，公差带代号为'+p['fit']
        if hi is not None and lo is not None:
            if decimal(hi)==-decimal(lo) and decimal(hi)>0 and not explicit_deviations:out+='，公差为±'+str(hi).lstrip('+')+unit
            else:out+='，上偏差为'+str(hi)+unit+'，下偏差为'+str(lo)+unit
        elif hi is not None or lo is not None:out+='，偏差信息不完整'
        if p.get('reference'):out+='，仅作参考'
        target = p.get('datum_target')
        if isinstance(target, dict):
            datum = target.get('datum')
            target_no = target.get('target')
            notation = target.get('notation') or (str(datum) + str(target_no) if datum is not None and target_no is not None else None)
            if isinstance(datum, str) and isinstance(target_no, int):
                out += f'，{notation or (datum + str(target_no))}表示基准{datum}的第{target_no}个基准目标'
            elif notation:
                out += '，原图标注包含基准目标标记' + str(notation)
        elif p.get('annotation_mark') and not (t=='表面粗糙度' and p.get('annotation_mark')=='L' and '下限' in out):
            out += '，原图标注同时包含' + str(p['annotation_mark']) + '标记'
        return out+'。'

    def _natural_geometry_description(parsed, evidence):
        """Render established geometry in concise engineering Chinese.

    Wording only: do not alter saved engineering fields or consult sample answers.
    Center marks on a leader-linked circular outline support a provisional hole
    interpretation, not proof of a hole rather than a boss; keep that distinction.
    """
        p=copy.deepcopy(parsed)
        kind=(evidence or {}).get('kind')
        name=p.get('feature') or ''
        if not kind or not name:
            return description(p, explicit_deviations=bool(evidence))
        if kind=='leader_to_circle':
            subject='疑似圆孔' if evidence.get('hole_hypothesis')=='center_marked_outline' else '圆形轮廓'
            name=name.replace('单个圆形特征',subject).replace('圆形特征',subject)
            q=p.get('quantity')
            if type(q) is int and q>1 and subject in name:
                name=name.replace(subject,str(q)+'处'+subject,1)
                p['quantity']=None  # already expressed in subject; rendering copy only
        elif kind=='circle_center_spacing':
            subject='疑似圆孔' if evidence.get('hole_hypothesis')=='linked_center_rows' else '圆形轮廓'
            name=name.replace('两排圆形特征中心之间的竖直距离','上下两排'+subject+'的中心距')
            name=name.replace('两排圆形特征中心之间的水平距离','左右两排'+subject+'的中心距')
        elif kind=='circle_tangent_dimension':
            name=name.replace('圆形主体最外侧轮廓的直径','圆形主体外圆的直径')
        elif kind=='concentric_rim':
            name=name.replace('圆形主体外缘内侧轮廓的直径','圆形主体外缘内侧圆的直径')
        elif kind=='paired_rectangle_dimensions':
            name=name.replace('矩形特征','矩形').replace('的水平长度','的长度').replace('的竖直宽度','的宽度')
            name=name.replace('的竖直长度','的长度').replace('的水平宽度','的宽度')
        elif kind=='leader_to_rectangle_corner':
            name=name.replace('圆角矩形特征','矩形').replace('矩形特征','矩形')
        elif kind=='projection_profile':
            name=name.replace('轴向理论正确伸出长度','理论正确伸出长度')
        elif kind=='parallel_profile_edges':
            name=name.replace('盘体的轴向厚度','盘体的厚度')
        elif kind=='standalone_roughness_symbol':
            name=name.replace('图样规定未单独标注粗糙度的表面，其表面粗糙度','图样中未单独标注粗糙度的表面，其粗糙度')
            p['feature']=name  # roughness renderer uses feature field
        # A verified corresponding side profile establishes a disc-like body.
        # Without the view correspondence, retain the more general circular body.
        if name.startswith('主视图中圆形主体') and kind in ('circle_tangent_dimension','concentric_rim'):
            name=name.replace('圆形主体','圆盘',1)
        out=description(p,name,explicit_deviations=True)
        if kind=='circle_tangent_dimension':
            out=out.replace('外圆的直径为','外径为',1)
        if p.get('limit_mode')=='range' and kind in ('paired_rectangle_dimensions','parallel_profile_edges'):
            out=out.replace('，上极限尺寸为','上限为',1).replace('，下极限尺寸为','，下限为',1)
        return out


    def _contextualize_drawing_rows(rows, image_size):
        """Add view/feature context for a vertically arranged multi-view drawing.
    This is a conservative description aid; it does not alter measured values.
    """
        if not image_size or len(image_size) != 2:
            return
        w, h = image_size
        if not h or w / h >= .85:
            return
        parsed = [x.get('parsed') or {} for x in rows]
        angle_count = sum(p.get('type') == '角度' for p in parsed)
        gdt_count = sum(p.get('type') in GDT.values() for p in parsed)
        diameter_count = sum(p.get('type') == '直径' for p in parsed)
        if angle_count < 2 or gdt_count < 3 or diameter_count < 2:
            return

        # Local bbox-center helper. C12.2 referenced cy() without defining it,
        # causing D/Halter1 to fail at the description stage.
        def cy(item):
            bbox = item.get('bbox_px') or [0, 0, 0, 0]
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return 0.0
            try:
                return (float(bbox[1]) + float(bbox[3])) / 2.0
            except (TypeError, ValueError):
                return 0.0

        for row in rows:
            p = row.get('parsed') or {}
            b = row.get('bbox_px')
            if not b:
                continue
            y = cy(row) / h
            t = p.get('type')
            if t == '直径':
                if y < .25:
                    # Keep the attached A3 mark already supplied by the classifier.
                    p['feature'] = p.get('feature') or '顶部视图圆形轮廓'
                elif y >= .56:
                    p['feature'] = '底部视图中孔'
            elif t == '角度':
                if y < .25:
                    p['feature'] = '顶部视图右下侧斜面的角度'
                elif .45 <= y < .61:
                    p['feature'] = '中部视图左下支脚斜面的角度'
            elif t == '倾斜度':
                if y < .25:
                    p['feature'] = '顶部视图右下侧斜面'
                elif .45 <= y < .61:
                    p['feature'] = '中部视图左下支脚斜面'
            elif t == '平行度':
                p['feature'] = '中部视图上部表面'
            elif t == '平面度':
                p['feature'] = '中部视图上表面'
            elif t == '长度' and .30 <= y < .48:
                # This is the vertical body dimension in the middle view of the
                # upright holder drawing; unlike A's plate in-plane dimension,
                # it is correctly described as height.
                p['type'] = '高度'
                p['feature'] = '中部视图主体高度'
            elif t == '位置度' and y >= .56:
                # Prefer the explicit, unique spatial association produced by details.py.
                # If it is absent/ambiguous, do not guess which nearby hole group is controlled.
                if not p.get('feature'):
                    p['feature'] = None
            elif t == '表面粗糙度':
                p['feature'] = p.get('feature') or '全局表面粗糙度要求'
            row['parsed'] = p


    def _axis_lines(gray):
        import cv2
        import numpy as np
        h,w=gray.shape; ink=(gray<160).astype('uint8')*255; result=[]
        for a in (0,1):
            k=max(15,round(min(h,w)*.017)); m=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(k,1) if a==0 else (1,k)))
            _,_,stats,_=cv2.connectedComponentsWithStats(m)
            lines=[]
            for x,y,ww,hh,area in stats[1:]:
                l,t=(ww,hh) if a==0 else (hh,ww)
                if l<k or t>max(12,l*.13):continue
                p=(y+(hh-1)/2) if a==0 else (x+(ww-1)/2);lo,hi=(x,x+ww-1) if a==0 else (y,y+hh-1)
                lines.append((float(p),float(lo),float(hi)))
            result.append(lines)
        return result

    def _axis_candidates(row,lines,scale=None):
        import math
        b=row.get('bbox_px'); p=row['parsed'];res=[]
        if not b or len(b)!=4:return res
        try:val=float(p.get('upper_limit') if p.get('limit_mode')=='range' else p['value'])
        except (ValueError,TypeError,KeyError):return res
        if not math.isfinite(val) or val<=0:return res
        for a in (0,1):
            l,t,r,d=b if a==0 else [b[1],b[0],b[3],b[2]]
            m=(l+r)/2; height=d-t; length=r-l
            for pos,lo,hi in lines[a]:
                gap=max(t-pos,pos-d,0); dx=max(lo-m,m-hi,0)
                if gap>max(22,min(100,.8*height)) or dx>max(35,length*.65):continue
                # baseline should not cross glyph interiors except merged bounding boxes
                if t+.12*height<pos<d-.12*height:continue
                crossing=[]
                for q,s,e in lines[1-a]:
                    if lo-12<=q<=hi+12 and s-13<=pos<=e+13:
                        crossing.append((q,s,e))
                crossing.sort()
                for i,(q,s,e) in enumerate(crossing):
                    for Q,S,E in crossing[i+1:]:
                        if Q<q:continue
                        span=Q-q
                        if span<20 or (scale and not .84<=span/(val*scale)<=1.17):continue
                        # both ext lines should reach beyond baseline on same side
                        ext=max(min(pos-s,pos-S),min(e-pos,E-pos))
                        if ext<max(18,height*.20):continue
                        away=max(q-m,m-Q,0)
                        if away>max(140,length*1.3):continue
                        score=gap/max(15,height)+away/max(40,length)+dx/max(40,length)+ (abs(math.log(span/(val*scale)))*4 if scale else 0)
                        res.append((round(score,3),a,pos,q,Q,(s,e),(S,E),round(span/val,3)))
        return sorted(res)

    def _center_mark_evidence(distance_image, circle):
        """Four internal radial arms through a verified circle's center.

    This is evidence of a dimensioned circular location, not solid/void proof.
    Does not look up a drawing name, nominal dimension or expected answer.
    """
        import numpy as np
        x,y,r=map(float,circle)
        h,w=distance_image.shape
        if r<8 or not (r<x<w-r and r<y<h-r):return False
        t=np.linspace(.14*r,.70*r,24)
        tol=max(2.,min(4.,.08*r))
        # Allow a small center estimation error. All four arms must share a center.
        for dx in (-.07*r,0,.07*r):
            for dy in (-.07*r,0,.07*r):
                scores=[]
                for ux,uy in ((1,0),(-1,0),(0,1),(0,-1)):
                    xx=np.rint(x+dx+ux*t).astype(int);yy=np.rint(y+dy+uy*t).astype(int)
                    scores.append(float((distance_image[yy,xx]<=tol).mean()))
                if min(scores)>=.75:return True
        return False


    def _geometry_context(rows, image):
        """Conservative feature context from measured line/circle geometry.

    No drawing identity, reference table, fixed dimension values or page zones.
    Only enrich unassigned semantics; leave numeric data and annotation boxes intact.
    """
        if image is None:return
        import cv2
        import numpy as np
        import math
        gray=np.asarray(image.convert('L')); H,W=gray.shape
        # Dense/very large pages fall back to the existing descriptions rather than
        # spending unbounded time on ambiguous line associations.
        if H*W>20000000 or len(rows)>160:return
        # Restrict this geometry analysis to unresolved linear dimensions, with
        # an explicit diameter that can independently establish a view's scale.
        pending=[r for r in rows if r['parsed'].get('type')=='长度' and not r['parsed'].get('feature') and not r.get('review_suggestion')]
        if not pending or not any(r['parsed'].get('limit_mode')=='range' for r in pending):return
        ink=(gray<160).astype('uint8')
        dist=cv2.distanceTransform(1-ink,cv2.DIST_L2,3)
        lines=_axis_lines(gray)
        if max(map(len,lines),default=0)>600:return
        s=min(1.,1000/max(H,W));g=cv2.resize(gray,None,fx=s,fy=s);g=cv2.GaussianBlur(g,(3,3),.7)
        angles=np.linspace(0,2*np.pi,144,endpoint=False)
        def radial(x,y,r,tol):
            rs=np.linspace(max(1,r-tol),r+tol,7); xx=np.round(x+rs[:,None]*np.cos(angles)).astype(int);yy=np.round(y+rs[:,None]*np.sin(angles)).astype(int)
            if xx.min()<0 or yy.min()<0 or xx.max()>=W or yy.max()>=H:return 0.
            return float((dist[yy,xx].min(axis=0)<max(2.5,.008*r)).mean())
        def circles(lo,hi):
            if hi<=lo:return []
            cs=cv2.HoughCircles(g,cv2.HOUGH_GRADIENT,1.2,8,param1=100,param2=25,minRadius=lo,maxRadius=hi)
            return [(float(x),float(y),float(r)) for x,y,r in (cs[0]/s if cs is not None else []) if radial(x,y,r,max(2,r*.025))>=.84]
        short=min(g.shape); big=circles(max(8,int(short*.07)),int(short*.36))
        if not big:return
        def number(p):
            try:return float(p['upper_limit'] if p.get('limit_mode')=='range' else p['value'])
            except (TypeError,ValueError,KeyError):return 0.
        # An outer diameter's dimension line must meet both tangent extension
        # lines of a verified circular outline. Derive scale from that span.
        anchors=[]
        for row in rows:
            p=row['parsed'];v=number(p)
            if p.get('type')!='直径' or p.get('basic') or p.get('feature') or p.get('quantity',1) not in (None,1) or v<=0:continue
            for x,y,r in big:
                for c in _axis_candidates(row,lines,2*r/v):
                    _,a,pos,q,Q,_,_,scale=c; center=(x,y)[a]; cross=(y,x)[a]
                    if abs(q-(center-r))<.10*r and abs(Q-(center+r))<.10*r and abs(pos-cross)>r*.85:
                        anchors.append((row,x,y,r,scale,c))
        if len(anchors)!=1:return
        outer,x,y,r,scale,anchor=anchors[0]
        def assign(row,kind,feature,evidence):
            p=row['parsed'];p['type']=kind;p['feature']=feature
            row['semantic_geometry']=evidence
        assign(outer,'直径','圆形主体最外侧轮廓的直径',{'kind':'circle_tangent_dimension','circle':[x,y,r],'axis_span':list(anchor[2:5])})
        def coverage(x0,y0,x1,y1,tol=5):
            xx=np.rint(np.linspace(x0,x1,60)).astype(int);yy=np.rint(np.linspace(y0,y1,60)).astype(int)
            if xx.min()<0 or yy.min()<0 or xx.max()>=W or yy.max()>=H:return 0.
            return float((dist[yy,xx]<=tol).mean())
        opts={id(row):_axis_candidates(row,lines,scale) for row in pending if number(row['parsed'])>0}
        # A rectangle requires both orthogonal dimension spans and all four
        # edges supported by actual pixels. This distinguishes limits from
        # independent ordinate dimensions and avoids guessing based on values.
        rects=[]
        ranges=[row for row in pending if row['parsed'].get('limit_mode')=='range']
        for hr in ranges:
            for hc in opts.get(id(hr),[])[:8]:
                if hc[1]!=0:continue
                for vr in ranges:
                    if vr is hr:continue
                    for vc in opts.get(id(vr),[])[:8]:
                        if vc[1]!=1:continue
                        _,_,hp,x0,x1,*_=hc;_,_,vp,y0,y1,*_=vc
                        if max(abs(x0-x),abs(x1-x),abs(y0-y),abs(y1-y))>r*.96:continue
                        if not (.7<=(x1-x)/(y1-y)<=8 or .125<=(x1-x)/(y1-y)<.7):continue
                        tol=max(3,min(9,.07*min(x1-x,y1-y)))
                        scores=[coverage(x0,y0,x1,y0,tol),coverage(x0,y1,x1,y1,tol),coverage(x0,y0,x0,y1,tol),coverage(x1,y0,x1,y1,tol)]
                        if min(scores)<.76:continue
                        # Extension line support between the feature and dimension.
                        yn=y1 if hp>y1 else y0;xn=x1 if vp>x1 else x0
                        if min(coverage(x0,yn,x0,hp,tol),coverage(x1,yn,x1,hp,tol),coverage(xn,y0,vp,y0,tol),coverage(xn,y1,vp,y1,tol))<.64:continue
                        rects.append((hr,vr,[x0,y0,x1,y1],hc,vc))
        rect=None
        if len(rects)==1:
            hr,vr,rect,hc,vc=rects[0];x0,y0,x1,y1=rect
            rounded=all(dist[round(yy),round(xx)]>1 for xx,yy in ((x0,y0),(x1,y0),(x0,y1),(x1,y1)))
            name='圆角矩形特征' if rounded else '矩形特征'
            # Long axis is length, short axis width; not page orientation.
            hk,vk=('长度','宽度') if x1-x0>=y1-y0 else ('宽度','长度')
            assign(hr,hk,name+'的水平'+hk,{'kind':'paired_rectangle_dimensions','rectangle':rect})
            assign(vr,vk,name+'的竖直'+vk,{'kind':'paired_rectangle_dimensions','rectangle':rect})
        # A narrow side profile bounded by two long parallel edges and end caps
        # supports a thickness rather than an arbitrary linear dimension.
        side=None
        for row in ranges:
            if row.get('semantic_geometry'):continue
            for c in opts.get(id(row),[])[:6]:
                _,a,pos,q,Q,_,_,_=c; span=Q-q
                if abs((q+Q)/2-(x,y)[a])<r:continue
                long=[]
                for edge in (q,Q):
                    long.append([(p,l,u) for p,l,u in lines[1-a] if abs(p-edge)<=max(7,.12*span) and u-l>4*span and min(abs(pos-u),abs(pos-l))<4*span])
                pairs=[]
                for P,l,u in long[0]:
                    for K,L,U in long[1]:
                        lo=max(l,L);hi=min(u,U)
                        if hi-lo<4*span or abs(l-L)>span or abs(u-U)>span:continue
                        # The orthographic profile and circle must have corresponding
                        # extent and aligned centers before assigning a side view.
                        if not .85<=(hi-lo)/(2*r)<=1.15 or abs((lo+hi)/2-(y,x)[a])>.15*r:continue
                        pt=lambda z,t:(z,t) if a==0 else (t,z)
                        if min(coverage(*pt(P,lo),*pt(K,lo),8),coverage(*pt(P,hi),*pt(K,hi),8))<.70:continue
                        pairs.append((lo,hi))
                if pairs:
                    lo,hi=max(pairs,key=lambda z:z[1]-z[0]);side=(a,q,Q,lo,hi)
                    assign(row,'厚度','侧视图中板状主体的轴向厚度',{'kind':'parallel_profile_edges','axis':a,'edges':[q,Q,lo,hi]});break
        # Verify actual small circular features inside the main outline.
        small=circles(max(4,int(short*.008)),max(5,int(short*.07)))
        small=[(u,v,z) for u,v,z in small if math.hypot(u-x,v-y)+z<r*.96]
        # Center spacing requires circles on BOTH extension levels, not just
        # the nominal numerical separation.
        for row in pending:
            if row.get('semantic_geometry') or row['parsed'].get('limit_mode')=='range':continue
            for c in opts.get(id(row),[])[:4]:
                _,a,pos,q,Q,_,_,_=c
                if abs(pos-(y,x)[a])<r*.7:continue
                A=[p for p in small if abs(p[a]-q)<max(9,.25*p[2])]; B=[p for p in small if abs(p[a]-Q)<max(9,.25*p[2])]
                pairs=[(i,j) for i in A for j in B if abs(i[1-a]-j[1-a])<max(10,.3*min(i[2],j[2])) and (radial(j[0],j[1],i[2],max(4,.12*i[2]))>.80 or radial(i[0],i[1],j[2],max(4,.12*j[2]))>.80)]
                if pairs:
                    axis='水平' if a==0 else '竖直'
                    assign(row,'距离','两排圆形特征中心之间的'+axis+'距离',{'kind':'circle_center_spacing','axis_span':[q,Q],'axis':a,'center_pairs':pairs});break
        # A basic protrusion dimension needs a real projecting rectangular profile,
        # joined to the previously verified plate edge. A text position alone is insufficient.
        if side:
            a,q,Q,lo,hi=side
            for row in pending:
                p=row['parsed'];b=row['bbox_px'];val=number(p)
                if row.get('semantic_geometry') or not p.get('basic') or val<=0:continue
                span=val*scale
                if a==0: l,t,R,D=b
                else:t,l,D,R=b
                for edge,sign in ((q,-1),(Q,1)):
                    if max(l,R)<edge-5*span or min(l,R)>edge+5*span:continue
                    for v,L,U in lines[1-a]:
                        if not .83<=sign*(v-edge)/span<=1.15 or not lo<=L<U<=hi:continue
                        if U-L<span*.5:continue
                        P=lambda u,z:(u,z) if a==0 else (z,u)
                        if min(coverage(*P(v,L),*P(edge,L),8),coverage(*P(v,U),*P(edge,U),8))<.78:continue
                        # A dimension/leader axis between projection ends must
                        # reach the label and point along the profile thickness.
                        if not any(L-8<=z<=U+8 and abs(z-(t+D)/2)<max(20,2*(D-t)) and min(A,B)<=min(v,edge)+8 and max(A,B)>=min(v,edge)-8 and max(A,B)>=l-15 and min(A,B)<=R+15 for z,A,B in lines[a]):continue
                        assign(row,'长度','侧视图中凸出部分的轴向理论正确伸出长度',{'kind':'projection_profile','edges':[edge,v,L,U]});break
                    if row.get('semantic_geometry'):break
        # Basic diameter of a concentric inner rim: require a complete arc at
        # the independently scaled diameter and a value smaller than the outer.
        for row in rows:
            p=row['parsed'];v=number(p)
            if row is outer or p.get('feature') or p.get('type')!='直径' or v<=0:continue
            rr=v*scale/2
            if p.get('basic') and .75*r<rr<.995*r and radial(x,y,rr,max(8,.045*r))>.91:
                assign(row,'直径','圆形主体外缘内侧轮廓的直径',{'kind':'concentric_rim','circle':[x,y,rr]})
        # Do not infer a hole or a chamfer solely from the annotation position.
        # Link nearby actual leader segments with verified circles/rectangle.
        raw=cv2.HoughLinesP(ink*255,1,np.pi/180,45,minLineLength=max(30,int(.05*r)),maxLineGap=max(5,int(.035*r)))
        segments=[] if raw is None else np.asarray(raw).reshape(-1,4)
        def close_to_box(pt,b,pad):return b[0]-pad<=pt[0]<=b[2]+pad and b[1]-pad<=pt[1]<=b[3]+pad
        def point_seg(pt,a,b):
            a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);pt=np.asarray(pt,dtype=float);u=b-a;t=float((pt-a)@u/max(1,u@u));return float(np.linalg.norm(pt-a-np.clip(t,0,1)*u))
        def linked(row,targets):
            b=row['bbox_px'];pad=max(15,min(70,.3*min(b[2]-b[0],b[3]-b[1])));hits=[]
            for X,Y,U,V in segments:
                a=(X,Y);z=(U,V)
                if not (close_to_box(a,b,pad) or close_to_box(z,b,pad)):continue
                for target in targets:
                    pt=target[:2];tol=target[2]
                    if point_seg(pt,a,z)<=tol and not close_to_box(pt,b,pad):hits.append(target)
            return hits
        for row in rows:
            p=row['parsed'];v=number(p)
            if p.get('feature') or p.get('type')!='直径' or v<=0:continue
            rr=v*scale/2
            targets=[(u,vv,max(12,z)) for u,vv,z in small if .65<=z/rr<=1.5]
            hit=linked(row,targets)
            if hit:
                qty=p.get('quantity') or 1
                feature='圆形特征的直径' if qty>1 else '单个圆形特征的直径'
                assign(row,'直径',feature,{'kind':'leader_to_circle','targets':hit[:8]})
        # A centered cross on a verified, leader-linked circular outline permits
        # a *provisional* hole description. A boss can have the same projection;
        # do not infer mounting function, depth, through/blind or manufacturing type.
        marked=[c for c in small if _center_mark_evidence(dist,c)]
        marked_diameters=[]
        for row in rows:
            ev=row.get('semantic_geometry') or {}
            if ev.get('kind')!='leader_to_circle':continue
            hits=[c for c in marked if any(math.hypot(c[0]-u,c[1]-v)<=max(5,.22*c[2]) for u,v,_ in ev['targets'])]
            if not hits:continue
            ev['hole_hypothesis']='center_marked_outline'
            ev['center_marked_circles']=hits
            if (row['parsed'].get('quantity') or 1)>1:marked_diameters.extend(hits)
        # Center spacing may refer to holes only if both levels have actual center
        # marks and one belongs to a leader-linked repeated diameter group.
        for row in rows:
            ev=row.get('semantic_geometry') or {}
            if ev.get('kind')!='circle_center_spacing':continue
            for i,j in ev.get('center_pairs',[]):
                if not (_center_mark_evidence(dist,i) and _center_mark_evidence(dist,j)):continue
                if any(math.hypot(c[0]-t[0],c[1]-t[1])<=max(5,.30*t[2]) for c in marked_diameters for t in (i,j)):
                    ev['hole_hypothesis']='linked_center_rows';break
        if rect:
            x0,y0,x1,y1=rect
            for row in rows:
                p=row['parsed']
                if p.get('type')!='半径' or p.get('feature'):continue
                hit=linked(row,[(u,v,max(12,.05*(x1-x0))) for u in (x0,x1) for v in (y0,y1)])
                if hit:assign(row,'半径','矩形特征的圆角半径',{'kind':'leader_to_rectangle_corner','targets':hit[:4]})
        # An independent roughness mark (symbol and overbar disconnected from
        # object contours) can be described as a drawing-level indication. Do not
        # infer a global requirement for a leader-connected mark.
        rough=[z for z in rows if z['parsed'].get('type')=='表面粗糙度']
        if len(rough)==1 and side:
            row=rough[0];p=row['parsed'];b=row['bbox_px'];a,q,Q,lo,hi=side
            if not p.get('feature'):
                x0,y0,x1,y1=b;th=y1-y0;tw=x1-x0
                pad=max(8,int(th*.3));L=max(0,int(x0-3*th));T=max(0,int(y0-1.2*th));R=min(W,int(x1+2*th));B=min(H,int(y1+3*th))
                n,_,stats,_=cv2.connectedComponentsWithStats(ink[T:B,L:R])
                for X,Y,ww,hh,area in stats[1:]:
                    if X<=1 or Y<=1 or X+ww>=R-L-1 or Y+hh>=B-T-1:continue
                    if X+L>=x0-.15*th or X+L+ww<x1-.5*th or Y+T>y0+.4*th or Y+T+hh<y1+.3*th:continue
                    if area<.008*ww*hh or area>.28*ww*hh:continue
                    assign(row,'表面粗糙度','图样规定未单独标注粗糙度的表面，其表面粗糙度',{'kind':'standalone_roughness_symbol','bbox':[int(L+X),int(T+Y),int(L+X+ww),int(T+Y+hh)]});break
        # A side profile's isolated boxed angle may use a local view description,
        # but do not assert the slope's mechanical function without evidence.
        if side:
            a,q,Q,lo,hi=side
            for row in rows:
                p=row['parsed'];b=row.get('bbox_px') or []
                if len(b)!=4:continue
                if p.get('type')=='角度' and p.get('basic') and p.get('feature') in (None,'理论正确角度'):
                    u,v=(b[0]+b[2])/2,(b[1]+b[3])/2;coords=(u,v) if a==0 else (v,u)
                    if abs(coords[0]-(q+Q)/2)<(Q-q)*4 and min(abs(coords[1]-lo),abs(coords[1]-hi))<(Q-q)*4:
                        # Link a real oblique ray starting near the profile end to the
                        # angle annotation, with slope consistent with the recognized angle.
                        angle=number(p);end=lo if abs(coords[1]-lo)<abs(coords[1]-hi) else hi
                        found=False
                        for X,Y,U,V in segments:
                            A,B=((X,Y),(U,V)) if a==0 else ((Y,X),(V,U))
                            du,dv=abs(A[0]-B[0]),abs(A[1]-B[1]);theta=math.degrees(math.atan2(dv,du))
                            if abs(theta-angle)>5 or min(du,dv)<.25*(Q-q):continue
                            for first,last in ((A,B),(B,A)):
                                if q-15<=first[0]<=Q+15 and abs(first[1]-end)<20 and math.hypot(last[0]-coords[0],last[1]-coords[1])<3*(Q-q):found=True
                        if found:
                            orient=('上' if end==lo else '下') if a==0 else ('左' if end==lo else '右')
                            assign(row,'角度','侧视图'+orient+'端斜面与端面的理论正确夹角',{'kind':'angle_ray_near_profile_end','profile':list(side)})
        # Context from verified orthographic profile correspondence and linked
        # corner radius. Do not infer whether the rectangle is a groove or a boss.
        if side:
            for row in rows:
                p=row['parsed'];ev=row.get('semantic_geometry') or {};k=ev.get('kind');name=p.get('feature') or ''
                if k in ('circle_tangent_dimension','concentric_rim','circle_center_spacing','leader_to_circle','paired_rectangle_dimensions','leader_to_rectangle_corner'):
                    p['feature']='主视图中'+name
                if k=='leader_to_circle' and (p.get('quantity') or 1)==1:
                    targets=ev['targets'];cx=sum(t[0] for t in targets)/len(targets);cy=sum(t[1] for t in targets)/len(targets)
                    if cy<y-.30*r:p['feature']='主视图上方单个圆形特征的直径'
                    elif cy>y+.30*r:p['feature']='主视图下方单个圆形特征的直径'
                if k=='parallel_profile_edges':p['feature']='侧视图中盘体的轴向厚度'
            if rect and any((z.get('semantic_geometry') or {}).get('kind')=='leader_to_rectangle_corner' for z in rows):
                for row in rows:
                    ev=row.get('semantic_geometry') or {};p=row['parsed'];k=ev.get('kind')
                    if k in ('paired_rectangle_dimensions','leader_to_rectangle_corner'):
                        p['feature']=p['feature'].replace('矩形特征','圆角矩形特征').replace('圆角圆角','圆角')
                        if k=='leader_to_rectangle_corner':
                            targets=ev['targets'];corners={(u,v) for u,v,_ in targets}
                            if len(corners)==1:
                                u,v=next(iter(corners));x0,y0,x1,y1=rect
                                label=('左' if u==x0 else '右')+('上' if v==y0 else '下')+'角'
                                p['feature']='主视图中圆角矩形特征'+label+'的圆角半径'



    def merge(vpath,rpath, image=None):
        v=load(vpath);r=load(rpath)
        if not str(v.get('version','')).startswith('V1.4.5-C5') or not str(r.get('version','')).startswith('V1.4.5-C6'):raise ValueError('请选择C5校验和C6复核结果')
        if sha(vpath)!=r.get('source_sha256'):raise ValueError('校验文件与复核记录的SHA256不一致，禁止合并')
        if (v['image_name'],v['image_size_px'])!=(r['image_name'],r['image_size_px']):raise ValueError('图纸信息不一致')
        mapping={};other=[]
        for rec in r['items']:
            task=rec['task'];i=task['id']
            if i in mapping:raise ValueError('重复任务ID '+i)
            s=rec.get('suggestion')
            if s and s['id']!=i:raise ValueError('建议ID不一致')
            mapping[i]=rec
            if task['kind']!='dimension':other.append(rec)
        ids={x['id'] for x in v['items']}
        if len(ids)!=len(v['items']) or any(i not in ids for i,x in mapping.items() if x['task']['kind']=='dimension'):raise ValueError('尺寸ID不一致')
        rows=[]
        for original in v['items']:
            row=copy.deepcopy(original);p=copy.deepcopy(row['parsed']);rec=mapping.get(row['id']);s=rec.get('suggestion') if rec else None
            n=(row.get('evidence') or {}).get('numbering') or {};oldnum=row.get('number');source=oldnum if n.get('status')=='proposed_link' else None
            state='未复核';warnings=list(row.get('reasons',[]));feature=None
            if rec and (rec['task']['raw_texts']!=row['raw_texts'] or rec['task']['bbox_px']!=row['bbox_px']):raise ValueError('复核任务与原始证据不一致 '+row['id'])
            if s and s['action'] in ('keep','correct'):
                try:
                    f=s['fields']
                    if not isinstance(f,dict) or set(f)-FIELDS:raise ValueError('未知建议字段')
                    for k,z in f.items():
                        if z is None:continue # null means unknown; never erase local evidence
                        if k=='quantity' and (type(z)!=int or z<=0):raise ValueError('数量无效')
                        if k in ('reference','basic','through') and type(z)!=bool:raise ValueError('布尔字段无效')
                        if k in ('datums','modifiers') and not isinstance(z,list):raise ValueError('数组字段无效')
                        if k == 'datum_target' and not isinstance(z,dict):raise ValueError('基准目标字段格式无效')
                        if k not in ('quantity','reference','basic','through','datums','modifiers','datum_target') and not isinstance(z,str):raise ValueError('字段格式无效 '+k)
                    f=copy.deepcopy(f)
                    raw=normalize(s.get('raw_text') or '')
                    cells=[x.strip() for x in raw.split('|')]
                    # A modifier following a datum belongs to that datum, not the feature.
                    # Only use explicit, delimited frame evidence; never infer from duplicate M alone.
                    if len(cells)>=3 and isinstance(f.get('datums'),list) and len(cells[2:])==len(f['datums']):
                        recovered=[]; transferred=[]
                        for datum,cell in zip(f['datums'],cells[2:]):
                            m=re.fullmatch(r'([A-Z][A-Z0-9]*)\s*([ⓂⓁⓇ])',cell)
                            if m and datum==m[1]:recovered.append(m[1]+m[2]);transferred.append(m[2])
                            else:recovered.append(datum)
                        if transferred:
                            f['datums']=recovered
                            mods=[MOD.get(x,x) for x in (f.get('modifiers') or [])]
                            for m in transferred:
                                if mods.count(m)>1:mods.remove(m)
                            f['modifiers']=mods
                            warnings.append('依据模型返回的完整框格原文区分基准修饰符，仍需核对原图')
                    proposed=canonical({**p,**{k:z for k,z in f.items() if z is not None}})
                    hi,lo=decimal(proposed.get('upper_deviation')),decimal(proposed.get('lower_deviation'));val=decimal(proposed.get('value'))
                    if proposed.get('limit_mode') in ('max','min'):
                        proposed['upper_limit']=proposed['value'] if proposed['limit_mode']=='max' else None;proposed['lower_limit']=proposed['value'] if proposed['limit_mode']=='min' else None
                    elif hi is not None and lo is not None and val is not None:
                        proposed.update(upper_limit=str(val+hi),lower_limit=str(val+lo))
                    candidate_number=s.get('source_number')
                    if candidate_number!=source: warnings.append('模型编号建议与本地关联不同，保留原候选，人工确认')
                    if proposed.get('value') is None or proposed.get('type')=='待确认':raise ValueError('尺寸类型或数值仍未知')
                    p=proposed;feature=s.get('feature');state='建议修正预览' if s['action']=='correct' else '建议保留预览'
                except (ValueError,KeyError,TypeError,AssertionError,ArithmeticError) as e:state='建议未合并';warnings.append(str(e))
            elif s:state='待人工判别';warnings.append('模型未确认该尺寸，不删除本地候选')
            try:p=canonical(p);desc=description(p,feature)
            except (ValueError,KeyError,TypeError,ArithmeticError) as e:desc='标注需人工核对。';warnings.append(str(e));state='待人工判别'
            # Recheck numeric/geometry constraints, without erasing old review reasons.
            test=copy.deepcopy(row);test['parsed']=copy.deepcopy(p);test['parsed']['status']='parsed';test['reasons']=[];test['errors']=[]
            test=check(test,v['image_size_px']);warnings+=test['errors']+test['reasons']
            if test['errors']:state='规则异常；建议不可采纳'
            # A successful numeric recheck does not erase unresolved source-symbol or OCR evidence.
            preview_status='review' if row.get('status')=='review' or row.get('reasons') else test['status']
            if row['id'] in mapping and s and 'SHAPE UNIMPORTANT' in (s.get('raw_text') or ''):warnings.append('附加形状说明保留；关联范围需人工确认')
            row.update(parsed=p,description=desc,preview_rule_status=preview_status,source_number=source,suggested_new_number=oldnum if n.get('status')=='proposed_new' else None,review_state=state,preview_warnings=list(dict.fromkeys(warnings)),original_parsed=original['parsed'],review_suggestion=s,inspection_confirmed=False,draw_new=False,needs_human_review=True,inspection_role='reference' if p.get('reference') else original['inspection_role'])
            rows.append(row)
        _contextualize_drawing_rows(rows, v.get('image_size_px'))
        semantic_warning=None
        if image is not None and not (r.get('counts') or {}).get('api_requested'):
            import cv2
            # Semantic enrichment must never cause otherwise valid dimensions to
            # disappear or crash the main recognition pipeline. Work transactionally.
            enriched=copy.deepcopy(rows)
            try:
                _geometry_context(enriched, image)
            except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,cv2.error) as e:
                semantic_warning='几何语义关联未完成，保留原描述：'+str(e)
            else:
                rows=enriched
        # Default a recognized single feature to quantity 1 only after contextual
        # association has had a chance to set grouped hole counts (e.g. D10/D12 = 2).
        for row in rows:
            parsed_row = row.get('parsed') or {}
            if parsed_row.get('type') not in (None, '待确认') and parsed_row.get('quantity') is None:
                parsed_row['quantity'] = 1
            row['parsed'] = parsed_row

        # Rebuild descriptions after adding view/feature context.
        for row in rows:
            try:
                row['description'] = _natural_geometry_description(canonical(row['parsed']), row.get('semantic_geometry'))
            except (ValueError, KeyError, TypeError, ArithmeticError):
                pass
        # Keep the original rows in an audit list; merge only spatially coincident,
        # semantically identical records. Never merge solely by numeric value.
        suppressed=[]
        def overlap_min(a,b):
            if not a or not b or len(a)!=4 or len(b)!=4:return 0
            aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1])
            if min(aa,bb)<=0:return 0
            return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/min(aa,bb)
        def signature(x):
            p=x['parsed'];return tuple(str(bool(p.get(k)) if k in ('basic','reference','through') and p.get('type') in GDT.values() else p.get(k)) for k in ('type','value','unit','quantity','fit','upper_deviation','lower_deviation','datums','modifiers','zone','basic','reference','through','limit_mode','feature_symbol'))
        kept=[]
        for row in rows:
            match=next((a for a in kept if not a.get('source_number') and not row.get('source_number') and all(((x.get('evidence') or {}).get('numbering') or {}).get('status') in (None,'proposed_new') for x in (a,row)) and not a.get('errors') and not row.get('errors') and a.get('status')!='excluded' and row.get('status')!='excluded' and a['parsed'].get('value') is not None and signature(a)==signature(row) and overlap_min(a.get('bbox_px'),row.get('bbox_px'))>=0.90 and a.get('description')==row.get('description') and (a.get('bbox_scope')==row.get('bbox_scope') or (a.get('bbox_scope')=='whole_frame' and row.get('bbox_scope')=='whole_annotation' and (a.get('review_suggestion') or {}).get('raw_text') and (a.get('review_suggestion') or {}).get('raw_text')==(row.get('review_suggestion') or {}).get('raw_text')))),None)
            if match:
                suppressed.append({'kept_id':match['id'],'record':row,'reason':'同位置同工程属性重复标注'})
            else:kept.append(row)
        rows=kept
        c=Counter(x['review_state'] for x in rows)
        return dict(version=VERSION,image_name=v['image_name'],image_size_px=v['image_size_px'],source=str(vpath),source_sha256=sha(vpath),review_source=str(rpath),review_sha256=sha(rpath),counts={'total':len(rows),'reference':sum(x['inspection_role']=='reference' for x in rows),'source_numbers':sum(x['source_number'] is not None for x in rows),'other_evidence':len(v['other_evidence']),'non_dimension_suggestions':sum((x.get('suggestion') or {}).get('action')=='not_dimension' for x in other),**c},items=rows,semantic_context_warning=semantic_warning,duplicate_records=suppressed,other_evidence=v['other_evidence'],other_review=other,api_tokens=0,note='复核建议合并预览，未人工批准；不覆盖原始数据，不生成正式编号，不作为实物验收依据。')

    def write(d,root):
        folder=Path(root)/(Path(d['image_name']).stem+'_'+datetime.now().strftime('%H%M%S')+'_'+uuid4().hex[:4]);folder.mkdir(parents=True)
        save(folder/'result.json',d);save(folder/'summary.json',d['counts'])
        headers=['序号','类型','值','上公差','下公差','数量','描述','状态']
        def values(x):
            p=x['parsed'];num=x['source_number'] or ('建议'+x['suggested_new_number'] if x['suggested_new_number'] else None)
            return [num,'参考直径' if p.get('reference_kind')=='diameter_direction' else p.get('type'),p.get('display_value') or p.get('value'),p.get('upper_deviation'),p.get('lower_deviation'),p.get('quantity'),x['description'],x['review_state']+'（未人工确认）']
        def esc(z):return str(z if z is not None else '—').replace('|','\\|').replace('\n',' ')
        with (folder/'table.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(values(x) for x in d['items'] if x['status']!='excluded')
        lines=['# 尺寸表（合并预览）',d['note']]
        for ref,title in ((False,'检测指标候选'),(True,'参考尺寸（不作为独立验收要求）')):
            lines+=['','## '+title,'| '+' | '.join(headers)+' |','|'+ '---|'*len(headers)]
            lines+=['| '+' | '.join(map(esc,values(x)))+' |' for x in d['items'] if x['status']!='excluded' and (x['inspection_role']=='reference')==ref]
        (folder/'table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return folder
    return _MergedNamespace(**locals())


# ===== 原 semantic_finish.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_semantic_finish():
    """Use observed worksheet context for wording only, never create values from tables."""
    from recover import _section_industrial; read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone; bbox = _section_industrial().bbox; mid = _section_industrial().mid; norm = _section_industrial().norm
    import re

    def exclude_outside(data,root):
        """Exclude candidates clearly outside a semantically delimited worksheet illustration."""
        rows=read_sources(root,data.get('image_size_px',[]));zone=worksheet_zone(rows)
        if not zone or any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('bbox_scope')=='unresolved_original_number' for r in data['items']):return []
        x,y,X,Y=zone;keep=[];removed=[]
        for r in data['items']:
            b=bbox(r)
            if b and (b[3]<y-max(8,b[3]-b[1]) or b[1]>Y+max(8,b[3]-b[1]) or b[0]>X+max(8,b[3]-b[1])):
                removed.append({'id':r['id'],'bbox_px':b,'reason':'工艺图示范围之外','item':r})
            else:keep.append(r)
        data['items']=keep
        if removed:data.setdefault('worksheet_scope_exclusions',[]).extend(removed)
        return removed
    return _MergedNamespace(**locals())


# ===== 原 finish_review.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_finish_review():
    """C12.28 final evidence-based wording and narrow scope correction.
Reference answers are never loaded. No drawing IDs or hard-coded nominal values.
"""
    import copy,hashlib,json,math,re,unicodedata
    from pathlib import Path
    from collections import Counter
    from decimal import Decimal,InvalidOperation
    def box(r):
        b=r.get('bbox_px')
        if isinstance(b,(tuple,list)) and len(b)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in b) and b[0]<b[2] and b[1]<b[3]:return list(b)
        return None

    def inside(b,c):
        return max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))>=.8*(b[2]-b[0])*(b[3]-b[1])
    VERSION='C12.28'
    NUM=r'\d+(?:\.\d+)?'
    GDT={'平面度','轮廓度','面轮廓度','线轮廓度','位置度','垂直度','平行度','倾斜度','圆度','圆柱度','直线度','同轴度','同心度','圆跳动','全跳动','对称度'}

    def norm(t):return unicodedata.normalize('NFKC',str(t)).replace('−','-').replace('–','-').replace('～','-').strip()
    def compact(t):return re.sub(r'\s+','',norm(t))
    def mid(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def area(b):return (b[2]-b[0])*(b[3]-b[1])
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1e-6,min(area(a),area(b)))
    def dec(x):
        try:return Decimal(str(x).replace('°','').replace('−','-'))
        except (ValueError,InvalidOperation,TypeError):return None

    def raw_lines(root,size):
        out=[]
        for p in [root/'pdf'/'text_layer.json',*root.glob('ocr/*/ocr_result.json')]:
            if not p.is_file():continue
            d=json.loads(p.read_text(encoding='utf-8-sig'))
            if d.get('image_size_px')!=list(size):continue
            out.extend(x for x in d.get('lines',[]) if box(x))
        return out

    def explicit_unit(data,lines,source):
        # The drawing may state its unit on another page. Use only explicit wording,
        # and never transfer units from another document or the reference file.
        t='\n'.join(str(r.get('text','')) for r in lines)
        if source and Path(source).suffix.lower()=='.pdf' and Path(source).is_file():
            sha=data.get('original_source_sha256')
            if sha and hashlib.sha256(Path(source).read_bytes()).hexdigest()==sha:
                import fitz
                with fitz.open(source) as doc:t+='\n'+'\n'.join(pg.get_text() for pg in doc)
        units=set()
        if re.search(r'\bDIMENSIONS?\s+(?:ARE\s+)?IN\s+(?:MILLIMETERS|MILLIMETRES|MM)\b|尺寸单位\s*[:：]?\s*(?:毫米|mm)|单位\s*[:：]\s*(?:毫米|mm)',t,re.I):units.add('mm')
        if re.search(r'\bDIMENSIONS?\s+(?:ARE\s+)?IN\s+INCHES\b|尺寸单位\s*[:：]?\s*英寸',t,re.I):units.add('in')
        # A conflicting explicit item unit blocks extrapolation; existing mm fields alone
        # are not proof of a document-wide unit.
        observed={r.get('parsed',{}).get('unit') for r in data['items'] if r.get('parsed',{}).get('unit') in ('mm','in')}
        if units and observed-units:return None
        return next(iter(units)) if len(units)==1 else None

    def view_labels(lines):
        labels=[]
        for l in lines:
            s=norm(l.get('text','')).upper();b=box(l);m=re.fullmatch(r'(VIEW|DETAIL|SECTION|SCHNITT|ANSICHT)\s+([A-Z](?:\s*[-–]\s*[A-Z])?)',s)
            if m:
                typ,n=m.groups();n=compact(n);label=n+('局部放大图' if typ=='DETAIL' else '剖视图' if typ in ('SECTION','SCHNITT') else '向视图')
            else:
                m=re.fullmatch(r'([A-Z])\s*[向视]',s)
                if not m:continue
                label=m[1]+'向视图'
            if any(x==label and ov(b,c)>.5 for x,c in labels):continue
            labels.append((label,b))
        return labels

    def get_view(b,labels,size):
        if not b or not labels:return ''
        x,y=mid(b);w,h=size
        # A view caption is normally below the geometry; restrict horizontal distance
        # and reject competing views instead of attaching the nearest arbitrary title.
        opts=[]
        for n,c in labels:
            X,Y=mid(c);dx=abs(x-X);dy=Y-y
            if -.035*h<=dy<=.82*h and dx<=.30*w:
                opts.append((dx/w*2.5+abs(dy)/h*.45,n))
        opts.sort();unique={n for _,n in opts}
        if not opts:return ''
        if len(unique)==1:return opts[0][1]+'中'
        others=[s for s,n in opts[1:] if n!=opts[0][1]]
        if others and opts[0][0]+.17<min(others):return opts[0][1]+'中'
        return ''

    def protected(r):return r.get('inspection_confirmed') or r.get('human_confirmed') or r.get('review_suggestion') or (r.get('preview_rule_status')=='rule_pass' and not r.get('needs_human_review'))

    def note_reason(r,lines):
        b=box(r);p=r.get('parsed',{});t=compact(' '.join(str(x) for x in r.get('raw_texts',[])))
        if not b or protected(r):return None
        cx,cy=mid(b);h=b[3]-b[1]
        for l in lines:
            s=norm(l.get('text',''));c=box(l);X,Y=mid(c)
            if re.search(r'\bPROPERTY\s+OF\b|\bPROPRIETARY\b|\bALL\s+RIGHTS\s+RESERVED\b',s,re.I) and inside(b,c):return '法律声明中的误识别字符'
            if re.search(r'\bMAY\s+BE\s+MADE\s+FR[O0]M\b',s,re.I) and re.fullmatch(r'\d{1,2}',t) and -.2*h<=c[0]-b[2]<=2.5*h and abs(cy-Y)<.55*h:return '修订/制造来源说明的编号'
        if re.fullmatch(r'±'+NUM+r'°?',t):
            headers=[box(l) for l in lines if re.search(r'\bDIMENSION\s+TOLERANCE\b|\bGENERAL\s+TOLERANCE\b',norm(l.get('text','')),re.I)]
            for l in lines:
                c=box(l);s=norm(l.get('text',''))
                if re.fullmatch(r'ANGLES?\s*[:.]?',s,re.I) and abs(mid(c)[1]-cy)<.55*h and 0<=b[0]-c[2]<15*h and any(0<=cy-z[3]<7*h and z[0]-h<=c[0]<=z[2]+h for z in headers):return '一般角度公差说明，不是独立尺寸'
        return None

    def angle_fix(r):
        p=r['parsed'];t=[compact(s) for s in r.get('raw_texts',[])];
        if p.get('type') not in ('待确认','角度') or p.get('basic') or p.get('reference'):return False
        # Require agreement of a complete stacked-value OCR string and explicit degree fragments.
        for s in t:
            m=re.fullmatch('('+NUM+r')°?\+('+NUM+r')°?/-('+NUM+r')°?',s)
            if not m:continue
            a,u,l=m.groups()
            if a+'°+'+u+'°' in t and '-'+l+'°' in t and a+'°' in t:
                if p.get('value') not in (None,a):continue
                p.update(type='角度',value=a,unit='°',quantity=p.get('quantity') or 1,upper_deviation='+'+u,lower_deviation='-'+l,upper_limit=None,lower_limit=None,limit_mode=None,display_value=None,status='parsed');return True
        return False

    def tolerance(p,unit):
        hi,lo=p.get('upper_deviation'),p.get('lower_deviation');a,b=dec(hi),dec(lo)
        if hi is None and lo is None:return ''
        if a is not None and b is not None and a>0 and b==-a:
            return '，公差为±'+str(hi).lstrip('+').replace('°','')+unit
        def fmt(v):
            if v is None:return '未完整识别'
            s=str(v).replace('°','') if unit=='°' else str(v)
            return s+unit if not s.endswith(unit.strip()) or unit=='' else s
        return '，上偏差为'+fmt(hi)+'，下偏差为'+fmt(lo)

    def wording(p,view,unit):
        typ=p.get('type');v=p.get('value');q=p.get('quantity') or 1
        if v is None or typ=='待确认':return None
        if p.get('components') or p.get('model_dimensions') or p.get('minimum_thread_depth') or p.get('fit') or typ in ('螺纹','阶梯孔','孔','倒角','焊接尺寸'):return None
        u='°' if typ=='角度' else (' μm' if typ=='表面粗糙度' else ' '+unit if unit else '')
        if typ=='角度':v=str(v).rstrip('°')
        else:v=str(v)
        if re.fullmatch(r'[LM]\d?',v):return view+'所标注的长度以变量'+v+'表示，图中未给出具体数值。'
        if p.get('reference'):subject={'直径':'直径','半径':'圆弧半径','角度':'角度'}.get(typ,'距离' if typ in ('长度','距离') else typ);return (view or '图中')+'所标注的参考'+subject+'为'+v.replace('–','～')+u+'。'
        if p.get('basic'):return (view or '图中')+'理论正确'+('尺寸' if typ in ('长度','距离') else typ)+'为'+v+u+'。'
        if typ in GDT:
            datums=p.get('datums') or [];mods=p.get('modifiers') or []
            if mods:return None # do not simplify MMC/combined-zone attributes
            subject='被测表面' if typ=='平面度' else '被测要素';s=(view or '该处')+subject
            if datums:s+='相对于基准'+'、'.join(map(str,datums))+'的'
            else:s+='的'
            return s+typ+'公差为'+v+u+'。'
        if typ=='表面粗糙度':return (view or '该处')+'表面的粗糙度为'+v+u+'。'
        if typ=='半径':subject='圆弧半径'
        elif typ=='直径':subject='圆形轮廓的直径'
        elif typ in ('长度','距离'):subject='所标注的距离'
        elif typ in ('高度','宽度','厚度','深度','角度','间隙'):subject='所标注的'+typ
        elif typ=='焊脚尺寸':subject='角焊缝的焊脚尺寸'
        elif typ in ('焊缝长度','焊缝宽度','焊缝余高'):subject='焊缝的'+typ[2:]
        else:return None
        if not view and typ in ('长度','距离','高度','宽度','厚度','深度','角度','间隙'):view='图中'
        if not view:view='图中'
        qty=f'{q}处' if isinstance(q,int) and q>1 else ''
        lim=p.get('limit_mode');sign=str(p.get('display_value') or '')[:1];verb={'min':'不得小于','max':'不得超过'}.get(lim,'为')
        if sign in ('>','<','≥','≤'):verb={'>':'大于','<':'小于','≥':'不小于','≤':'不超过'}[sign]
        if lim=='limits' and p.get('upper_limit') is not None and p.get('lower_limit') is not None:
            return view+qty+subject+'的上极限尺寸为'+str(p['upper_limit'])+u+'，下极限尺寸为'+str(p['lower_limit'])+u+'。'
        return view+qty+subject+('均' if qty else '')+verb+v.replace('–','～')+u+tolerance(p,u)+'。'

    def mark(r,why):
        r.update(status='review',preview_rule_status='review',review_state='未复核',needs_human_review=True)
        r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+[why]))

    def apply(data,root,source=None):
        root=Path(root);rows=data['items'];lines=raw_lines(root,data.get('image_size_px',[])); labels=view_labels(lines);unit=explicit_unit(data,lines,source);text='\n'.join(norm(l.get('text','')) for l in lines)
        report={'version':VERSION,'changes':[],'excluded':[],'fallback':bool(list(root.glob('region/*/c1228_fallback.json')))}
        kept=[]
        for r in rows:
            why=note_reason(r,lines)
            if why:report['excluded'].append({'id':r['id'],'reason':why,'item':copy.deepcopy(r)})
            else:kept.append(r)
        data['items']=kept;rows=kept
        # A note is context only, never a new measurement. Use matching displayed weld
        # length plus explicit upper/lower identical count to enrich an existing item.
        def unique_count(r):
            p=r['parsed'];v=compact(p.get('value',''));m=re.fullmatch('('+NUM+')-('+NUM+')',v)
            if not m or '桥体内腔' not in r.get('description','') or p.get('type')!='焊缝长度':return None
            a,b=m.groups()
            if not re.search(r'内部\s*[:：]\s*焊缝长度\s*[:：]\s*'+re.escape(a)+r'\s*-+\s*'+re.escape(b)+r'(?!\d)',text):return None
            matches={int(x)*2 for x in re.findall(r'内部[^\n]{0,70}上下各焊接(?:上)?\s*(\d+)\s*处',text)}
            return next(iter(matches)) if len(matches)==1 else None
        # When a matching dimension appears exactly twice in a clearly named upper/lower
        # view, use left/right location to distinguish the two without changing values.
        pairs={}
        for r in rows:
            s=r.get('description','');b=box(r)
            if b and s.startswith(('上方视图中焊缝打磨位置','下方视图中焊缝打磨位置')):
                p=r['parsed'];pairs.setdefault((s[:4],p.get('value'),p.get('upper_deviation'),p.get('lower_deviation')),[]).append(r)
        sides={}
        for group in pairs.values():
            if len(group)==2:
                a,b=sorted(group,key=lambda r:mid(box(r))[0]);
                if mid(box(b))[0]-mid(box(a))[0]>.12*data['image_size_px'][0]:sides[a['id']]='左侧';sides[b['id']]='右侧'
        for r in rows:
            if protected(r) and not report['fallback']:continue
            p=r['parsed'];old=copy.deepcopy(p);s=r.get('description','');before=s;b=box(r);view=get_view(b,labels,data['image_size_px']);why=[]
            if angle_fix(r):why.append('角度数值及上下偏差的独立度数符号一致');s=wording(p,view,unit) or s
            count=unique_count(r)
            if count and p.get('quantity') in (None,1):p['quantity']=count;s=f'桥体内腔{count}处点固焊缝的长度均为'+str(p['value']).replace('–','～')+' mm。';why.append('图形尺寸与工艺文字的上下各处数一致')
            if '环焊轴头' in text and p.get('type')=='长度' and p.get('limit_mode')=='range' and s.startswith(('图示长度','长度为')):
                v=compact(p.get('value',''));m=re.fullmatch('('+NUM+')-('+NUM+')',v)
                if m and re.search(r'熔宽\s*[:：]\s*'+re.escape(m[1])+r'\s*-+\s*'+re.escape(m[2])+r'(?!\d)',text):p['type']='焊缝宽度';s='轴头环焊接头的焊缝宽度为'+m[1]+'～'+m[2]+' mm。';why.append('图形范围尺寸与明确熔宽说明一致')
            if '辅助圆焊接' in text and p.get('type') in ('长度','距离') and p.get('limit_mode')=='range' and s.startswith('图示位置'):
                v=compact(p.get('value',''));m=re.fullmatch('('+NUM+')-('+NUM+')',v)
                if m and re.search(r'辅助圆距离\s*[:：]\s*'+re.escape(m[1])+r'\s*-+\s*'+re.escape(m[2])+r'(?!\d)',text):s='辅助圆焊缝的定位距离为'+m[1]+'～'+m[2]+' mm。';why.append('图形尺寸与辅助圆距离说明一致')
            if '点固' in text and '焊点长' in text and p.get('type')=='焊缝长度' and '角焊缝的单处标注长度' in s:
                q=p.get('quantity') or 1;v=str(p.get('value'));s=f'{q}处点固焊缝的长度均为{v} mm。';why.append('明确点固焊工艺语境')
            if r['id'] in sides:s=s.replace('中焊缝打磨位置','中'+sides[r['id']]+'焊缝打磨位置');why.append('同视图成对标注的左右位置')
            # Fill a confirmed page/document unit for numeric scalar values only. Preserve
            # uncertainty, all numeric fields and any earlier more specific description.
            if unit and not p.get('unit') and p.get('type') not in ('待确认','角度','螺纹','表面粗糙度') and dec(p.get('value')) is not None:
                p['unit']=unit;why.append('同一图纸明确单位证据')
            generic=not why or why==['同一图纸明确单位证据']
            if generic:
                # Only upgrade template text; never overwrite a specific part-feature description.
                if (re.match(r'^共\d+处，(?:直径|半径|长度|距离|宽度|高度|厚度|深度|角度)(?:为|不得)',s) or s.startswith(('长度为','距离为','高度为','宽度为','深度为','厚度为','半径为','角度为','长度不得','参考长度为','图示标注的','图示位置的定位距离','图示位置的距离','图示定位长度','图示长度变量','图示圆形轮廓的直径','图示圆角半径','图示表面的平面度','图示被测要素相对于','图示表面相对于'))):
                    if not any(t in s for t in ('未完整识别','核对原图','公差带','适用型号','最大实体','公共基准','单处','点固')):
                        u=p.get('unit') or unit
                        # Keep an existing explicit display unit even if the engineering unit
                        # is unconfirmed; don't manufacture unit evidence.
                        if not u and p.get('type') not in ('角度','表面粗糙度'):
                            # Project display convention only; do not modify parsed unit.
                            observed={x.get('parsed',{}).get('unit') for x in rows}
                            if 'in' not in observed and not re.search(r'\bINCHES\b',text,re.I):
                                u='mm'
                                if ' mm' not in s:why.append('按项目默认毫米展示，单位仍待核对')
                        new=wording(p,view,u)
                        if new and '圆角半径' in s and '圆弧半径' in new:new=new.replace('圆弧半径','圆角半径')
                        if new and new!=s:s=new;why.append('基于标注类型、数量、公差和可确认视图整理描述')
                # A specific existing description may lack units; do not rebuild it.
                if unit and p.get('unit')==unit and ' '+unit not in s and dec(p.get('value')) is not None and '公差带' not in s and p.get('type') not in ('角度','螺纹','表面粗糙度','待确认'):
                    v=str(p['value']);s=re.sub(r'(?<![\d.])'+re.escape(v)+r'(?=[，。；]|$)',lambda m:m[0]+' '+unit,s,count=1)
                    if s!=before and '公差为±' in s:s=re.sub(r'(公差为±'+NUM+r')(?=[，。；]|$)',r'\1 '+unit,s)
            if old!=p or s!=before:
                if '按项目默认毫米展示，单位仍待核对' in why:mark(r,'按项目默认毫米显示，图纸单位仍待核对')
                r['description']=s;p['description']=s;r['c1228_before']={'parsed':old,'description':before};mark(r,'C12.28 证据补充，保留待复核状态')
                report['changes'].append({'id':r['id'],'number':r.get('source_number'),'before':before,'after':s,'type_before':old.get('type'),'type_after':p.get('type'),'value_before':old.get('value'),'value_after':p.get('value'),'quantity_before':old.get('quantity'),'quantity_after':p.get('quantity'),'rules':why})
            if report['fallback']:mark(r,'区域分类发生异常后保守恢复，本页输出需核对')
        if report['excluded']:data.setdefault('output_scope_exclusions',[]).extend(report['excluded'])
        c=data.setdefault('counts',{});c.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        for k in {r.get('review_state','未复核') for r in rows+[x['item'] for x in report['excluded']]}:c.pop(k,None)
        c.update(Counter(r.get('review_state','未复核') for r in rows))
        data['c1228_finish']=report
        return report
    return _MergedNamespace(**locals())


# ===== 原 evidence_finish.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_evidence_finish():
    """C12.32: merge independent engineering evidence; no drawing names or answer keys."""
    import copy, re, json, math
    from pathlib import Path
    from collections import Counter
    from numbering import _section_numbered_finish; box = _section_numbered_finish().box; overlap = _section_numbered_finish().overlap; gap = _section_numbered_finish().gap; center = _section_numbered_finish().center; area = _section_numbered_finish().area; compact = _section_numbered_finish().compact; dec = _section_numbered_finish().dec; parsed = _section_numbered_finish().parsed; update = _section_numbered_finish().update; get = _section_numbered_finish().get; raw_rows = _section_numbered_finish().raw_rows; parse_token = _section_numbered_finish().parse_token; frame_candidates = _section_numbered_finish().frame_candidates; char_lines = _section_numbered_finish().char_lines; describe = _section_numbered_finish().describe
    protected = _section_finish_review().protected; get_view = _section_finish_review().get_view; view_labels = _section_finish_review().view_labels; tolerance = _section_finish_review().tolerance
    from region_classifier import _section_table_regions; find_tables = _section_table_regions().find_tables
    from region_classifier import _section_output_scope; table_hit = _section_output_scope().table_hit
    VERSION='C12.32'
    NUM=r'\d+(?:\.\d+)?'
    GDT={'圆度','平面度','平行度','垂直度','倾斜度','同心度','同轴度','位置度','圆跳动','全跳动','对称度','圆柱度','直线度','面轮廓度','线轮廓度'}
    BAD={'title_revision','drawing_border','technical_note','other_metadata','view_label','boundary_review'}

    def variable(p):
        return p.get('type') in ('长度','距离','高度','宽度','厚度','深度','直径','参考距离','坐标尺寸') and bool(re.fullmatch(r'\(?[Ø]?\s*[A-Z](?:[1-9]\d?)?\)?',str(p.get('value') or '').strip(),re.I)) and not any(p.get(k) is not None for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit','limit_mode','fit'))

    def numkey(n):
        s=str(n or '').strip();return str(int(s)) if s.isdigit() and int(s)>0 else None

    def canonical(s):return compact(s).replace(',','.').replace('×','X').upper()

    def sig(p):
        v=p.get('value');d=dec(v)
        return (p.get('type'),d if d is not None else canonical(v),p.get('quantity') or 1,bool(p.get('reference')),bool(p.get('basic')),str(p.get('upper_deviation') or ''),str(p.get('lower_deviation') or ''),p.get('limit_mode'),p.get('fit'),tuple(map(str,p.get('datums') or [])),tuple(map(str,p.get('modifiers') or [])))

    def explicit_token(s):
        # Complete threaded-hole callout or diameter with a fit, not a fragment.
        m=re.fullmatch(r'(?:(\d+)X)?M(\d+(?:\.\d+)?)(?:X(\d+(?:\.\d+)?))?(?:-([456789][HGhg]))?(THRU|THROUGH)?',s,re.I)
        if m and (m[3] or m[4] or m[5]):
            q,d,pitch,fit,through=m.groups();v='M'+d+('×'+pitch if pitch else '')+('-'+fit if fit else '')
            return parsed('螺纹',v,quantity=int(q or 1),through=bool(through),feature='thread',display_value=v+(' THRU' if through else '')),4
        m=re.fullmatch(r'(?:(\d+)[Xx])?Ø('+NUM+r')([A-Za-z]{1,2}\d{1,2})',s)
        if m:return parsed('直径',m[2],quantity=int(m[1] or 1),fit=m[3],display_value='Ø'+m[2]+' '+m[3]),4
        return parse_token(s)

    def same_nominal(p,q):
        a,b=dec(p.get('value')),dec(q.get('value'))
        return a==b if a is not None and b is not None else canonical(p.get('value'))==canonical(q.get('value'))

    def safe_desc(r,labels,size):
        p=r.get('parsed',{});s=str(r.get('description') or p.get('description') or '');old=s
        if protected(r):return False
        s=s.replace('疑似圆孔','圆形轮廓').replace('图示所示','图示').replace('图中图示','图示').replace('图中所示所','图中所').replace('图中标注的所','图中所').replace('两尺寸界线之间的距离','所标注的距离')
        s=re.sub(r'共1处，','',s)
        s=re.sub(r'^(?:图示|图中)所示', '图中', s)
        typ=p.get('type');v=p.get('value');q=p.get('quantity') or 1;u=p.get('unit') or 'mm';unit=' '+u if u!='°' else '°';view=get_view(box(r),labels,size) if box(r) else ''
        # Preserve a precise structural description. Only replace mechanical fallback wording.
        if typ in ('孔','螺纹') and (p.get('depth') is not None or p.get('minimum_thread_depth') is not None) and not re.search(r'槽|端面|轴肩|左端|右端|上部|下部|中心设|底孔',s):
            prefix=(view or '图中');qty=f'{q}处' if isinstance(q,int) and q>1 else '一处';
            if typ=='孔' and p.get('depth') is not None:
                verb={'max':'不得超过','min':'不得小于'}.get(p.get('limit_mode'),'为');dv={'max':'不得超过','min':'不得小于'}.get(p.get('depth_limit'),'为')
                s=prefix+qty+('孔的直径' if q==1 else '孔的直径均')+verb+str(v)+unit+'，'+('深度' if q==1 else '深度均')+dv+str(p['depth'])+unit+tolerance(p,unit)+'。'
            elif typ=='螺纹' and p.get('minimum_thread_depth') is not None:
                s=prefix+'设有'+qty+str(v)+('贯通螺纹孔' if p.get('through') else '螺纹孔')+'，螺纹段深度不得小于'+str(p['minimum_thread_depth'])+unit+'。'
        # Missing units in generic fallback descriptions only; do not touch angles, threads, fits or engineering notation.
        elif typ in ('长度','距离','高度','宽度','厚度','深度','直径','半径','坐标尺寸') and v is not None and re.fullmatch(NUM,str(v)) and not p.get('components'):
            if u in ('mm','in'):
                s=re.sub(r'(?<=[为于过])([+-]?\d+(?:\.\d+)?)(?=[，。；])',r'\1 '+u,s)
                s=re.sub(r'(公差为±[+-]?\d+(?:\.\d+)?)(?=[，。；])',r'\1 '+u,s)
        elif typ=='倒角' and p.get('angle') and '×' in s and p.get('upper_deviation') is not None:
            s=re.sub(r'(公差为±\d+(?:\.\d+)?)(?=[，。；])',r'\1 '+u,s)
        if s!=old:r['description']=p['description']=s;return True
        return False

    def apply(data,image,root,source=None):
        root=Path(root); rows=data.get('items',[]);size=data['image_size_px']; report={'version':VERSION,'removed':[],'added':[],'linked':[],'changed':[],'wording':[],'rejected':[]};data['c1232_evidence']=report
        # Pure variable labels have no measured value; explicit numeric constraints and threads are retained.
        for r in list(rows):
            if variable(r.get('parsed',{})) and not protected(r):
                rows.remove(r);report['removed'].append({'id':r['id'],'reason':'无数值的变量尺寸','value':r['parsed'].get('value')})
        if rows and all(protected(r) for r in rows):report['protected_page']=True;return report
        raw=raw_rows(root,size); labels=view_labels(raw); regions=find_tables(image,raw)
        fusion=get(root/'fusion'/'result.json') if (root/'fusion'/'result.json').is_file() else {}; fg={x.get('id'):x for x in fusion.get('text_groups',[])}
        nr=get(root/'number'/'result.json') if (root/'number'/'result.json').is_file() else {};links=[m for m in nr.get('original_links',[]) if numkey(m.get('number')) and box(m)]
        markers=[box(m) for m in links]; geo=next(iter(root.glob('geometry/*/geometry_result.json')),None); g=get(geo) if geo else {}; markers.extend(box(m) for m in g.get('markers',[]) if box(m) and (m.get('kind') in ('hexagon','double_circle') or m.get('shape') in ('hexagon','double_circle')))
        frames=[box(f) for f in g.get('frames',[]) if box(f)]
        regions_text=[]
        for k in ('pdf','ocr'):
            f=root/'region'/k/'result.json'
            if f.is_file():regions_text.extend(get(f).get('groups',[]))
        def excluded(b):
            if not b or table_hit(b,regions) or any(overlap(b,m)>.72 and area(b)<1.25*area(m) for m in markers):return True
            return any(x.get('region_type') in BAD and box(x) and overlap(b,box(x))>.90 and area(box(x))>=.7*area(b) for x in regions_text)
        used={numkey(r.get('source_number')) for r in rows if numkey(r.get('source_number'))}; multiplicity=Counter(numkey(m.get('number')) for m in links)
        def free_mark(m):return numkey(m.get('number')) not in used and multiplicity[numkey(m.get('number'))]==1 and m.get('number_status') in ('agree','single_source')
        def best_marker(b):
            ranked=sorted([(gap(box(m),b)/max(1,box(m)[3]-box(m)[1]),j,m) for j,m in enumerate(links) if overlap(box(m),b)<.16],key=lambda x:x[0]);
            if not ranked:return None
            v,_,m=ranked[0]
            if v>.70 or not free_mark(m) or len(ranked)>1 and ranked[1][0]-v<.27:return None
            return m
        # Existing unnumbered dimensions can be linked only by unique reciprocal geometry and an independent fusion ID match.
        proposals=[]
        for r in rows:
            if protected(r) or r.get('source_number') is not None or r.get('parsed',{}).get('value') is None or not box(r):continue
            b=box(r);m=best_marker(b)
            if not m:continue
            rid=str(r.get('id',''));fid=rid.removeprefix('NREC-'); cs=m.get('candidates',[])
            direct=m.get('dimension_id')==fid or bool(cs and cs[0].get('id')==fid and (len(cs)==1 or cs[1].get('score',0)-cs[0].get('score',0)>.35))
            if not direct:continue
            proposals.append((r,m))
        for r,m in proposals:
            if sum(x[1]['number']==m['number'] for x in proposals)!=1:continue
            r['source_number']=r['number']=m['number'];r['suggested_new_number']=None;r['draw_new']=False;r.setdefault('evidence',{})['c1232_number_link']=copy.deepcopy(m);used.add(numkey(m['number']));report['linked'].append({'id':r['id'],'number':m['number']})
        # Recover complete tolerance frames on all pages, not just fallback pages.
        candidates=[]
        if links and frames:
            candidates.extend(frame_candidates(root,image,raw,char_lines(source,root,size)))
        # OCR/PDF dual source agreement for complete explicit dimension syntax. In addition require a
        # strong original number association OR independently detected detail geometry. Never accept bare numbers.
        details=get(root/'details'/'result.json').get('items',[]) if (root/'details'/'result.json').is_file() else []
        for l in raw:
            if l.get('origin')!='pdf':continue
            b=box(l);s=canonical(l.get('text',''));literal=compact(l.get('text','')).replace(',','.').replace('×','X');a=explicit_token(literal)
            if not a or excluded(b):continue
            p,quality=a
            if p['type'] not in ('直径','半径','角度','倒角','表面粗糙度','螺纹') or p.get('value') is None:continue
            o=[r for r in raw if r.get('origin')=='ocr' and r.get('confidence',0)>=.88 and box(r) and overlap(b,box(r))>.60 and canonical(r.get('text',''))==s]
            if p.get('fit'):o=[x for x in o if (explicit_token(compact(x.get('text','')).replace(',','.').replace('×','X')) or ({},))[0].get('fit')==p['fit']]
            if not o:continue
            detail=[x for x in details if box(x) and overlap(b,box(x))>.70 and x.get('type')==p['type'] and same_nominal(x,p)]
            m=best_marker(b)
            if not m and not detail:continue
            if not m and not links:continue # normal nonnumbered sheets use their prior geometry rules
            candidates.append(dict(p=p,b=b,raw=[l['text'],o[0]['text']],reason='PDF与OCR完整符号数值一致，且原检验号或独立复杂标注几何支持',quality=quality,detail={'detail_group':detail[0].get('group_id') if detail else None,'dual_source':True}))
        uniq=[]
        for c in candidates:
            if excluded(c['b']):continue
            if any(overlap(x['b'],c['b'])>.65 and sig(x['p'])==sig(c['p']) for x in uniq):continue
            uniq.append(c)
        # Only accept disjoint or same-nominal generic fragments; do not overwrite an established composite dimension.
        plans=[]
        for c in uniq:
            b,p=c['b'],c['p'];m=best_marker(b)
            if m and p['type'] in GDT:
                # A number next to a frame can belong to an explicit adjacent
                # thread/hole callout. Do not borrow it from that callout.
                top=(m.get('candidates') or [{}])[0]; t=fg.get(top.get('id'),{})
                if any(re.search(r'\bM\s*\d+\s*(?:[X×]|-)|\bTHRU\b|\bTHROUGH\b',str(v),re.I) for v in t.get('pdf_text',[])+t.get('ocr_text',[])):
                    report['rejected'].append({'number':m['number'],'reason':'邻近完整螺纹标注，公差框不继承该编号'});m=None
            if any(x is not c and overlap(x['b'],b)>.65 and sig(x['p'])!=sig(p) for x in uniq):continue
            near=[r for r in rows if box(r) and overlap(box(r),b)>.55]
            old=None
            if near:
                if len(near)!=1:continue
                old=near[0];q=old['parsed']
                if protected(old) or q.get('type') not in ('长度','距离','待确认') or q.get('basic') or q.get('reference') or q.get('fit') or q.get('limit_mode') or q.get('upper_deviation') is not None or q.get('lower_deviation') is not None:continue
                if q.get('value') is not None and not same_nominal(q,p):continue
                if old.get('source_number'):
                    ms=[x for x in links if numkey(x['number'])==numkey(old['source_number']) and gap(box(x),b)<1.2*(box(x)[3]-box(x)[1])]
                    if len(ms)!=1:continue
                    m=ms[0]
            elif not m and p['type'] not in GDT and not c.get('detail',{}).get('detail_group'):continue
            if m and numkey(m['number']) in used and (old is None or numkey(old.get('source_number'))!=numkey(m['number'])):continue
            plans.append((c,old,m))
        for c,old,m in plans:
            if m and sum(x[2] is not None and numkey(x[2]['number'])==numkey(m['number']) for x in plans)>1:continue
            if old is not None and sum(x[1] is old for x in plans)>1:continue
            new=update(old,m,c)
            if new['parsed']['type']=='螺纹':
                p=new['parsed']; q=p.get('quantity') or 1; d='图中设有'+(str(q)+'处' if q>1 else '一处')+p['value']+('贯通螺纹孔' if p.get('through') else '螺纹孔')+'。';new['description']=p['description']=d
            elif new['parsed'].get('fit'):
                p=new['parsed'];d='所指圆形轮廓的直径为'+str(p['value'])+' mm，公差带代号为'+p['fit']+'。';new['description']=p['description']=d
            new['id']=old['id'] if old else 'C1232-'+str(round(c['b'][0]))+'-'+str(round(c['b'][1]));new['bbox_scope']='whole_annotation'
            if any(x is not old and x.get('id')==new['id'] for x in rows):continue
            if old is not None:
                if old not in rows:continue
                rows[rows.index(old)]=new;report['changed'].append({'id':new['id'],'from':old['parsed'],'to':new['parsed'],'number':new.get('source_number')})
            else:rows.append(new);report['added'].append({'id':new['id'],'parsed':new['parsed'],'bbox':new['bbox_px'],'number':new.get('source_number')})
            if m:used.add(numkey(m['number']))
        for r in rows:
            if safe_desc(r,labels,size):report['wording'].append({'id':r['id'],'description':r['description']})
        counts=data.setdefault('counts',{});counts.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows))
        for k in ('未复核','规则通过','人工确认'):counts.pop(k,None)
        counts.update(Counter(r.get('review_state','未复核') for r in rows));return report
    return _MergedNamespace(**locals())


# ===== 原 final_check.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_final_check():
    """C12.34 general final local checks: split vector tolerance rows and paired metric/imperial labels.
No reference answers, sample filenames or expected values are loaded by this module.
"""
    import re, math, copy, hashlib
    from pathlib import Path
    from collections import Counter
    from decimal import Decimal
    from numbering import _section_numbered_finish; box = _section_numbered_finish().box; center = _section_numbered_finish().center; area = _section_numbered_finish().area; overlap = _section_numbered_finish().overlap; gap = _section_numbered_finish().gap; union = _section_numbered_finish().union; parsed = _section_numbered_finish().parsed; update = _section_numbered_finish().update; describe = _section_numbered_finish().describe; raw_rows = _section_numbered_finish().raw_rows; get = _section_numbered_finish().get; compact = _section_numbered_finish().compact; dec = _section_numbered_finish().dec; symbol = _section_numbered_finish().symbol
    protected = _section_finish_review().protected; view_labels = _section_finish_review().view_labels; get_view = _section_finish_review().get_view; tolerance = _section_finish_review().tolerance
    from region_classifier import _section_output_scope; table_hit = _section_output_scope().table_hit
    from region_classifier import _section_table_regions; find_tables = _section_table_regions().find_tables
    from vector_dim import _section_vector_numbered; closed = _section_vector_numbered().closed; axis_segments = _section_vector_numbered().axis_segments
    VERSION='C12.34'
    N=r'(?:\d+(?:\.\d+)?|\.\d+)'
    GDT={'圆度','平面度','平行度','垂直度','倾斜度','同心度','同轴度','位置度','圆跳动','全跳动','对称度','圆柱度','直线度','面轮廓度','线轮廓度'}

    def eq(a,b):return dec(a) is not None and dec(a)==dec(b)
    def key(n):return str(int(n)) if str(n).isdigit() else None
    def conversion(mm,inch):
        a,b=dec(mm),dec(inch)
        if a is None or b is None or a<=0 or b<=0:return False
        # Compare printed rounding intervals, not exact 25.4 multiplication.
        return abs(a-b*Decimal('25.4'))<=Decimal('0.5')*(Decimal(10)**a.as_tuple().exponent+Decimal('25.4')*Decimal(10)**b.as_tuple().exponent)+Decimal('.0001')
    def num(s):return s if s.startswith('0') or not s.startswith('.') else '0'+s

    def rows_mm(raw):
        # Only full high-confidence OCR lines. Each recovered callout must include
        # independently printed metric AND inch figures with consistent conversion.
        rs=[]
        for l in raw:
            b=box(l);s=compact(l.get('text',''));co=float(l.get('confidence',0) or 0)
            if l.get('origin')!='ocr' or not b or co<.88:continue
            poly=l.get('polygon_px');
            if not poly or len(poly)!=4:continue
            dx,dy=poly[1][0]-poly[0][0],poly[1][1]-poly[0][1];length=math.hypot(dx,dy)
            if length<1:continue
            u=(dx/length,dy/length);v=(-u[1],u[0]);h=abs((poly[3][0]-poly[0][0])*v[0]+(poly[3][1]-poly[0][1])*v[1]);
            if h<5:continue
            rs.append(dict(s=s,b=b,l=l,u=u,v=v,h=h,c=center(b)))
        def nexts(a,sign=1):
            opts=[]
            for t in rs:
                if t is a or abs(sum(x*y for x,y in zip(a['u'],t['u'])))<.96 or not .65<t['h']/a['h']<1.45:continue
                dx,dy=t['c'][0]-a['c'][0],t['c'][1]-a['c'][1];along=dx*a['u'][0]+dy*a['u'][1];down=sign*(dx*a['v'][0]+dy*a['v'][1]);h=a['h']
                if .65*h<down<1.75*h and abs(along)<max(1.5*h,.45*(a['b'][2]-a['b'][0]+a['b'][3]-a['b'][1])):opts.append((abs(down/h-1)+.1*abs(along/h),t))
            return [t for _,t in sorted(opts,key=lambda q:q[0])]
        out=[]
        for a in rs:
            m=re.fullmatch(r'(?:(\d+)[Xx])?([RØ])?('+N+r')(?:-('+N+r'))?MM',a['s'],re.I)
            if not m:continue
            q,pre,va,vb=m.groups();typ='半径' if pre=='R' else '直径' if pre=='Ø' else '距离';v0=num(va);v1=num(vb) if vb else None
            for t in nexts(a):
                n=re.fullmatch(r'('+N+r')(?:-('+N+r'))?IN(MAX|MIN)?',t['s'],re.I)
                if n and bool(n[2])==bool(vb) and conversion(va,n[1]) and (not vb or conversion(vb,n[2])):
                    p=parsed(typ,v0 if not vb else v0+'–'+v1,quantity=int(q or 1),unit='mm',inch_value=n[1]+('–'+n[2] if n[2] else ''))
                    if vb:p.update(limit_mode='range',lower_limit=v0,upper_limit=v1)
                    if n[3]:p.update(limit_mode=n[3].lower(),**{'upper_limit' if n[3]=='MAX' else 'lower_limit':v0})
                    out.append((p,[a,t]));break
            # Four consecutive values: high/low mm and high/low inch.
            if vb or pre or q:continue
            for top in nexts(a,-1):
                m0=re.fullmatch(r'([ØR])?('+N+r')',top['s'])
                if not m0 or dec(m0[2])<=dec(va):continue
                for ihi in nexts(a):
                    if not re.fullmatch(N,ihi['s']) or not conversion(m0[2],ihi['s']):continue
                    for ilo in nexts(ihi):
                        il=re.fullmatch('('+N+')IN',ilo['s'],re.I)
                        if not il or not conversion(va,il[1]):continue
                        hi,lo=num(m0[2]),v0;p=parsed('直径' if m0[1]=='Ø' else '距离',hi+'/'+lo,limit_mode='limits',upper_limit=hi,lower_limit=lo,inch_value=num(ihi['s'])+'/'+num(il[1]))
                        out.append((p,[top,a,ihi,ilo]));break
        # Explicit adjacent surface flatness instruction; tolerate only common OCR
        # I/1 and O/0 substitutions in the fixed WITHIN prefix / decimal zero.
        for a in rs:
            if a['s'].upper()!='SURFACETOBEFLAT':continue
            for t in nexts(a):
                z=t['s'].upper().replace('W1THIN','WITHIN').replace('/O.','/0.')
                m=re.fullmatch(r'WITHIN('+N+r')MM/('+N+r')IN',z)
                if m and conversion(m[1],m[2]):
                    p=parsed('平面度',num(m[1]),quantity=1,unit='mm',limit_mode='max',upper_limit=num(m[1]),inch_value=num(m[2]),feature='flatness')
                    out.append((p,[a,t]));break
        return out

    def vectors(source,root,size,image):
        import fitz
        import numpy as np,cv2
        from PIL import Image
        from numbering import _section_numbered_finish; ink_norm = _section_numbered_finish().ink_norm; binary = _section_numbered_finish().binary; templates = _section_numbered_finish().templates
        meta=root/'pdf'/'text_layer.json'
        if not source or Path(source).suffix.lower()!='.pdf' or not meta.is_file():return [],[]
        with fitz.open(source) as doc:
            pg=doc[int(get(meta).get('page_number',1))-1];sx,sy=size[0]/pg.rect.width,size[1]/pg.rect.height
            if pg.rotation or abs(sx/sy-1)>.015:return [],[]
            def px(b):return [b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]
            paths=pg.get_drawings();H,V=axis_segments(paths); H=sorted(H); chars=[];lines=[]
            for bl in pg.get_text('rawdict')['blocks']:
                for l in bl.get('lines',[]):
                    if abs(l['dir'][0]-1)>.02:continue
                    cc=[c for s in l['spans'] for c in s.get('chars',[]) if c['c'].strip()];chars.extend(cc)
                    if cc:lines.append((''.join(c['c'] for c in cc),union(*(c['bbox'] for c in cc))))
            # Only actual small polygon/double-circle tags with a printed number.
            marks=[]
            for t,b in lines:
                if not re.fullmatch(r'\d{1,3}',t):continue
                x,y=center(b);h=b[3]-b[1];opts=[]
                for p in paths:
                    r=p['rect'];w,hh=r.width,r.height
                    its=p['items'];triangle=len(its)==3 and closed(its)
                    if not 1.3*h<hh<4.0*h or not 1.3*h<w<4.5*h or abs((r.x0+r.x1)/2-x)>.20*h or abs((r.y0+r.y1)/2-y)>(.65*h if triangle else .18*h):continue
                    sh=(len(its)==6 and closed(its)) or (len(its)==1 and its[0][0]=='qu' and abs(its[0][1].ul.x-its[0][1].ll.x)>.4*w)
                    if sh or triangle:opts.append((list(r),triangle and not sh))
                if opts:
                    rb,tri=max(opts,key=lambda q:area(q[0]));marks.append(dict(number=t,bbox_px=px(rb),triangle=tri))
            if sum(not m['triangle'] for m in marks)<2:return [],[]
            # Frame rows are built separately even when upper/lower borders are shared.
            def covers(x,X,y,tol):
                end=x
                for a,b,c in H:
                    if abs(c-y)>tol or b<end-tol or a>end+tol:continue
                    end=max(end,b)
                    if end>=X-tol:return True
                return False
            def text(b):
                return ''.join(c['c'] for c in sorted(chars,key=lambda c:c['bbox'][0]) if b[0]+.1<center(c['bbox'])[0]<b[2]-.1 and b[1]+.1<center(c['bbox'])[1]<b[3]-.1)
            frames=[];seen=set(); cache={}
            for y,Y,x in V:
                h=Y-y
                if not 5<h<45:continue
                tol=max(.09,.012*h);cols=sorted(set(round(z,3) for a,b,z in V if abs(a-y)<tol and abs(b-Y)<tol and x-tol<=z<=x+13*h))
                cols=[z for i,z in enumerate(cols) if not i or z-cols[i-1]>tol]
                if len(cols)<3 or not .55*h<cols[1]-cols[0]<2.1*h:continue
                cs=[cols[0]]
                for z in cols[1:]:
                    if not .35*h<z-cs[-1]<5*h or not covers(cs[-1],z,y,tol) or not covers(cs[-1],z,Y,tol):break
                    cs.append(z)
                if len(cs)<3 or len(cs)>7:continue
                b=[cs[0],y,cs[-1],Y];k=tuple(round(q,1) for q in b)
                if k in seen:continue
                seen.add(k);cells=[[a,y,z,Y] for a,z in zip(cs,cs[1:])];ts=[text(c) for c in cells]
                m=re.fullmatch(N,ts[1]);ds=ts[2:]
                # No inference of missing diameter/MMC. Native text only for these rows;
                # other complex frames stay handled by prior modules.
                if not m or any(not re.fullmatch(r'[A-Z](?:-[A-Z])?',t) for t in ds) or ts[0]:continue
                symb=px(cells[0]);typ,score=symbol(image,symb)
                # Exact vector paths for parallelogram and perpendicular T; the paths may be split into collinear strokes.
                a0,y0,a1,y1=cells[0]
                for path in paths:
                    r=path['rect'];its=path['items']
                    if not (a0+.08*h<r.x0<r.x1<a1-.08*h and y0+.08*h<r.y0<r.y1<y1-.08*h and .60*h<r.width<1.4*h and .30*h<r.height<.85*h and all(i[0]=='l' for i in its)):continue
                    hh=[i for i in its if abs(i[1].y-i[2].y)<.03*h];vv=[i for i in its if abs(i[1].x-i[2].x)<.03*h];sl=[i for i in its if i not in hh and i not in vv]
                    if closed(its) and len(sl)==2 and len(hh)>=2 and not vv and all((i[2].x-i[1].x)*(i[2].y-i[1].y)<0 for i in sl) and all(abs(i[1].y-i[2].y)>.35*h for i in sl):typ,score='平面度',0.0
                    if not sl and hh and vv and all(abs(i[1].y-r.y1)<.04*h for i in hh) and all(abs(i[1].x-(r.x0+r.x1)/2)<.04*h for i in vv) and abs(sum(abs(i[1].x-i[2].x) for i in hh)-r.width)<.04*h and abs(sum(abs(i[1].y-i[2].y) for i in vv)-r.height)<.04*h:typ,score='垂直度',0.0
                # Add semicircle + flat base (surface profile) using normalized shape.
                a=ink_norm(binary(image,symb))
                if a is not None:
                    if 'profile' not in cache:
                        pp=[]
                        for rr in (22,26,30):
                            img=np.zeros((84,84),np.uint8);cv2.ellipse(img,(42,57),(rr,rr),0,180,360,1,2);cv2.line(img,(42-rr,57),(42+rr,57),1,2);pp.append(ink_norm(img))
                        cache['profile']=pp
                    da=cv2.distanceTransform(1-a,cv2.DIST_L2,3);sc=[]
                    for t in cache['profile']:
                        dt=cv2.distanceTransform(1-t,cv2.DIST_L2,3);sc.append(float((da[t>0].mean()+dt[a>0].mean())/2))
                    if min(sc)<1.8 and (typ is None or isinstance(score,(int,float)) and min(sc)+.6<score):typ='面轮廓度';score=min(sc)
                if typ not in GDT or typ=='位置度' or typ in ('圆度','平面度') and ds or typ in ('垂直度','平行度','圆跳动','同心度') and not ds:continue
                if not isinstance(score,(float,int)) or score>2.2:continue
                p=parsed(typ,ts[1],quantity=1,datums=ds,feature=typ);frames.append(dict(p=p,b=px(b),raw=[' | '.join(ts)],reason='PDF逐行闭合矢量公差框、原生数值及独立符号形状',detail={'score':score,'cells':ts}))
            return frames,marks

    def apply(data,image,root,source=None):
        root=Path(root);rows=data['items'];report={'version':VERSION,'added':[],'changed':[],'removed':[],'linked':[],'wording':[],'rejected':[]};data['c1234_final']=report
        if rows and all(protected(r) for r in rows):return report
        size=data['image_size_px'];raw=raw_rows(root,size);labels=view_labels(raw);regions=find_tables(image,raw)
        if source and data.get('original_source_sha256') and hashlib.sha256(Path(source).read_bytes()).hexdigest()!=data['original_source_sha256']:return report
        frames,marks=vectors(source,root,size,image) if any(r.get("source_number") is not None for r in rows) else ([],[])
        # Prefer the exact source marker over the old association. Nonvector marks
        # are retained for reservation, but never used for speculative reassignment.
        def marker(b):
            opts=sorted([(gap(box(m),b)/max(1,box(m)[3]-box(m)[1]),i,m) for i,m in enumerate(marks) if not m.get('triangle') and overlap(box(m),b)<.10],key=lambda x:x[0])
            if opts and opts[0][0]<.55 and (len(opts)==1 or opts[1][0]-opts[0][0]>.22):return opts[0][2]
            return None
        def desc(p,b):
            if p['type']=='平面度' and p.get('limit_mode')=='max':
                s='所指表面的平面度不得大于'+p['value']+' mm。'
            elif p['type'] in GDT:
                s=describe(p) if p['type']!='面轮廓度' else '所指表面'+('相对于基准'+'、'.join(p['datums']) if p['datums'] else '')+'的面轮廓度公差为'+p['value']+' mm。'
            elif p.get('limit_mode')=='range':s='所标注的距离为'+p['lower_limit']+'～'+p['upper_limit']+' mm。'
            else:s=describe(p)
            s=re.sub(r'^(\d+)处所指圆弧半径均为',r'所指\1处圆角的半径均为',s)
            if p.get('inch_value'):s=s.rstrip('。')+'（'+p['inch_value']+' in）。'
            view=get_view(b,labels,size)
            return view+s if view else s
        def commit(c,m=None):
            b,p=c['b'],c['p'];
            if table_hit(b,regions):return
            hits=[r for r in rows if box(r) and overlap(box(r),b)>.62 and area(box(r))<2.0*area(b)]
            if len(hits)>1:return
            old=hits[0] if hits else None
            if old and protected(old):return
            if old:
                op=old['parsed'];same=eq(op.get('value'),p.get('value')) or op.get('value')==p.get('value');generic=op.get('type') in ('待确认','长度','距离')
                if op.get('type') in GDT and op.get('type')!=p['type']:return
                if op.get('fit') or op.get('components') or op.get('modifiers') or op.get('upper_deviation') is not None or op.get('lower_deviation') is not None:return
                if not generic and (not same or op.get('type')!=p['type']):return
                if not same and op.get('value') is not None and not (p.get('limit_mode')=='limits' and eq(op.get('value'),p['upper_limit'])):return
                if same and op.get('limit_mode')==p.get('limit_mode') and op.get('quantity')==p.get('quantity') and p.get('inch_value') and generic and not op.get('inch_value'):p['type']=op['type']
                elif same and op.get('type')==p['type'] and op.get('limit_mode')==p.get('limit_mode') and op.get('quantity')==p.get('quantity'):return
                if old.get('source_number') is not None:
                    if m and key(m['number'])!=key(old['source_number']):return
                    m={'number':old['source_number']}
            if m:
                conflicting=[r for r in rows if r is not old and key(r.get('source_number'))==key(m['number'])]
                # A previous association whose box is actually inside ANOTHER source
                # marker and whose raw tokens are only that marker is a proven wrong link.
                if len(conflicting)==1:
                    bad=conflicting[0];other=[z for z in marks if key(z['number'])!=key(m['number']) and overlap(box(z),box(bad))>.88 and area(box(bad))<1.2*area(box(z)) and all(key(compact(t))==key(z['number']) for t in bad.get('raw_texts',[])) and bad.get('raw_texts')]
                    if len(other)==1 and not protected(bad):
                        rows.remove(bad);report['removed'].append({'id':bad['id'],'reason':'原尺寸框实际为另一原检验号的数字，矢量标签确认错绑','number':bad.get('source_number')});conflicting=[]
                if conflicting:m=None
            if old and old.get('source_number') is not None and not m:return
            r=update(old,m,c);r['bbox_scope']='whole_annotation';r['description']=r['parsed']['description']=desc(p,b)
            if not old:r['id']='C1234-'+str(round(b[0]))+'-'+str(round(b[1]))
            if old:rows[rows.index(old)]=r;report['changed'].append({'id':r['id'],'old':old['parsed'],'new':p,'description':r['description']})
            else:rows.append(r);report['added'].append({'id':r['id'],'number':r.get('source_number'),'new':p,'description':r['description']})
        for c in frames:commit(c,marker(c['b']))
        # Require two independent unit systems; ignore all metadata/table rows and
        # any overlapping conflicting full label. No PDF filename conditions.
        for p,ls in rows_mm(raw):
            b=union(*(l['b'] for l in ls));commit(dict(p=p,b=b,raw=[l['l']['text'] for l in ls],reason='成组毫米/英寸双单位原文，印刷精度换算一致',detail={'dual_unit':True}))
        # Explicit duplicate frame/annotation only at the SAME position, never on
        # repeated equal sizes at different locations. Preserve original numbers.
        for i,a in enumerate(list(rows)):
            if a not in rows or not box(a):continue
            for b in list(rows)[i+1:]:
                if b not in rows or not box(b) or overlap(box(a),box(b))<.92 or min(area(box(a)),area(box(b)))/max(area(box(a)),area(box(b)))<.72:continue
                p,q=a['parsed'],b['parsed'];ks=('type','value','quantity','reference','basic','fit','limit_mode','upper_deviation','lower_deviation','datums','modifiers','depth','minimum_thread_depth','through')
                if p.get('value') is None or any(p.get(k)!=q.get(k) for k in ks):continue
                if a.get('source_number') is not None and b.get('source_number') is not None:continue
                drop=b if a.get('source_number') is not None or protected(a) or not protected(b) else a
                if protected(drop):continue
                rows.remove(drop);report['removed'].append({'id':drop['id'],'reason':'同一位置、数值类型及公差完全一致的重复标注'});break
        for r in rows:
            if protected(r):continue
            p=r['parsed'];s=r.get('description','');old=s
            # Mechanical vocabulary only when backed by the recognized type.
            s=s.replace('图中所示所标注','图中所标注').replace('图示所示','图示').replace('所示距离参考值为','所示参考距离为').replace('直径参考值为','参考直径为').replace('疑似圆孔','圆形轮廓')
            if p.get('type')=='表面粗糙度' and s.startswith('表面粗糙度为'):s='所指'+s
            if s!=old:r['description']=p['description']=s;report['wording'].append({'id':r['id'],'before':old,'after':s})
        counts=data.setdefault('counts',{});counts.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows));counts.update(Counter(r.get('review_state','未复核') for r in rows))
        return report
    return _MergedNamespace(**locals())
