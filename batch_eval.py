# -*- coding: utf-8 -*-
"""CAD batch evaluation, post-recognition only. Python 3.10+, stdlib only.
No model calls. No modification of recognition results. Reference truth is only read here.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, html, json, os, re, shutil, tempfile, traceback, unicodedata, zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

VERSION = "batch-eval-1.1"
FIELDS = ("类型","数值","数量","上偏差","下偏差","配合公差带","参考属性","基本尺寸属性","极限/约束","几何基准","几何修饰符","原编号")
STRUCTURED = FIELDS[:-1]
OK = {"preview_complete","preview_partial","complete","success","ok"}
MODES = {"local":"local","ocr":"local","pure_local":"local","pure_ocr":"local","llm":"llm","model":"llm","pure_model":"llm","pure_llm":"llm","cloud":"llm","hybrid":"hybrid","mixed":"hybrid"}
LABEL = {"local":"纯本地(PDF/OCR/规则)","llm":"纯大模型","hybrid":"混合"}
LINEAR = {"距离","长度","高度","宽度","厚度","深度","中心距","坐标尺寸","基本尺寸","尺寸","字符高度","凹入深度","凸出高度"}
GDT = {"位置度","平面度","垂直度","平行度","线轮廓度","面轮廓度","圆度","圆柱度","圆跳动","全跳动","同心度","同轴度","倾斜度","对称度","直线度","几何公差"}
def read(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mode(x): return MODES.get(str(x or "").strip().lower(),"")
def norm(x):
    if x is None:return ""
    return (unicodedata.normalize("NFKC",str(x)).replace("−","-").replace("–","~").replace("—","").replace("⌀","Ø").replace("Φ","Ø").replace("∅","Ø").replace("φ","Ø").replace("，",",").strip())
def textnorm(x):return re.sub(r"\s+","",norm(x)).lower()
def no(x):return x is None or norm(x) in ("","-","无","None","null","N/A")
def dec(x):
    if no(x):return None
    try:return Decimal(norm(x).replace(",","."))
    except InvalidOperation:return None
def sn(x):
    if no(x):return ""
    return str(x).strip().lstrip("0") or "0"
def typename(t):
    t=norm(t)
    t=re.sub(r"^(参考|基本|极限)","",t)
    return {"直径/配合":"直径","沉孔":"阶梯孔","焊缝宽度":"焊缝宽度","同轴度":"同心度"}.get(t,t)
def family(t):
    t=typename(t)
    if t in LINEAR or t=="尺寸":return "linear"
    if t in ("直径","孔","基准目标"):return "diameter"
    if t in ("沉头孔","阶梯孔"):return "compoundhole"
    if t in ("焊接标注","焊接尺寸","焊脚尺寸"):return "weld"
    return t
def fit(v):
    m=re.search(r"(?<=\d)\s*([HhGgFfJjKkMmNnPpRrSsTtUu]\d{1,2})\b",norm(v))
    return m.group(1) if m else ""
def numeric_value(v,t):
    v=norm(v)
    if not v:return None
    # Do not treat an ordinal fit band or unit as a nominal size.
    if typename(t)!="螺纹":
        v=re.sub(r"(?<=\d)\s*[HhGgFfJjKkMmNnPpRrSsTtUu]\d{1,2}\b","",v)
    if typename(t)!="坐标尺寸":v=re.sub(r"(\d),(\d)",r"\1.\2",v)
    v=re.sub(r"(?<=\d)-(?=\d)","~",v)
    tokens=re.findall(r"(?<![\d.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)",v)
    if not tokens:
        return (v,) if typename(t)=="焊接符号" and v else None
    try:values=tuple(Decimal(x) for x in tokens)
    except InvalidOperation:return None
    if len(values)==2 and ("~" in v or "/" in v) and typename(t) not in ("倒角","螺纹","焊接标注","坐标尺寸","边缘要求"):
        values=tuple(sorted(values))
    if typename(t)=="表面粗糙度":
        m=re.search(r"\b(Ra|Rz|Rq|Rt|AA)\s*",v,re.I)
        return ((m.group(1).lower() if m else "?"),)+values
    return values
def cmp_symbol(v):
    v=norm(v)
    for needle,op in (("<=","≤"),(">=","≥"),("≤","≤"),("≥","≥"),("<","<"),(">",">")):
        if needle in v:return op
    if re.search(r"\bmax\b|不得大于|不得超过|不大于|不超过",v,re.I):return "≤"
    if re.search(r"\bmin\b|不得小于|不小于",v,re.I):return "≥"
    return ""
def form(v,t,d=""):
    v=norm(v); t=typename(t); d=norm(d)
    c=cmp_symbol(v) or cmp_symbol(d)
    if c:return c
    if t not in ("焊接标注","坐标尺寸","螺纹","倒角","阶梯孔","边缘要求"):
        if "/" in v and len(re.findall(r"\d+(?:\.\d+)?",v))==2:
            # Parenthesized alternatives are not upper/lower limits.
            if not re.search(r"\)\s*/\s*\(",v): return "limits"
        if "~" in v or re.search(r"\d-\d",v):return "range"
    return ""
def _datum_clauses(d):
    # Explicit controlling datum list; a feature being assigned a datum
    # symbol is not itself a datum of the current tolerance frame.
    atom=r"[A-Z](?:-[A-Z])?(?:\s*(?:[ⓂⓁⓅ]|[（(](?:最大实体要求|最小实体要求|Ⓜ|Ⓛ|M|L)[）)]))?"
    chain=atom+r"(?:\s*[、,，/]\s*"+atom+r")*"
    pat=r"基准\s*(?:(?:依次|分别)?(?:为|是|采用)\s*)?("+chain+r")"
    out=[]
    for m in re.finditer(pat,d):
        before=d[max(0,m.start()-10):m.start()]
        after=d[m.end():m.end()+8]
        if re.search(r"(?:作为|设为|标记为|标为|定义为|指定为|建立为|形成|用作)\s*$",before):continue
        if re.match(r"(?:的)?(?:符号|标识|标签)\b",after):continue
        out.append(m.group(1))
    return out

def ref_datums(r):
    if typename(r.get("类型")) not in GDT:return None
    d=str(r.get("描述",""))
    vals=[]
    for chain in _datum_clauses(d):
        vals.extend(re.findall(r"[A-Z](?:-[A-Z])?",re.sub(r"[（(][^）)]*[）)]|[ⓂⓁⓅ]","",chain)))
    return tuple(dict.fromkeys(vals)) or None

def ref_mods(r):
    if typename(r.get("类型")) not in GDT:return None
    d=str(r.get("描述",""));out=[]
    if "CZ" in d or "公共公差带" in d:out.append("CZ")
    if "Ⓜ" in d or "最大实体" in d:out.append("M")
    if "Ⓛ" in d or "最小实体" in d:out.append("L")
    if "Ⓟ" in d or "延伸公差带" in d:out.append("P")
    if any(re.search(r"[Ⓜ]|[（(](?:最大实体要求|M)[）)]",c) for c in _datum_clauses(d)) or re.search(r"基准\s*[A-Z].{0,12}(?:也采用最大实体|带最大实体|Ⓜ)",d):out.append("DATUM:M")
    return tuple(sorted(set(out))) or None
def pred_datums(p):
    vals=p.get("datums")
    if not isinstance(vals,list):return None
    return tuple(str(v).strip().replace("Ⓜ","").replace("Ⓛ","").replace("Ⓟ","") for v in vals if v) or None
def pred_mods(p):
    out=[]
    for v in p.get("modifiers") or []:
        s=str(v); conv={"Ⓜ":"M","Ⓛ":"L","Ⓟ":"P","MMC":"M","LMC":"L","公共公差带":"CZ","最大实体":"M","最小实体":"L"}
        out.append(conv.get(s,s))
    if any("Ⓜ" in str(v) or re.search(r"\bM\b",str(v)) for v in (p.get("datums") or [])):out.append("DATUM:M")
    return tuple(sorted(set(out))) or None
def qty(v):
    d=dec(v)
    return int(d) if d is not None and d==d.to_integral_value() and d>=1 else None
def pred_obj(i):
    p=i.get("parsed")
    return p if isinstance(p,dict) else i
def actual_number(i):
    # An output preview's sequential display_number is NOT an original inspection identifier.
    return sn(i.get("source_number"))
def valopts(i):
    p=pred_obj(i); t=p.get("type")
    vs=[p.get("value"),p.get("display_value")]
    if p.get("angle") and typename(t) in ("倒角","沉头孔") and p.get("value") is not None:
        vs.append(str(p["value"])+"×"+str(p["angle"])+"°")
    return {x for v in vs if (x:=numeric_value(v,t)) is not None}
def value_same(r,i):
    ref=numeric_value(r.get("值"),r.get("类型"))
    return ref is not None and ref in valopts(i)
def fam_same(r,i):
    a,b=family(r.get("类型")),family(pred_obj(i).get("type"))
    return bool(a and b and (a==b))
def deviation(v,t):
    """Compare angular tolerances in arcseconds without dropping degree/minute symbols."""
    if typename(t)!='角度':return dec(v)
    raw=norm(v)
    u=raw[-1:] 
    if u in ("°","º","′","'","″",chr(34)):raw=raw[:-1].strip()
    n=dec(raw)
    return None if n is None else n*(Decimal(60) if u in ("′","'") else Decimal(1) if u in ("″",chr(34)) else Decimal(3600))

def reference_fields(r):
    non_dim = typename(r.get("类型")) in GDT or family(r.get("类型")) in ("compoundhole","weld") or typename(r.get("类型")) in ("表面粗糙度","焊缝长度","焊缝宽度","焊缝余高")
    return {"类型":typename(r.get("类型")),"数值":numeric_value(r.get("值"),r.get("类型")),"数量":qty(r.get("数量")),
            "上偏差":deviation(r.get("上公差"),r.get("类型")),"下偏差":deviation(r.get("下公差"),r.get("类型")),"配合公差带":fit(r.get("值")) or None,
            "参考属性":True if r.get("参考尺寸") else (None if non_dim else False),"基本尺寸属性":True if r.get("理论正确尺寸") else (None if non_dim else False),
            "极限/约束":form(r.get("值"),r.get("类型"),r.get("描述")) or None,
            "几何基准":ref_datums(r),"几何修饰符":ref_mods(r),
            "原编号":sn(r.get("序号")) if r.get("编号属性")=="原图编号" else None}
def prediction_fields(i):
    p=pred_obj(i); t=p.get("type"); val=p.get("display_value") or p.get("value")
    constraint=p.get("limit_mode")
    fm=form(val,t,i.get("description") or p.get("description") or "")
    if constraint=="range" and fm!="limits":fm=fm or "range"
    if constraint in ("limits","upper_lower","limit_pair","upper_lower_limits"):fm="limits"
    return {"类型":typename(t),"数值":valopts(i),"数量":qty(p.get("quantity")),
            "上偏差":deviation(p.get("upper_deviation",p.get("upper_tolerance")),t),
            "下偏差":deviation(p.get("lower_deviation",p.get("lower_tolerance")),t),
            "配合公差带":p.get("fit") or fit(val) or None,
            "参考属性":p.get("reference") if isinstance(p.get("reference"),bool) else None,
            "基本尺寸属性":p.get("basic") if isinstance(p.get("basic"),bool) else None,
            "极限/约束":fm or None,"几何基准":pred_datums(p),"几何修饰符":pred_mods(p),
            "原编号":actual_number(i) or None}
def app(rf,f):
    return rf[f] is not None and rf[f]!=""
def equal(f,a,b):
    if f=="数值":return a is not None and a in b
    if f=="几何修饰符":return a is not None and b is not None and set(a)==set(b)
    return a==b
def compare_fields(r,i):
    rf=reference_fields(r); pf=prediction_fields(i) if i else None; out={}
    for f in FIELDS:
        a=rf[f]; b=pf[f] if pf else None
        if not app(rf,f):
            if f in ("几何基准","几何修饰符","参考属性","基本尺寸属性"):
                # A legacy description may not specify all GD&T symbols; absence of explicit truth is not an error.
                out[f]="n/a";continue
            # Non-applicable fields do not inflate accuracy; report extra optional fields independently.
            out[f]="extra" if pf and b not in (None,"",(),set()) and f!="原编号" else "n/a"
        elif not pf or b is None or b=="" or b==set():out[f]="missing"
        elif equal(f,a,b):out[f]="correct"
        else:out[f]="wrong"
    return out
def content_ok(r,i):return bool(i and value_same(r,i) and fam_same(r,i))
def structured_ok(states):
    return all(states[f] in ("correct","n/a") for f in STRUCTURED)
def edge_score(r,i):
    s=compare_fields(r,i)
    # Only tie-break using reference explicit fields; never pretend to verify a location.
    return (sum(s[f]=="correct" for f in STRUCTURED),sum(s[f]=="correct" for f in ("数量","上偏差","下偏差","参考属性","基本尺寸属性","配合公差带")))
def hungarian_max(weights):
    # Rectangular assignment, rows <= cols. Costs and potentials are exact integers.
    n=len(weights);m=len(weights[0]) if n else 0
    if not n:return []
    if n>m:raise ValueError("assignment needs dummy columns")
    top=max(max(r) for r in weights);u=[0]*(n+1);v=[0]*(m+1);p=[0]*(m+1);way=[0]*(m+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;minv=[10**30]*(m+1);used=[False]*(m+1)
        while True:
            used[j0]=True;i0=p[j0];delta=10**30;j1=0
            for j in range(1,m+1):
                if not used[j]:
                    cur=top-weights[i0-1][j-1]-u[i0]-v[j]
                    if cur<minv[j]:minv[j]=cur;way[j]=j0
                    if minv[j]<delta:delta=minv[j];j1=j
            for j in range(m+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minv[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    return [(p[j]-1,j-1) for j in range(1,m+1) if p[j]]
def associate(refs,items):
    pairs={}; used=set()
    # 1. Match real original identifier; incorrect fields are kept as incorrect, not hidden by a value-only rematch.
    for ri,r in enumerate(refs):
        if r.get("编号属性")!="原图编号":continue
        cand=[j for j,i in enumerate(items) if j not in used and actual_number(i)==sn(r["序号"])]
        if cand:
            j=max(cand,key=lambda j:(content_ok(r,items[j]),edge_score(r,items[j]),-j))
            pairs[ri]=(j,"原编号一致" if len(cand)==1 else "原编号重复待核验");used.add(j)
    # 2. Maximum-cardinality, maximum-weight assignment (Hungarian; stdlib).
    # A plain greedy augmenting path may swap an H12 diameter with the bare diameter.
    rr=[ri for ri in range(len(refs)) if ri not in pairs]
    ii=[j for j in range(len(items)) if j not in used]
    edges={ri:[j for j in ii if content_ok(refs[ri],items[j])] for ri in rr}
    if rr and ii:
        matrix=[]
        for ri in rr:
            row=[]
            for j in ii:
                if j in edges[ri]:
                    st=compare_fields(refs[ri],items[j]); sc=edge_score(refs[ri],items[j])
                    row.append(1000000+sc[0]*100+sc[1]*10-20*sum(v=="extra" for v in st.values()))
                else:row.append(0)
            matrix.append(row+[0]*len(rr))
        for a,b in hungarian_max(matrix):
            if b>=len(ii) or matrix[a][b]<=0:continue
            ri,j=rr[a],ii[b]
            ambiguous=len(edges[ri])>1 or sum(j in v for v in edges.values())>1
            pairs[ri]=(j,"同值多位置待核验" if ambiguous else "数值大类关联待定位");used.add(j)
    # 3. Uniquely matching value but wrong type: associate only as diagnostic possibility.
    e={ri:[j for j,i in enumerate(items) if j not in used and value_same(r,i)] for ri,r in enumerate(refs) if ri not in pairs}
    for ri,c in e.items():
        if len(c)==1 and sum(c[0] in a for a in e.values())==1:
            pairs[ri]=(c[0],"仅数值一致，疑似类型错检");used.add(c[0])
    return pairs,used
def counter():return {"correct":0,"wrong":0,"missing":0,"extra":0,"n/a":0}
def tally(sts):
    a={f:counter() for f in FIELDS}
    for s in sts:
        for f in FIELDS:a[f][s[f]]+=1
    return a
def ratio(a,b):return round(100*a/b,2) if b else None
def combine(zs):
    fields={f:counter() for f in FIELDS}
    for z in zs:
        for f in FIELDS:
            for a in fields[f]:fields[f][a]+=z["fields"][f][a]
    keys=("reference_count","output_count","associated","content_correct","structured_correct","unmatched_reference","unmatched_output","original_reference","original_content_correct","original_full_correct","ambiguous","scope_excluded_suspect")
    d={k:sum(z[k] for z in zs) for k in keys};d["fields"]=fields
    d["字段完整召回率"]=ratio(d["structured_correct"],d["reference_count"]);d["字段完整输出正确率"]=ratio(d["structured_correct"],d["output_count"])
    d["数值大类召回率"]=ratio(d["content_correct"],d["reference_count"]);d["数值大类输出正确率"]=ratio(d["content_correct"],d["output_count"])
    d["原号及内容召回率"]=ratio(d["original_content_correct"],d["original_reference"])
    d["关联但数值大类错误"]=d["associated"]-d["content_correct"]
    d["数值大类对但结构字段不全"]=d["content_correct"]-d["structured_correct"]
    return d
def load_reference(root):
    p=Path(root)/"batch_reference"/"reference.json"
    if not p.is_file():raise FileNotFoundError("缺少 batch_reference/reference.json，未生成准确率，识别及打包继续。")
    d=read(p);idx={}; byname={}
    for draw in d["drawings"]:
        for n in (draw["drawing"],draw["source_filename"],Path(draw["source_filename"]).stem):
            byname.setdefault(n.casefold(),set()).add(draw["drawing"])
        for pg in draw['pages']:idx[(draw['drawing'],int(pg['page']))]=pg
    if sum(len(v["items"]) for v in idx.values())!=d["statistics"]["included"]:raise ValueError("参考项数与参考清单不一致")
    return d,idx,byname,digest(p)
def resolve(source,byname):
    source=str(source or ""); name=Path(source.replace("\\","/")).name
    cand=byname.get(name.casefold(),set()) or byname.get(Path(name).stem.casefold(),set())
    return next(iter(cand)) if len(cand)==1 else None
def csvfile(path,rows,fields=None):
    rows=list(rows)
    if fields is None:fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def fstr(x):
    if isinstance(x,(set,tuple,list)):return json.dumps([str(y) if isinstance(y,Decimal) else y for y in sorted(x,key=str)],ensure_ascii=False,default=str)
    return "" if x is None else str(x)
def info_file(folder,name):
    p=folder/name
    try:return read(p) if p.is_file() else {}
    except (ValueError,OSError):return {}
def evaluate_page(base,meta,r,idx,byname):
    k=resolve(r.get("source"),byname); page=r.get("page")
    try:page=int(page)
    except (TypeError,ValueError):page=None
    p=idx.get((k,page));folder=base/"jobs"/str(r.get("job"))
    if not folder.is_dir():folder=base/str(r.get("job"))  # extracted feedback archive
    job={"图纸":k or r.get("source"),"页码":page,"任务":r.get("job"),"状态":r.get("status"),"参考项数":len(p["items"]) if p else None,"评测状态":""}
    if p is None:job["评测状态"]="未找到参考页";return job,None,[],[]
    if r.get("status") not in OK:job["评测状态"]="识别失败，不计正确率";return job,None,[],[]
    res=info_file(folder,"result.json"); req=info_file(folder,"request.json"); summ=info_file(folder,"summary.json")
    if not isinstance(res.get("items"),list) or any(not isinstance(i,dict) for i in res["items"]):job["评测状态"]="结果缺失/格式不支持";return job,None,[],[]
    actual=mode(summ.get("mode") or res.get("mode") or r.get("mode"))
    requested=mode(req.get("requested_mode") or summ.get("requested_mode") or meta.get("mode"))
    scope=req.get("scope") or summ.get("scope") or meta.get("scope")
    if scope and scope!="whole":job["评测状态"]="非整页范围，不按整页真值计分";return job,None,[],[]
    if req.get("include_reference",meta.get("include_reference",True)) is False:
        job["评测状态"]="本批关闭参考尺寸，不按完整真值计分";return job,None,[],[]
    reliable=bool(actual and requested and actual==requested and scope=="whole" and (actual!="local" or not (res.get("api_tokens") or summ.get("api_tokens"))))
    source_hash=req.get("source_sha256") or res.get("original_source_sha256") or summ.get("source_sha256")
    hash_values={str(x) for x in (req.get("source_sha256"),res.get("original_source_sha256"),summ.get("source_sha256")) if x}
    if len(hash_values)>1:source_hash=None
    refs=p["items"];items=res["items"]; pairs,used=associate(refs,items)
    details=[];extras=[];stats={"reference_count":len(refs),"output_count":len(items),"associated":len(pairs),"content_correct":0,"structured_correct":0,"unmatched_reference":len(refs)-len(pairs),"unmatched_output":len(items)-len(used),"original_reference":0,"original_content_correct":0,"original_full_correct":0,"ambiguous":0,"scope_excluded_suspect":0}
    fieldstates=[];types=collections.defaultdict(list)
    for j,ref in enumerate(refs):
        i=items[pairs[j][0]] if j in pairs else None; kind=pairs[j][1] if j in pairs else "未找到对应项"
        states=compare_fields(ref,i)
        ck=content_ok(ref,i)
        if states["原编号"]=="correct" and (not ck or kind!="原编号一致"):
            states["原编号"]="wrong"
        fieldstates.append(states)
        sk=bool(i and ck and structured_ok(states))
        org=ref.get("编号属性")=="原图编号"
        original_good=bool(org and states["原编号"]=="correct" and ck and kind=="原编号一致")
        stats["content_correct"]+=ck;stats["structured_correct"]+=sk
        stats["original_reference"]+=org;stats["original_content_correct"]+=original_good;stats["original_full_correct"]+=bool(original_good and sk)
        stats["ambiguous"]+=kind in ("同值多位置待核验","原编号重复待核验")
        pp=pred_obj(i) if i else {}; desc=i.get("description") or pp.get("description") if i else ""
        dt="未匹配" if not i else "文本一致（非语义验收）" if textnorm(desc)==textnorm(ref.get("描述")) else "工程含义待人工复核"
        row={"图纸":k,"页码":page,"参考编号":ref["序号"],"参考编号属性":ref.get("编号属性"),"输出编号":i.get("display_number") or i.get("number") if i else "", "输出原编号":i.get("source_number") if i else "", "输出ID":i.get("id") if i else "",
             "关联依据":kind,"诊断":"漏检/无法关联" if not i else "数值大类不一致" if not ck else "结构字段存在问题" if not sk else "结构字段匹配（位置待核验）",
             "参考类型":ref.get("类型"),"输出类型":pp.get("type"),"参考值":ref.get("值"),"输出值":pp.get("display_value") or pp.get("value"),"参考数量":ref.get("数量"),"输出数量":pp.get("quantity"),
             "参考上偏差":ref.get("上公差"),"输出上偏差":pp.get("upper_deviation"),"参考下偏差":ref.get("下公差"),"输出下偏差":pp.get("lower_deviation"),
             "参考描述":ref.get("描述"),"输出描述":desc,"描述核验":dt,"位置核验":"未匹配" if not i else "待人工/坐标真值核验","输出bbox":json.dumps(i.get("bbox_px"),ensure_ascii=False) if i else ""}
        rf=reference_fields(ref);pf=prediction_fields(i) if i else {}
        for f in FIELDS:
            row[f+"判定"]=states[f]
            if f not in ("类型","数值","数量","上偏差","下偏差","原编号"):
                row["参考"+f]=fstr(rf[f]);row["输出"+f]=fstr(pf.get(f))
        details.append(row);types[str(ref.get("类型"))].append((states,ck,sk,i is None))
    for j,i in enumerate(items):
        if j in used:continue
        # Reference exclusions can be numerically identical to legitimate dimensions: do not assert out-of-scope without verified position/ID.
        possible=[x for x in p.get("excluded",[]) if content_ok(x,i) or (x.get("编号属性")=="原图编号" and actual_number(i)==sn(x["序号"]))]
        stats["scope_excluded_suspect"]+=bool(possible)
        pp=pred_obj(i);extras.append({"图纸":k,"页码":page,"输出编号":i.get("display_number"),"输出原编号":i.get("source_number"),"输出ID":i.get("id"),"类型":pp.get("type"),"值":pp.get("display_value") or pp.get("value"),"数量":pp.get("quantity"),"描述":i.get("description") or pp.get("description"),"判定":"疑似人工排除项/变量" if possible else "未匹配输出（可能误检/重复/错值）","可能排除编号":";".join(x["序号"] for x in possible)})
    stats["fields"]=tally(fieldstates)
    stats["types"]={t:{"reference":len(v),"content_correct":sum(x[1] for x in v),"structured_correct":sum(x[2] for x in v),"unmatched":sum(x[3] for x in v),"fields":tally(x[0] for x in v)} for t,v in types.items()}
    job.update({"评测状态":"完成" if reliable else "完成字段诊断；模式或范围未核实，不纳入模式对比","实际模式":actual or "未核实","声明模式":requested or "未核实","模式范围核实":reliable,"输出数":len(items)})
    record={"drawing":k,"page":page,"job":r.get("job"),"mode":actual,"mode_verified":reliable,"scope":scope,"source_sha256":source_hash,"status":r.get("status"),"batch_code_hashes":meta.get("code_hashes",{}),"stats":stats}
    return job,record,details,extras
def field_rows(z):
    out=[]
    for f,a in z["fields"].items():
        n=a["correct"]+a["wrong"]+a["missing"]
        out.append({"字段":f,"适用参考数":n,"正确":a["correct"],"错误":a["wrong"],"缺失":a["missing"],"额外字段":a["extra"],"不适用":a["n/a"],"参考召回正确率%":ratio(a["correct"],n),"已提取字段正确率%":ratio(a["correct"],a["correct"]+a["wrong"])})
    return out
def history_reports(base,current,refhash):
    # Current batch plus already evaluated sibling batches. Never re-run recognition or compare different source bytes.
    pool=[]
    for p in base.parent.glob("*/evaluation/page_records.json"):
        if p.parent.parent.resolve()==base.resolve():continue
        try:data=read(p)
        except (OSError,ValueError):continue
        if data.get("version")==VERSION and data.get("reference_sha256")==refhash:
            pool.append((p.parent.parent.name,data.get("records",[])))
    pool.append((base.name,current));pool.sort(key=lambda x:x[0])
    modes={m:{} for m in LABEL}
    for batch,rows in pool:
        for p in rows:
            if not (p.get("mode_verified") and p.get("source_sha256") and p.get("scope")=="whole" and p.get("status") in (OK-{"preview_partial"})):continue
            m=p["mode"]
            if m not in modes:continue
            key=(p["drawing"],p["page"],p["source_sha256"])
            modes[m][key]=(batch,p["stats"])
    # Restrict to pages in current run, so historical unrelated images don't bias a subset run.
    focus={(p["drawing"],p["page"],p["source_sha256"]) for p in current if p.get("source_sha256")}
    pair=set(modes["local"])&set(modes["llm"])&focus
    trip=pair&set(modes["hybrid"])
    by={}
    for m in LABEL:
        common=pair if m!="hybrid" else trip
        by[m]=combine([modes[m][key][1] for key in common])
    # Hybrid measured on exact same triple subset, with local/LLM third-side subset also emitted.
    triple={m:combine([modes[m][key][1] for key in trip]) for m in LABEL}
    rows=[]
    for f in ("检出（数值及大类）","结构字段全正确")+FIELDS:
        def cell(m,sub):
            st=sub[m]
            if f=="检出（数值及大类）":return st["reference_count"],ratio(st["content_correct"],st["reference_count"])
            if f=="结构字段全正确":return st["reference_count"],ratio(st["structured_correct"],st["reference_count"])
            a=st["fields"][f];n=a["correct"]+a["wrong"]+a["missing"]
            return n,ratio(a["correct"],n)
        n,x=cell("local",by);n2,y=cell("llm",by);nh,h=cell("hybrid",triple);_,xl=cell("local",triple);_,yl=cell("llm",triple)
        if not pair:recommend="缺少同图纯本地+纯大模型实测，不给优先级"
        elif n!=n2 or n<20:recommend="样本不足/适用字段不同，不决定优先级"
        elif x is None or y is None or abs(x-y)<3:recommend="差异小/证据不足：保留双源校验"
        elif x>y:recommend="候选优先：纯本地；冲突需独立证据复核"
        else:recommend="候选优先：纯大模型；冲突需独立证据复核"
        if f=="检出（数值及大类）" and pair and x is not None and y is not None and abs(x-y)>=3:
            # Higher recall does not justify adding unverified false positives.
            lp=by["local"]["数值大类输出正确率"];mp=by["llm"]["数值大类输出正确率"]
            if lp is None or mp is None or (x>y and lp<mp-3) or (y>x and mp<lp-3):recommend="召回与输出正确率存在权衡，不自动定优先级"
        rows.append({"字段":f,"同图双模式页数":len(pair),"同图三模式页数":len(trip),"本地适用数":n,"本地正确率%":x,"大模型适用数":n2,"大模型正确率%":y,"三模式共同适用数":nh,"三模式共同本地%":xl,"三模式共同大模型%":yl,"三模式共同混合%":h,"建议":recommend})
    evidence=[{"图纸":k[0],"页码":k[1],"源文件SHA256":k[2],"纯本地批次":modes["local"][k][0],"纯大模型批次":modes["llm"][k][0],"混合批次":modes["hybrid"][k][0] if k in trip else ""} for k in sorted(pair)]
    comparison=[]
    for group,common,agg,ms in (("双模式共同页",pair,by,("local","llm")),("三模式共同页",trip,triple,tuple(LABEL))):
        for m in ms:
            z=agg[m]
            comparison.append({"共同样本":group,"模式":LABEL[m],"页数":len(common),"参考数":z["reference_count"],"输出数":z["output_count"],"数值大类正确":z["content_correct"],"结构字段正确":z["structured_correct"],"数值大类召回率%":z["数值大类召回率"],"数值大类输出正确率%":z["数值大类输出正确率"],"结构字段召回率%":z["字段完整召回率"],"结构字段输出正确率%":z["字段完整输出正确率"],"未关联参考":z["unmatched_reference"],"未匹配输出":z["unmatched_output"]})
    type_priority=[]
    if pair:
        ts=sorted({t for k in pair for t in modes["local"][k][1]["types"]})
        for t in ts:
            for f in FIELDS:
                def calc(m,common):
                    a=counter()
                    for k in common:
                        z=modes[m][k][1]["types"].get(t,{}).get("fields",{}).get(f,{})
                        for key in a:a[key]+=z.get(key,0)
                    n=a["correct"]+a["wrong"]+a["missing"]
                    return n,ratio(a["correct"],n)
                n,a=calc("local",pair);n2,b=calc("llm",pair);nh,h=calc("hybrid",trip)
                if not (n or n2):continue
                if n!=n2 or n<20 or a is None or b is None:rec="样本不足，不确定"
                elif abs(a-b)<3:rec="双源校验"
                else:rec="候选优先纯本地" if a>b else "候选优先纯大模型"
                type_priority.append({"尺寸类别":t,"字段":f,"共同本地适用数":n,"共同本地正确率%":a,"共同大模型适用数":n2,"共同大模型正确率%":b,"三模式共同混合数":nh,"三模式共同混合%":h,"建议":rec})
    return rows,{"paired_pages":len(pair),"triplet_pages":len(trip),"available_pages":{m:len(set(v)&focus) for m,v in modes.items()},"reference_sha256":refhash},evidence,comparison,type_priority
def render_report(path,summary,bydraw,fields,priorities,cats):
    def esc(v):return html.escape("—" if v is None else str(v))
    def table(xs):
        if not xs:return "<p>无数据</p>"
        ks=list(xs[0]);return "<table><thead><tr>"+"".join("<th>"+esc(k)+"</th>" for k in ks)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+esc(x.get(k))+"</td>" for k in ks)+"</tr>" for x in xs)+"</tbody></table>"
    links=" · ".join('<a href="'+n+'">'+label+"</a>" for n,label in (("by_page.csv","逐页"),("by_drawing.csv","逐图"),("by_item.csv","逐序号"),("by_field.csv","字段"),("by_type.csv","尺寸类别"),("by_type_field.csv","类别×字段"),("unmatched_output.csv","未匹配输出"),("mode_priority.csv","融合优先级"),("mode_metrics.csv","模式总体对比"),("mode_priority_by_type.csv","类别×融合优先级"),("mode_evidence.csv","共同样本依据"),("metrics.json","完整指标")))
    s=summary["aggregate"]; lines=[f"评测参考：{summary['reference_version']}（已修订 {summary['reference_total']} 项）",f"批次选中 {summary['selected_pages']} 页；可评测 {summary['evaluated_pages']} 页；本次适用参考 {s['reference_count']} 项",f"数值及尺寸大类：{s['content_correct']}/{s['reference_count']}（{esc(s['数值大类召回率'])}%）",f"结构字段完整：{s['structured_correct']}/{s['reference_count']}（{esc(s['字段完整召回率'])}%）；输出分母 {s['output_count']}，正确率 {esc(s['字段完整输出正确率'])}%",f"原编号+数值大类：{s['original_content_correct']}/{s['original_reference']}；原编号及所有结构字段完整：{s['original_full_correct']}",f"未关联参考 {s['unmatched_reference']}；未匹配输出 {s['unmatched_output']}（待排查漏检、误检、重复及错值），同值多位置/原号重复待核验 {s['ambiguous']}"]
    body="<h1>批测准确率与融合优先级</h1><p>"+links+"</p><ul>"+"".join("<li>"+esc(t)+"</li>" for t in lines)+"</ul><p>注意：字段匹配不等于气泡位置或完整工程语义正确。未核验位置、同值目标、描述须人工复核；字段准确率分母为该字段有明确参考值的项目，额外字段单列。无参考、失败页不计算准确率。</p><h2>按图纸</h2>"+table(bydraw)+"<h2>按字段</h2>"+table(fields)+"<h2>按尺寸类别</h2>"+table(cats)+"<h2>三模式同图比较与建议</h2><p>只比较实际模式经核实、相同图纸SHA256、相同参考版本、整页完整结果。双模式至少20个适用字段且差距≥3个百分点，才给候选建议。建议不修改识别算法。</p>"+table(priorities)
    Path(path).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CAD评测报告</title><style>body{font:15px/1.6 "Microsoft YaHei",Arial,sans-serif;background:#f4f6f9;color:#243347;padding:24px}main{max-width:1500px;margin:auto;background:white;padding:24px}table{border-collapse:collapse;width:100%;margin-bottom:25px;font-size:13px}td,th{border:1px solid #dbe2ea;padding:7px;vertical-align:top;text-align:left}th{background:#edf2f8}a{color:#135ca3}</style><main>'+body+"</main></html>",encoding="utf-8")
def run(base,rows=None,root=None):
    base=Path(base);root=Path(root or Path(__file__).parent);meta=read(base/"batch_manifest.json")
    ref,idx,names,refhash=load_reference(root);rows=list(rows if rows is not None else meta.get("results",[]))
    out=base/"evaluation";out.mkdir(exist_ok=True)
    jobs=[];records=[];detail=[]; extra=[]
    seen=set()
    for r in rows:
        # A retry may have duplicates; don't count the same file/page twice.
        k=(str(r.get("source")),str(r.get("page")))
        if k in seen:
            jobs.append({"图纸":r.get("source"),"页码":r.get("page"),"任务":r.get("job"),"评测状态":"重复页，未重复计分"});continue
        seen.add(k)
        j,rec,ds,es=evaluate_page(base,meta,r,idx,names);jobs.append(j)
        if rec:
            records.append(rec);detail+=ds;extra+=es
            s=combine([rec["stats"]]);j.update({x:s[x] for x in ("associated","content_correct","structured_correct","unmatched_reference","unmatched_output","字段完整召回率","字段完整输出正确率","数值大类召回率","original_content_correct","original_reference")})
    agg=combine([p["stats"] for p in records]);bydraw=[]
    for k in dict.fromkeys(j["图纸"] for j in jobs):
        rr=[r for r in records if r["drawing"]==k];jj=[j for j in jobs if j["图纸"]==k]
        s=combine([r["stats"] for r in rr])
        byd={"图纸":k,"选中页":len(jj),"已评测页":len(rr),"参考数(已评页)":s["reference_count"],"输出数":s["output_count"],"数值大类正确":s["content_correct"],"结构字段正确":s["structured_correct"],"未关联参考":s["unmatched_reference"],"未匹配输出":s["unmatched_output"],"数值大类召回率%":s["数值大类召回率"],"结构字段召回率%":s["字段完整召回率"],"结构字段输出正确率%":s["字段完整输出正确率"],"原号及内容正确":s["original_content_correct"],"原号参考数":s["original_reference"],"字段完整原号":s["original_full_correct"]}
        bydraw.append(byd)
    cats=[]; typefields=[]
    for t in sorted({t for p in records for t in p["stats"]["types"]}):
        a=[p["stats"]["types"][t] for p in records if t in p["stats"]["types"]]
        n=sum(x["reference"] for x in a);c=sum(x["content_correct"] for x in a);s=sum(x["structured_correct"] for x in a)
        cats.append({"尺寸类别":t,"参考数":n,"数值大类正确":c,"结构字段正确":s,"未关联":sum(x["unmatched"] for x in a),"完整召回率%":ratio(s,n)})
        tf={f:counter() for f in FIELDS}
        for item in a:
            for f in FIELDS:
                for key in tf[f]:tf[f][key]+=item["fields"][f][key]
        typefields += [dict(尺寸类别=t,**row) for row in field_rows({"fields":tf})]
    fields=field_rows(agg);priorities,cov,evidence,comparison,type_priority=history_reports(base,records,refhash)
    summary={"evaluation_version":VERSION,"reference_version":ref["version"],"reference_sha256":refhash,"reference_total":ref["statistics"]["included"],"selected_pages":len(rows),"evaluated_pages":len(records),"aggregate":agg,"mode_coverage":cov,"notes":["参考答案不进入识别流程","仅字段自动匹配，不等于位置或描述通过","纯本地实际模式与声明必须一致；不主动调用模型"]}
    csvfile(out/"by_page.csv",jobs);csvfile(out/"by_drawing.csv",bydraw);csvfile(out/"by_field.csv",fields);csvfile(out/"by_item.csv",detail,fields=list(dict.fromkeys(k for d in detail for k in d)) or ["图纸","页码","参考编号","诊断"]);csvfile(out/"unmatched_output.csv",extra,fields=list(dict.fromkeys(k for d in extra for k in d)) or ["图纸","页码","输出编号","判定"]);csvfile(out/"by_type.csv",cats,fields=list(dict.fromkeys(k for d in cats for k in d)) or ["尺寸类别","参考数"]);csvfile(out/"by_type_field.csv",typefields,fields=list(dict.fromkeys(k for d in typefields for k in d)) or ["尺寸类别","字段"]);csvfile(out/"mode_priority_by_type.csv",type_priority,fields=list(dict.fromkeys(k for d in type_priority for k in d)) or ["尺寸类别","字段","建议"]);csvfile(out/"mode_priority.csv",priorities);csvfile(out/"mode_metrics.csv",comparison);csvfile(out/"mode_evidence.csv",evidence,fields=["图纸","页码","源文件SHA256","纯本地批次","纯大模型批次","混合批次"])
    write(out/"metrics.json",summary);write(out/"page_records.json",{"version":VERSION,"reference_sha256":refhash,"records":records})
    render_report(out/"index.html",summary,bydraw,fields,priorities,cats)
    print("自动参考评测：",out/"index.html", "参考",agg["reference_count"],"完整字段",agg["structured_correct"],flush=True)
    return summary
def link_overview(base):
    base=Path(base);p=base/"index.html"
    if not p.is_file() or not (base/"evaluation/index.html").is_file():return
    s=p.read_text(encoding="utf-8")
    if 'href="evaluation/index.html"' not in s:
        link='<p><a href="evaluation/index.html">打开自动参考答案评测（逐图/字段/融合建议）</a></p>'
        s=s.replace("</main>",link+"</main>",1) if "</main>" in s else s+link
        p.write_text(s,encoding="utf-8")
def attach(base):
    # Atomic update: never corrupt an existing successful pack if evaluation packaging fails.
    base=Path(base);out=base/"evaluation"
    if not out.is_dir():return
    files=[f for f in out.iterdir() if f.is_file() and f.suffix.lower() in (".csv",".json",".html",".log",".txt")]
    for name in ("batch_feedback.zip","batch_share.zip"):
        p=base/name
        if not p.is_file():
            print("评测提示：未生成",name,"；检查原打包日志。",flush=True);continue
        fd,tmp=tempfile.mkstemp(dir=base,prefix=".eval-pack-",suffix=".zip");os.close(fd)
        try:
            # Normal fresh packaging path: copy then append. Repack only if old eval entries already exist.
            with zipfile.ZipFile(p) as src:has_old=any(n.startswith("evaluation/") for n in src.namelist())
            if not has_old:
                shutil.copyfile(p,tmp)
            else:
                with zipfile.ZipFile(p) as src,zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as dst:
                    for member in src.infolist():
                        if not member.filename.startswith("evaluation/"):
                            # Stream, rather than loading large image entries.
                            with src.open(member) as a,dst.open(member,"w") as b:shutil.copyfileobj(a,b,1024*1024)
            with zipfile.ZipFile(tmp,"a",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
                for f in files:z.write(f,"evaluation/"+f.name)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None:raise IOError("评测包CRC失败")
            os.replace(tmp,p);print("已附加评测报告：",p,flush=True)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("batch");p.add_argument("--root",default=str(Path(__file__).parent));p.add_argument("--attach",action="store_true")
    a=p.parse_args();run(a.batch,root=a.root)
    if a.attach:attach(a.batch)
if __name__=="__main__":main()
