# -*- coding: utf-8 -*-
"""Inspect the real OCR/OpenCV/assembly/filter/fusion/final evidence.
No recognition and no model API calls. Rebuild old reports from saved JSON.
"""
import argparse, csv, html, json, math, re
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def first(root,pattern):
    p=sorted(root.glob(pattern))
    return read(p[0]) if len(p)==1 else {}
def txt(v):
    return ' / '.join(map(str,v)) if isinstance(v,list) else str(v or '')
def box(r):
    b=r.get('bbox_px')
    if isinstance(b,(list,tuple)) and len(b)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in b) and b[2]>b[0] and b[3]>b[1]:return list(b)
def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
def generate(root,*,final=None,manifest=None,crops=False):
    root=Path(root);dest=root/'debug';dest.mkdir(exist_ok=True)
    m=manifest or first(root,'summary.json')
    o=first(root,'ocr/*/ocr_result.json');g=first(root,'geometry/*/geometry_result.json');pdf=first(root,'pdf/text_layer.json')
    f=first(root,'fusion/result.json');v=first(root,'validate/*/result.json');number=first(root,'number/result.json')
    final=final or first(root,'final/*/result.json')
    size=final.get('image_size_px') or o.get('image_size_px') or m.get('image_size_px')
    if not size or not (root/'page.png').is_file():raise ValueError('缺少原页图像或坐标尺寸，无法制作中间报告')
    W,H=map(int,size);stages=[]
    def stage(name,desc):
        s={'name':name,'description':desc,'rows':[]};stages.append(s);return s
    def add(s,r,label,status,color,reason='',ident=None,b=None):
        b=b or box(r)
        if not b:return
        b=[max(0,min(W if i%2==0 else H,float(x))) for i,x in enumerate(b)]
        if b[2]<=b[0] or b[3]<=b[1]:return
        s['rows'].append(dict(id=txt(ident if ident is not None else r.get('id',r.get('line_id',r.get('group_id',r.get('candidate_id',''))))),text=txt(label),status=txt(status),reason=txt(reason),box=b,color=color))
    scope=o.get('ocr_scope') or {}
    scope_note=(' 选区带上下文裁剪OCR：原图框 '+str(scope.get('bbox_px'))+'，输入面积占比 '+str(round(scope.get('area_fraction',0)*100,2))+'%；定位已还原到原页。' if scope else '')
    s=stage('01 OCR文字检测','蓝：常规OCR文本；橙：低置信度/待复核；灰：有坐标的拒绝文本。这是各OCR轮次合并后的文字结果，不等于尺寸；单轮统计另见 ocr_passes.csv。'+scope_note)
    for r in o.get('lines',[]):add(s,r,r.get('text'),f"置信度 {r.get('confidence','—')}",'#d97706' if r.get('needs_review') else '#2563eb',txt(r.get('ocr_pass'))+' | 其他读数: '+txt([x.get('text') for x in r.get('ocr_alternatives',[]) if isinstance(x,dict)]))
    for r in o.get('rejected',[]):add(s,r,r.get('text'),'拒绝','#64748b',r.get('reason'))
    s=stage('02 PDF文字层','紫：PDF原生文字。没有文字层的扫描图此阶段为空，不表示失败。')
    for r in pdf.get('lines',[]):add(s,r,r.get('text'),'原生PDF','#7c3aed',f"方向 {r.get('direction')}")
    s=stage('03 OpenCV几何检测','蓝绿：气泡候选；紫：几何公差框候选及分格。OpenCV检测图形位置，不是OCR字符识别；候选可能是误检。')
    for k,c in [('markers','#0891b2'),('frames','#9333ea')]:
        for r in g.get(k,[]):
            add(s,r,r.get('kind'),'候选图形',c,'原图编号 '+txt(r.get('original_number')))
            for j,b in enumerate(r.get('cell_bboxes_px',[])):add(s,r,'公差框分格','分格',c,ident=f"{r.get('candidate_id')} / {j+1}",b=b)
    s=stage('04 文字拼接','蓝：原始文字片段按空间及语法拼接后的标注；橙：仍待复核。')
    for src in ('ocr','pdf'):
        a=first(root,f'assembly/{src}/result.json')
        for r in a.get('groups',[]):add(s,r,r.get('assembled_text'),src+' / '+txt(r.get('kind')),'#d97706' if r.get('status')=='review' else '#2563eb',r.get('review_reasons'),f"{src}:{r.get('group_id')}")
    s=stage('05 区域过滤','绿：候选；红：明确排除；灰/橙：保留证据或待复核。逐项展示实际 routing 和 region_reason。')
    for src in ('ocr','pdf'):
        a=first(root,f'region/{src}/result.json')
        for r in a.get('groups',[]):
            route=txt(r.get('routing'));col='#16a34a' if route=='candidate' else '#dc2626' if route in ('exclude','excluded','ignore','ignored','metadata') else '#d97706'
            add(s,r,r.get('assembled_text'),route+' / '+txt(r.get('region_type')),col,r.get('region_reason'),f"{src}:{r.get('group_id')}")
    s=stage('06 多源融合','绿：一致；蓝：单源；橙：冲突；红：融合排除。点击可看OCR/PDF实际文本及关联几何ID。')
    for r in f.get('text_groups',[]):
        st=txt(r.get('status'));c='#16a34a' if st=='agree' else '#d97706' if 'conflict' in st else '#2563eb'
        add(s,r,r.get('agreed_text') or r.get('ocr_text') or r.get('pdf_text'),st,c,'OCR: '+txt(r.get('ocr_text'))+' | PDF: '+txt(r.get('pdf_text'))+' | 关联几何: '+txt(r.get('geometry_ids')))
    for r in f.get('excluded_evidence',[]):
        q=r.get('group') or r.get('evidence') or r
        add(s,q,q.get('assembled_text') or q.get('text'),'排除','#dc2626',r.get('reason') or q.get('region_reason'),r.get('id'))
    s=stage('07 原编号关联','蓝：原图编号候选；绿：关联成功；红：未建立关联或冲突。列出实际候选ID与关联文本，方便核查错号。')
    groups={r.get('id'):r for r in f.get('text_groups',[])}
    for r in number.get('original_links',[]):
        ok=r.get('status')=='proposed_link';col='#16a34a' if ok else '#dc2626'
        info='候选: '+txt([str(x.get('id'))+':'+str(x.get('score')) for x in r.get('candidates',[])])+' | '+txt(r.get('review_reasons'))
        add(s,r,'原编号 '+txt(r.get('number')),txt(r.get('status'))+' / '+txt(r.get('number_status')),col,info)
        q=groups.get(r.get('dimension_id'))
        if q:add(s,q,r.get('dimension_text'),'关联尺寸','#2563eb','编号 '+txt(r.get('number')),r.get('dimension_id'))
    # Final local bubble evidence is separate from the initial association.
    latest=first(root,'number/final_finish.json')
    linked={str(q.get('number')):q for q in latest.get('inherited',[])}
    for r in latest.get('marker_reads',[]):
        n=txt(r.get('number'));q=linked.get(n)
        add(s,r,'局部原号 '+(n or '未读出'),'H003补充关联' if q else 'H003候选','#16a34a' if q else '#d97706',txt(r.get('method'))+' | '+txt(q.get('id') if q else '未新增关联'))
    for r in final.get('items',[]):
        if r.get('id') in latest.get('released',[]):add(s,r,'允许新增气泡','H003独立定位框','#2563eb','附近无候选原号轮廓，仍待位置核验')
        if r.get('id') in latest.get('released_h004',[]):add(s,r,'独立标注追加气泡','H004独立定位框','#2563eb',txt((r.get('evidence') or {}).get('number_finish_h004',{}).get('rule')))
    for r in final.get('items',[]):
        e=(r.get('evidence') or {}).get('number_variable_h009')
        if not e:continue
        add(s,r,'原编号 '+txt(e.get('original_number'))+' 保留给纯变量','已隔离错误关联','#9333ea',txt(e.get('variable_text')),b=e.get('original_marker_bbox_px'))
        add(s,r,txt(e.get('variable_text')),'纯变量不输出','#64748b','真实符号和字母同一基线',b=e.get('variable_bbox_px'))
        add(s,r,'数值参考尺寸独立补号 '+txt(r.get('display_number')),'最终关联','#16a34a',r.get('description'))
    s=stage('08 工程校验','绿：通过语法校验的候选；橙：需复核；红：校验排除/错误。有坐标的其他证据单独显示。')
    for r in v.get('items',[]):
        p=r.get('parsed') or {};add(s,r,txt(p.get('type'))+' '+txt(p.get('value')),r.get('status'),'#dc2626' if r.get('errors') or r.get('status')=='excluded' else '#d97706' if r.get('status')=='review' else '#16a34a',r.get('errors') or r.get('reasons') or p.get('review_reasons'))
    for r in v.get('other_evidence',[]):
        q=r.get('evidence') or {};add(s,q,q.get('ocr_text') or q.get('pdf_text') or (q.get('group') or {}).get('assembled_text'),'非尺寸/未建立语义','#64748b',r.get('reason'))
    s=stage('09 最终输出','绿：最终尺寸；橙：仍有复核提示。最终内容不等于人工验收。本层为最终结果，不是OCR框。')
    rows=final.get('items',[]);ids={str(r.get('id')) for r in rows}
    for r in rows:
        p=r.get('parsed') or {};add(s,r,txt(r.get('display_number'))+' · '+txt(p.get('type'))+' '+txt(p.get('value')),r.get('review_state'),'#d97706' if r.get('needs_human_review') else '#16a34a',r.get('description'))
    s=stage('10 前后差异定位','紫：校验后新加入/重新分组；红：校验候选最终未保留。仅按ID与框重叠关系定位，不等同于已确认漏检、误检。')
    initial=v.get('items',[]);oldids={str(r.get('id')) for r in initial};ib=[box(r) for r in initial if box(r)];fb=[box(r) for r in rows if box(r)]
    for r in rows:
        b=box(r)
        if b and str(r.get('id')) not in oldids and not any(overlap(b,q)>.50 for q in ib):add(s,r,r.get('description'),'后处理新增/重组','#7c3aed',r.get('reasons'))
    for r in initial:
        b=box(r)
        if b and str(r.get('id')) not in ids and not any(overlap(b,q)>.50 for q in fb):add(s,r,r.get('raw_texts'),'未进入最终表','#dc2626',r.get('reasons'))
    # Local future-model routing evidence. Avoid treating all yellow rows
    # as uncertain: use actual fusion conflicts, unresolved symbols and low scores.
    s=stage('11 局部复核候选','红橙：存在明确冲突、缺字段、低置信度或未识别符号的候选。灰：描述语义仍不明确，低优先级，不代表检测错误。仅生成坐标；可选导出每页最多12张小图，不调用大模型。')
    plan=[]
    try:
        from semantic_finish import GENERIC
    except ImportError:GENERIC=None
    for r in rows:
        p=r.get('parsed') or {};b=box(r)
        if not b:continue
        reasons=[]
        if r.get('bbox_scope')=='unresolved_original_number' or r.get('number_kind')=='pending':reasons.append('编号或气泡定位待复核')
        if p.get('value') is None or '待确认' in txt(p.get('type')):reasons.append('数值/类型未确定')
        if bool(r.get('errors')):reasons.append('工程校验错误')
        if any('conflict' in txt(q.get('status')) and box(q) and overlap(b,box(q))>.55 for q in f.get('text_groups',[])):reasons.append('PDF/OCR冲突')
        scores=[float(q['confidence']) for q in o.get('lines',[]) if isinstance(q.get('confidence'),(int,float)) and box(q) and overlap(b,box(q))>.65]
        if scores and max(scores)<.80:reasons.append('相交OCR文本置信度低')
        priority='结构化字段复核' if reasons else '语义描述复核'
        if not reasons:
            if GENERIC is None or not GENERIC.match(r.get('description') or ''):continue
            reasons=['描述尚未明确被测对象/定位关系；仅语义候选，不表示检测错误']
        pad=max(12,round((.9 if priority=='结构化字段复核' else 3.0)*min(b[2]-b[0],b[3]-b[1])))
        crop=[max(0,int(b[0]-pad)),max(0,int(b[1]-pad)),min(W,math.ceil(b[2]+pad)),min(H,math.ceil(b[3]+pad))]
        add(s,r,r.get('description'),priority,'#d97706' if priority=='结构化字段复核' else '#64748b',reasons,b=crop)
        plan.append({'id':r.get('id'),'priority':priority,'crop_box_px':crop,'reasons':reasons,'parsed':p,'description':r.get('description')})
    plan.sort(key=lambda r:0 if r['priority']=='结构化字段复核' else 1)
    if crops and plan:
        from PIL import Image
        (dest/'crops').mkdir(exist_ok=True)
        with Image.open(root/'page.png') as im:
            for i,r in enumerate(plan[:12],1):
                name=f'crops/{i:03d}.png';im.crop(tuple(r['crop_box_px'])).save(dest/name);r['image']=name
    ai=first(root,'hybrid_assist.json')
    if ai:
        s=stage('12 大模型实际辅助','仅实际触发的局部复核；绿色为描述已采用，橙色为已请求但未采用，灰色为未请求。结构化字段仍由本地证据决定。标题/工序词仅为背景，不是检测项。')
        for t in (ai.get('title_context') or {}).get('evidence',[]):
            b=t.get('bbox_px')
            if isinstance(b,list) and len(b)==4:
                add(s,{'id':'title_context'},' / '.join(t.get('terms',[])),'标题背景（不检测）','#64748b','仅辅助词汇，不是测量对象证据',b=b)
        calls={i:c for c in ai.get('calls',[]) for i in c.get('ids',[])}
        deferred={x['id']:x['reason'] for x in ai.get('deferred',[])}
        proposals={x['id']:x for x in ai.get('proposals',[])}
        accepted_details={x['id']:x for x in ai.get('accepted_details',[])}
        drafts={x['id']:x for x in ai.get('description_drafts',[])}
        for t in ai.get('plan',[]):
            ident=t['id'];c=calls.get(ident);accepted=c and ident in c.get('accepted',[])
            q=accepted_details.get(ident) or proposals.get(ident) or {}
            status=('补漏采纳（未人工验收）' if q.get('acceptance_method')=='missing_local_ocr_and_geometry' else '视觉辅助采纳（未人工核验）' if q.get('acceptance_method')=='vision_assisted' else '已采纳') if accepted else ('已请求未采纳' if c.get('status')=='returned' else '请求失败') if c else '未请求'
            why=txt(t.get('reasons'))+' | '+txt(t.get('route_kind'))+' | 锁定字段：'+txt(t.get('locked_fields'))+' | 复核字段：'+txt(t.get('review_fields'))
            target=next((x for x in (c or {}).get('targets',[]) if x.get('id')==ident),{})
            geom={k:target[k] for k in ('local_arrow_tips','local_contour_candidates','linked_arc','anchor_candidates','geometry_candidates') if target.get(k)}
            if geom:why+=' | 实际发送的几何候选（裁图像素）：'+txt(geom)
            if ident in drafts:
                status='描述候选待核验（未采用）';why+=' | 建议描述：'+txt(drafts[ident].get('suggestion'))
            if not c:why+=' | '+deferred.get(ident,'未进入实际请求：预算、裁图或未配置等')
            if c:why+=' | 本次请求总Token（非单项）: '+str(c.get('total_tokens'))+' | '+txt(c.get('status'))
            for k,label in [('readback','复读'),('feature','对象'),('evidence','图像证据'),('proposal','建议'),('not_applied_reason','未采纳原因'),('before','修改前'),('after','修改后'),('acceptance_method','采纳方式'),('vision_witness','视觉关联证据')]:
                if q.get(k):why+=' | '+label+': '+txt(q[k])
            add(s,t,q.get('after') or t.get('description') or t.get('raw'),status,'#16a34a' if accepted else '#d97706' if c else '#64748b',why)
            for point in (q.get('points_px') or drafts.get(ident,{}).get('points_px') or []):
                x,y=point;rad=max(5,min(18,min(W,H)*.003))
                add(s,t,'视觉轮廓证据点','模型语义预览，待人工核验','#2563eb','点位与原图像素关联检查通过',b=[x-rad,y-rad,x+rad,y+rad])
    # H007 visual evidence: mark real PDF arrow endpoints and datum boxes.
    s=stage('13 尺寸端点语义','绿色为已补充描述的原标注（含已识别形位公差类型的固有被测对象）；蓝色为真实尺寸箭头端点；紫色为基准字母框；青色为轮廓转折点。端点小框是坐标示意，不是OCR文字框。')
    from math import isfinite
    def mark_point(r,point,label,color):
        if not isinstance(point,(list,tuple)) or len(point)!=2 or not all(isinstance(v,(int,float)) and isfinite(v) for v in point):return
        x,y=point;rad=max(5,min(18,min(W,H)*.003))
        add(s,r,label,'PDF矢量证据',color,'坐标：'+txt(point),b=[x-rad,y-rad,x+rad,y+rad])
    for r in rows:
        intrinsic=(r.get('evidence') or {}).get('description_intrinsic_h010')
        if intrinsic:add(s,r,r.get('description'),'形位公差对象语义','#16a34a','修改前：'+txt(intrinsic.get('previous'))+' | '+txt(intrinsic.get('rule')))
        h14=(r.get('evidence') or {}).get('description_relation_h014') or (r.get('evidence') or {}).get('description_local_circle_h014')
        if h14:
            add(s,r,r.get('description'),'H014独立关系补充','#16a34a','修改前：'+txt(h14.get('previous'))+' | '+txt(h14.get('rule') or h14.get('visual_evidence')))
            for point in h14.get('shared_tips_px',[]) or (h14.get('local_proof') or {}).get('centers_px',[]):mark_point(r,point,'H014共享界线或圆中心','#2563eb')
            for key in ('tip_px','center_px'):
                if h14.get(key):mark_point(r,h14[key],key,'#2563eb')
        h17=(r.get('evidence') or {}).get('description_angular_h017')
        if h17:
            add(s,r,r.get('description'),'H017圆心角几何增强','#16a34a',txt(h17.get('rule')))
            for pt in h17.get('arrow_tips_px',[]):mark_point(r,pt,'真实尺寸箭头','#2563eb')
            for pt in h17.get('object_centers_px',[]):mark_point(r,pt,'真实圆形要素中心','#0891b2')
            mark_point(r,h17.get('center_px'),'共同圆心','#7c3aed')
        h15=(r.get('evidence') or {}).get('description_vector_h015')
        if h15:
            add(s,r,r.get('description'),'H015矢量对象与边界关系','#16a34a','修改前：'+txt(h15.get('previous'))+' | '+txt(h15.get('rule')))
            for point in h15.get('arrow_tips_px',[]):mark_point(r,point,'H015实际尺寸箭头','#2563eb')
            for key in ('tip_px','center_px','leader_point_px'):
                if h15.get(key):mark_point(r,h15[key],'H015 '+key,'#2563eb')
            for rr in h15.get('contours_px',[]):
                for point in rr:mark_point(r,point,'H015实体轮廓','#0891b2')
        e=(r.get('evidence') or {}).get('description_h007')
        if not e:continue
        add(s,r,r.get('description'),'本地语义补充','#16a34a','修改前：'+txt(e.get('previous'))+' | '+txt(e.get('rule')))
        for j,point in enumerate(e.get('arrow_tips_px',[])):
            mark_point(r,point,'尺寸箭头端点 '+str(j+1),'#2563eb')
        for j,b in enumerate(e.get('datum_box_px',[])):
            if isinstance(b,list) and len(b)==4:
                add(s,r,'基准 '+txt(e['datum_labels'][j]),'真实字母框','#9333ea',e.get('rule'),b=b)
        for j,pts in enumerate(e.get('contour_turns_px',[])):
            for point in pts[:4]:mark_point(r,point,'轮廓转折边 '+str(j+1),'#0891b2')
    write_model_review(dest,ai)
    with (dest/'ocr_passes.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        keys=['pass_id','valid','rejected','added','matched','replaced','conflicts']
        writer=csv.DictWriter(fp,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(o.get('pass_stats',[]))
    payload={'source':m.get('source',''),'page':m.get('page',1),'image_size_px':[W,H],'stages':stages,'timing':m.get('steps',[]),'description_profile':m.get('description_profile',{}),'ocr_cache':m.get('ocr_cache',{}),'crop_plan':plan,'hybrid_assist':{k:v for k,v in ai.items() if k not in ('plan','calls','proposals','accepted_details')}}
    (dest/'stages.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    (dest/'review_crops.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    with (dest/'stage_counts.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.writer(fp);writer.writerow(['阶段','框数量','说明']);writer.writerows((z['name'],len(z['rows']),z['description']) for z in stages)
    # Embedded JSON (escape '<' so arbitrary OCR text cannot end the script).
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>图纸识别过程检查</title>
<style>*{box-sizing:border-box}body{font:15px/1.5 "Microsoft YaHei",Arial,sans-serif;background:#f2f5f8;color:#243343;margin:0}main{max-width:1600px;margin:auto;padding:24px}h1{font-size:24px;margin:0 0 10px}section{background:white;border:1px solid #dde4ec;border-radius:8px;padding:16px;margin:12px 0}select,button,input{font:inherit;padding:8px;border:1px solid #bdc8d4;border-radius:6px;background:white}button{cursor:pointer}.viewer{overflow:auto;max-height:70vh;border:1px solid #d5dce6;background:white}.canvas{position:relative;display:block;line-height:0}.canvas img{width:100%;display:block}.canvas svg{position:absolute;inset:0;width:100%;height:100%}rect{cursor:pointer;fill:transparent;vector-effect:non-scaling-stroke;stroke-width:1.6}rect.active{fill:#facc1540;stroke-width:4}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:7px;border-bottom:1px solid #e5e9ee;text-align:left}th{background:#f0f3f7}tr{cursor:pointer}tr:hover{background:#f0f7ff}.muted{color:#617285}a{color:#175ca2}</style>
<main><h1>CAD 图纸识别过程检查</h1><div id="source" class="muted"></div><section><select id="stage"></select> <label>缩放 <input id="zoom" type="range" min="50" max="220" value="100"></label> <button id="clear">取消高亮</button> <a href="stages.json">阶段数据</a> · <a href="stage_counts.csv">统计CSV</a> · <a href="ocr_passes.csv">OCR轮次统计</a> · <a href="review_crops.json">局部复核坐标</a> · <a href="model_review.html">大模型实际复核</a><p id="legend"></p><div class="viewer" id="viewer"><div class="canvas" id="canvas"><img src="../page.png" alt="原页图纸"><svg id="overlay"></svg></div></div><p id="selected" class="muted">点击图上框或下方记录查看对应信息。</p></section><section><h2>当前阶段记录</h2><input id="search" placeholder="搜索文字、原因或编号"><table><thead><tr><th>编号</th><th>内容</th><th>状态</th><th>原因 / 证据</th></tr></thead><tbody id="rows"></tbody></table></section><section><h2>阶段耗时</h2><div id="timing"></div></section></main>
<script type="application/json" id="data">__DATA__</script><script>
const d=JSON.parse(document.querySelector('#data').textContent),e=id=>document.getElementById(id),svg=e('overlay'),ns='http://www.w3.org/2000/svg';let active=null;
e('source').textContent=d.source+' · 第'+d.page+'页 · '+d.image_size_px.join(' × ')+' px';svg.setAttribute('viewBox','0 0 '+d.image_size_px.join(' '));svg.setAttribute('preserveAspectRatio','none');
d.stages.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.name+' ('+s.rows.length+')';e('stage').append(o)});
function choose(r,rect,scroll){if(active)active.classList.remove('active');active=rect;rect.classList.add('active');e('selected').textContent=[r.id,r.text,r.status,r.reason,'坐标 '+r.box.map(Math.round).join(', ')].join(' ｜ ');if(scroll){const v=e('viewer'),a=rect.getBoundingClientRect(),b=v.getBoundingClientRect();v.scrollBy(a.left-b.left-v.clientWidth/2,a.top-b.top-v.clientHeight/2)}}
function render(){const s=d.stages[+e('stage').value],q=e('search').value.toLowerCase();e('legend').textContent=s.description;svg.replaceChildren();e('rows').replaceChildren();active=null;e('selected').textContent='点击图上框或下方记录查看对应信息。';s.rows.filter(r=>[r.id,r.text,r.status,r.reason].join(' ').toLowerCase().includes(q)).forEach(r=>{const b=r.box,z=document.createElementNS(ns,'rect');[['x',b[0]],['y',b[1]],['width',b[2]-b[0]],['height',b[3]-b[1]],['stroke',r.color]].forEach(([k,v])=>z.setAttribute(k,v));const t=document.createElementNS(ns,'title');t.textContent=r.text+' | '+r.status;z.append(t);z.onclick=()=>choose(r,z,false);svg.append(z);const tr=document.createElement('tr');[r.id,r.text,r.status,r.reason].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});tr.onclick=()=>choose(r,z,true);e('rows').append(tr)})}
e('stage').onchange=render;e('search').oninput=render;e('zoom').oninput=()=>e('canvas').style.width=e('zoom').value+'%';e('clear').onclick=()=>{if(active)active.classList.remove('active');active=null};e('timing').textContent=d.timing.map(t=>t.step+': '+(t.seconds??'历史版本未计时')+' s').join(' ｜ ')+ (d.ocr_cache.kind?' ｜ OCR: '+d.ocr_cache.kind:'')+' ｜ 描述阶段细分: '+Object.entries(d.description_profile||{}).sort((a,b)=>b[1]-a[1]).map(([k,v])=>k+': '+v+' s').join(' ｜ ');render();
</script></html>'''
    (dest/'index.html').write_text(template.replace('__DATA__',data),encoding='utf-8')
    return payload

def write_model_review(dest,ai):
    esc=lambda x:html.escape(str(x if x is not None else '未提供'))
    calls=ai.get('calls',[]);deferred={x['id']:x['reason'] for x in ai.get('deferred',[])}
    tasks={t['id']:t for t in ai.get('plan',[])}
    details={t['id']:t for t in ai.get('proposals',[])+ai.get('accepted_details',[])}
    drafts={t['id']:t for t in ai.get('description_drafts',[])}
    out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>大模型实际复核</title><style>body{font:15px/1.6 Microsoft YaHei,Arial;margin:26px;color:#243343}section{border:1px solid #d9e0e7;padding:16px;margin:16px 0}img{max-width:100%;height:auto}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}table{border-collapse:collapse;width:100%}p{overflow-wrap:anywhere}</style><h1>大模型实际复核</h1><a href="index.html">返回识别过程</a>']
    out.append('<p>状态：'+esc(ai.get('status','本地模式或历史版本未保存'))+' ｜ 候选 '+esc(ai.get('eligible',0))+' ｜ 视图分区 '+esc(ai.get('region_count',0))+' ｜ 有图线候选 '+esc(ai.get('geometry_candidates_count',0))+' ｜ 请求 '+esc(ai.get('call_count',0))+' ｜ 采纳 '+esc(ai.get('accepted_count',0))+' ｜ 视觉辅助采纳（未人工核验） '+esc(ai.get('vision_assisted_count',0))+' ｜ 描述候选待核验 '+esc(ai.get('description_draft_count',0))+' ｜ 已知Token '+esc(ai.get('known_tokens',ai.get('total_tokens',0)))+' ｜ 用量未知调用 '+esc(ai.get('unknown_usage_calls',0))+' ｜ 预算占用 '+esc(ai.get('charged_budget_estimate',ai.get('budget_reserved_estimate',0)))+'</p>')
    for i,c in enumerate(calls,1):
        out.append('<section><h2>请求 '+str(i)+'</h2><p>状态：'+esc(c.get('status'))+' ｜ Token '+esc(c.get('total_tokens'))+' ｜ 输入估算 '+esc(c.get('estimated_input_tokens'))+' ｜ 预约上限 '+esc(c.get('reserved_total_tokens'))+' ｜ 分区及裁图方式 '+esc(c.get('region_id'))+' / '+esc(c.get('crop_mode'))+' ｜ 顶部表格裁除 '+esc(c.get('removed_top_grid',False))+' ｜ 原图裁框 '+esc(c.get('crop_box_px'))+' ｜ 完整返回项 '+esc(c.get('complete_response_items'))+' ｜ 截断恢复 '+esc(c.get('truncated_recovered',False))+'</p>')
        name=str(c.get('crop_file') or '')
        if re.fullmatch(r'debug/model_crops/call_[0-9]+[.]png',name) and (dest.parent/name).is_file():
            out.append('<img alt="实际提交的局部图像" src="'+esc(name.removeprefix('debug/'))+'">')
        else:out.append('<p>未保存实际提交图片（历史版本或保存失败）。</p>')
        for ident in c.get('ids',[]):
            t=tasks.get(ident,{});q=details.get(ident,{})
            out.append('<h3>'+esc(ident)+' · '+('已采纳' if ident in c.get('accepted',[]) else '未采纳')+'</h3><p>触发：'+esc(txt(t.get('reasons')))+'；本地原文字：'+esc(t.get('raw'))+'</p>')
            out.append('<p>原描述：'+esc(t.get('description'))+'；锁定字段：'+esc(t.get('locked_fields'))+'；需复核字段：'+esc(t.get('review_fields'))+'</p>')
            target=next((x for x in c.get('targets',[]) if x.get('id')==ident),{})
            geom={k:target[k] for k in ('local_arrow_tips','local_contour_candidates','linked_arc','anchor_candidates','geometry_candidates') if target.get(k)}
            if geom:out.append('<p>实际发送的几何候选（裁图像素）：'+esc(geom)+'</p>')
            if target.get('features'):out.append('<p>本视图目标编号及对象选项：'+esc(target.get('n'))+'；'+esc(target['features'])+'</p>')
            if c.get('technical_text'):out.append('<p>实际提供的技术文字背景：'+esc(c['technical_text'])+'</p>')
            if ident in drafts:out.append('<p><strong>描述候选（未覆盖正式描述）：</strong>'+esc(drafts[ident]['suggestion'])+'</p><p>原图证据点：'+esc(drafts[ident]['points_px'])+'；校验：'+esc(drafts[ident].get('geometry_check'))+'</p>')
            for k,label in [('readback','模型独立复读'),('readback_agrees','复读与本地一致'),('field_changes','结构字段融合'),('review','字段建议（未自动覆盖）'),('red_tag_matched','目标关联检查'),('feature','对象'),('evidence','模型证据'),('proposal','建议'),('not_applied_reason','未采纳原因'),('before','修改前'),('after','修改后'),('local_proof','独立本地证据'),('acceptance_method','采纳方式（视觉辅助未人工核验）'),('vision_witness','视觉关联证据'),('candidate','模型所选本地候选号'),('candidate_quality','本地候选证据类型'),('link','模型判断的图线关系（未人工核验）'),('ends','两端对象（模型判断）'),('anchors_crop','本地箭头/引线点')]:
                if q.get(k):out.append('<p>'+label+'：'+esc(q[k])+'</p>')
        out.append('</section>')
    out.append('<h2>大模型补漏已采纳（未人工验收）</h2><p>'+esc(ai.get('missing_recovered',[]))+'</p>')
    out.append('<h2>未编号的独立漏检候选（需核验）</h2><p>'+esc(ai.get('missing_candidates',[]))+'</p>')
    requested={i for c in calls for i in c.get('ids',[])}
    out.append('<h2>未请求的候选</h2><table><tr><th>ID</th><th>文字</th><th>原因</th></tr>')
    for ident,t in tasks.items():
        if ident not in requested:out.append('<tr><td>'+esc(ident)+'</td><td>'+esc(t.get('raw'))+'</td><td>'+esc(deferred.get(ident,'未进入实际请求：预算、裁图或未配置等'))+'</td></tr>')
    out.append('</table></html>')
    (dest/'model_review.html').write_text(''.join(out),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description='从现有识别证据生成中间结果；无需再次运行OCR')
    ap.add_argument('path',help='单个 pipeline 任务目录或整个批量结果目录')
    ap.add_argument('--crops',action='store_true',help='同时保存局部复核小图，不调用大模型')
    a=ap.parse_args();p=Path(a.path);roots=[p] if (p/'page.png').is_file() else sorted(x.parent for x in p.glob('jobs/*/pipeline/*/summary.json'))
    if not roots:ap.error('未找到识别任务目录')
    count=0
    for root in roots:
        try:
            generate(root,crops=a.crops);count+=1;print(root/'debug'/'index.html',flush=True)
        except Exception as exc:print('跳过:',root,exc,flush=True)
    print(f'生成 {count}/{len(roots)} 份中间报告')
if __name__=='__main__':main()
