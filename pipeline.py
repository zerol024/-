# -*- coding: utf-8 -*-
"""冻结识别流程的功能合并版：本地识别优先，按需模型辅助，输入文件不修改。"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from datetime import datetime
import re
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
VERSION = 'V1.4.5-C12.11'
MODELS = ('qwen4-max', 'qwen3-vl-plus', 'qwen3.7-plus')
EXT = {'.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publication with a unique temporary file. Windows antivirus,
    # indexers or the browser may briefly hold a read handle on summary.json.
    tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        for attempt in range(8):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(min(1.5, .10 * (2 ** attempt)))
    finally:
        if tmp.exists():
            try:tmp.unlink()
            except OSError:pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))





def partition_details(det, region_data):
    """Reuse classified groups instead of silently reusing pre-classification rules.
    Keep ambiguous bare integers/letters/text as evidence, not empty table rows.
    Compound numeric strings remain dimension-review tasks for cloud correction.
    """
    lookup={tuple(g['source_line_ids']):g for g in region_data['groups']}
    by_group_id={g.get('group_id'):g for g in region_data['groups']}
    result=copy.deepcopy(det); kept=[]; other=[]
    # Carry verified-by-image semantic candidates (e.g. A3 datum targets and
    # recovered Ø glyphs) into complex items without replacing raw OCR evidence.
    for item in result.get('items',[]):
        ids=item.get('source_groups') or [item.get('group_id')]
        for gid in ids:
            rg=by_group_id.get(gid)
            rp=(rg or {}).get('rule_result') or {}
            if not rp or rp.get('type')!=item.get('type') or str(rp.get('value'))!=str(item.get('value')):
                continue
            for key in ('feature','annotation_mark','datum_target','display_value','reference_kind'):
                if rp.get(key) is not None:
                    item[key]=copy.deepcopy(rp[key])
                    if key=='feature':
                        item['description']=rp.get('description') or item.get('description')
    for raw in result['remaining_groups']:
        g=lookup.get(tuple(raw['source_line_ids']),raw)
        if g.get('routing') in ('metadata','notes'): continue
        p=g['rule_result']; t=g['assembled_text'].strip()
        # Keep unresolved fragments in other_evidence, not the numbered table.
        if p.get('value') is not None and p.get('type')!='待确认':
            kept.append(copy.deepcopy(g))
        else:
            other.append({'reason':'未建立尺寸语义，保留原始文字供漏检排查',
                          'evidence':{'id':g['group_id'],'bbox_px':g.get('bbox_px'),'ocr_text':[t],'group':copy.deepcopy(g)}})
    result['remaining_groups']=kept
    result['counts']['remaining_groups']=len(kept)
    return result,other




# C12.13 final semantic review rules
import re as _c13_re
from decimal import Decimal as _c13_Decimal, InvalidOperation as _c13_Invalid

_C13_STACK = '局部方向坐标中的上下偏差组合；保留原始OCR证据'
_C13_RANGE = '同方向上下排列数值、精度与尺寸线证据支持极限尺寸'
_C13_BASIC = '单格矩形轮廓支持理论正确尺寸'
_C13_OCR = {'来源OCR已标记待复核', '原始OCR标记待复核；语法可解析，保留为尺寸候选'}
_C13_OLD_NOTE = '圆形轮廓对应的实体结构尚未确认，需结合其他视图或剖视图复核。'
_C13_N = r'[+-]?\d+(?:\.\d+)?'
_C13_UNCERTAIN = r'(?:疑似|可能为|可能是|推测为|疑为)\s*(?:的\s*)?'
_C13_CIRCLE = r'(?:圆柱形凸台|圆柱凸台|圆形凸台|圆孔|通孔|盲孔|沉孔|圆形轮廓|圆形结构|圆形特征)'


def _c13_dec(value):
    try:
        d = _c13_Decimal(str(value))
        return d if d.is_finite() else None
    except (_c13_Invalid, ValueError, TypeError):
        return None


def _c13_same(a, b):
    x, y = _c13_dec(a), _c13_dec(b)
    return x is not None and y is not None and x == y


def _c13_numbers(s):
    return [_c13_dec(x) for x in _c13_re.findall(_C13_N, str(s))]


def _c13_normalize(row):
    """Only replace an uncertain physical interpretation when geometry supports it."""
    g = row.get('semantic_geometry') or {}
    p = row.get('parsed') or {}
    old = row.get('description')
    if not isinstance(old, str):
        return False
    desc = old
    if g.get('kind') == 'circle_center_spacing' and g.get('center_pairs'):
        axis = g.get('axis')
        if axis == 1:
            desc = _c13_re.sub(r'上下两排(?:' + _C13_UNCERTAIN + r')?' + _C13_CIRCLE + r'的(?:竖直|垂直)?中心距', '上下两排圆心之间的竖直距离', desc)
        elif axis == 0:
            desc = _c13_re.sub(r'左右两列(?:' + _C13_UNCERTAIN + r')?' + _C13_CIRCLE + r'的(?:水平)?中心距', '左右两列圆心之间的水平距离', desc)
    if (g.get('kind') == 'leader_to_circle' and g.get('targets')
            and p.get('type') == '直径'):
        desc = _c13_re.sub(_C13_UNCERTAIN + _C13_CIRCLE, '圆形轮廓', desc)
        desc = desc.replace('圆形轮廓的孔径', '圆形轮廓的直径')
    if desc != old:
        row['description'] = desc
        row.setdefault('description_before_c1213', old)
    return desc != old


def _c13_supported_geometry(g, p):
    kind, typ = g.get('kind'), p.get('type')
    return bool(
        (kind == 'leader_to_circle' and typ == '直径' and g.get('targets'))
        or (kind == 'circle_center_spacing' and typ in ('距离','长度','宽度','高度','中心距') and g.get('axis') in (0,1) and g.get('center_pairs'))
        or (kind == 'concentric_rim' and typ == '直径' and g.get('circle'))
        or (kind == 'circle_tangent_dimension' and typ == '直径' and g.get('circle') and g.get('axis_span'))
        or (kind == 'parallel_profile_edges' and typ in ('厚度','长度','宽度','高度') and g.get('edges'))
        or (kind == 'paired_rectangle_dimensions' and typ in ('长度','宽度','高度') and g.get('rectangle'))
        or (kind == 'projection_profile' and typ in ('长度','高度','厚度') and g.get('edges'))
        or (kind == 'angle_ray_near_profile_end' and typ == '角度' and g.get('profile'))
    )


def _c13_resolvable(row):
    p = row.get('parsed') or {}
    e = row.get('evidence') or {}
    g = row.get('semantic_geometry') or {}
    orig = row.get('original_parsed') or {}
    desc = row.get('description') or ''
    if (row.get('status') not in ('review','rule_pass') or row.get('errors')
            or row.get('bbox_scope') not in ('whole_annotation','whole_frame','sub_annotation')
            or row.get('number_kind') in ('pending','original_conflict','excluded')
            or row.get('review_suggestion') or p.get('reference')
            or p.get('type') in (None,'待确认') or p.get('value') is None
            or p.get('datums') or p.get('modifiers')
            or _c13_re.search(r'疑似|可能|推测|待确认|待复核|尚未|未确定|无法|冲突|不完整', desc)
            or not _c13_supported_geometry(g,p)):
        return None
    bbox = row.get('bbox_px')
    if not isinstance(bbox,(list,tuple)) or len(bbox)!=4 or not all(isinstance(x,(int,float)) for x in bbox) or bbox[2]<=bbox[0] or bbox[3]<=bbox[1]:
        return None
    # Unknown flags are never discarded. Include the upstream parse/evidence reasons.
    reason_set = set()
    for obj,key in ((row,'reasons'),(row,'preview_warnings'),(p,'review_reasons'),(orig,'review_reasons'),(e,'review_reasons')):
        flags = obj.get(key) or []
        if not isinstance(flags,list) or not all(isinstance(x,str) for x in flags):
            return None
        reason_set.update(flags)
    if _C13_OLD_NOTE in reason_set:
        if g.get('kind') not in ('leader_to_circle','circle_center_spacing') or not _c13_re.search('圆形轮廓|圆心',desc):
            return None
        reason_set.remove(_C13_OLD_NOTE)
    if not reason_set:
        return None
    raw = str(e.get('normalized_text') or (e.get('rule_result') or {}).get('normalized_text') or e.get('assembled_text') or '')
    raw = raw.replace('Φ','Ø').replace('φ','Ø').replace('⌀','Ø').replace('−','-').strip()
    raw_nums = _c13_numbers(raw)
    desc_nums = _c13_numbers(desc)
    v = _c13_dec(p.get('value'))
    hi,lo = _c13_dec(p.get('upper_deviation')), _c13_dec(p.get('lower_deviation'))
    low,up = _c13_dec(p.get('lower_limit')), _c13_dec(p.get('upper_limit'))
    q = p.get('quantity')
    if type(q) is not int or q < 1:
        return None
    # A geometry cue alone is not sufficient: require matching upstream numeric
    # evidence, a complete structured parse and the exact benign review reason.
    if reason_set == {_C13_BASIC}:
        if (p.get('basic') is True and not p.get('limit_mode') and hi is None and lo is None
                and v is not None and v in desc_nums and '理论正确' in desc
                and _c13_re.fullmatch(r'\[\s*(?:Ø\s*)?'+_C13_N+r'\s*°?\s*\]',raw)
                and raw_nums == [v] and _c13_same(orig.get('value'), v)
                and orig.get('basic') is True):
            return '基本尺寸框、原始解析和几何定位一致'
    elif reason_set == {_C13_RANGE}:
        if (p.get('limit_mode')=='range' and hi is None and lo is None and low is not None and up is not None and low<up
                and raw_nums==[up,low] and low in desc_nums and up in desc_nums
                and '上限' in desc and '下限' in desc
                and _c13_same(orig.get('lower_limit'),low) and _c13_same(orig.get('upper_limit'),up)
                and orig.get('limit_mode')=='range'):
            return '上下极限尺寸、原始解析和几何定位一致'
    elif reason_set == {_C13_STACK}:
        if (v is not None and hi is not None and lo is not None and hi>=lo
                and low==v+lo and up==v+hi and v in desc_nums and hi in desc_nums and lo in desc_nums
                and raw_nums == ([ _c13_dec(q)] if q>1 else [])+[v,hi,lo]
                and _c13_re.fullmatch(r'(?:\d+\s*[xX×]\s*)?(?:Ø\s*)?'+_C13_N+r'\s+[+-]\d+(?:\.\d+)?\s*/\s*[+-]\d+(?:\.\d+)?',raw)
                and _c13_same(orig.get('value'),v) and _c13_same(orig.get('upper_deviation'),hi)
                and _c13_same(orig.get('lower_deviation'),lo)):
            return '重组后的上下偏差、原始解析和几何定位一致'
    elif reason_set and reason_set <= _C13_OCR:
        fragments = e.get('source_fragments') or []
        if (g.get('kind')=='circle_tangent_dimension' and e.get('kind')=='single_line' and len(fragments)==1
                and isinstance(fragments[0],dict) and isinstance(fragments[0].get('confidence'),(int,float))
                and fragments[0]['confidence']>=0.95 and v is not None and hi is not None and lo is not None
                and hi>=0 and lo==-hi and low==v+lo and up==v+hi
                and raw_nums==[v,hi] and v in desc_nums and (hi in desc_nums or '±' in desc)
                and _c13_re.fullmatch(r'Ø\s*'+_C13_N+r'\s*±\s*\d+(?:\.\d+)?',raw)
                and _c13_same(orig.get('value'),v) and _c13_same(orig.get('upper_deviation'),hi)
                and _c13_same(orig.get('lower_deviation'),lo)):
            return '高置信单行直径及对称偏差与几何定位一致'
    return None


def _c13_finish(data):
    """Resolve only supported review reasons; do not set human approval."""
    changed=passed=0
    for row in data.get('items',[]):
        if not isinstance(row,dict):
            continue
        changed += int(_c13_normalize(row))
        if (row.get('c1213_resolved_review') and row.get('status')=='rule_pass'
                and row.get('preview_rule_status')=='rule_pass' and not row.get('preview_warnings')
                and not row.get('reasons') and not row.get('errors')):
            continue
        why=_c13_resolvable(row)
        if not why:
            continue
        # Keep a separate audit trail. Do not change original_parsed or evidence.
        row['c1213_resolved_review']={'reason':why,'previous_status':row.get('status'),
            'previous_preview_rule_status':row.get('preview_rule_status'),
            'reasons':list(row.get('reasons') or []),'preview_warnings':list(row.get('preview_warnings') or []),
            'parsed_review_reasons':list((row.get('parsed') or {}).get('review_reasons') or [])}
        row.update(status='rule_pass',preview_rule_status='rule_pass',preview_warnings=[],reasons=[],needs_human_review=False)
        p=row['parsed']
        p['status']='parsed'
        if 'review_reasons' in p:
            p['review_reasons']=[]
        if isinstance(p.get('description'),str):
            p['description']=p['description'].replace('【待复核】','')
        passed+=1
    return changed,passed
# End C12.13 final semantic review rules

def selection_polygon(selection, image_size):
    """Validate the original preview geometry; normalize both shapes to a polygon."""
    if not isinstance(selection, dict):
        raise ValueError('选区元数据无效')
    size=selection.get('image_size_px')
    if list(image_size)!=size:
        raise ValueError('选区预览与识别原图像素尺寸不一致，请重新框选')
    w,h=size
    def coord(v):
        if type(v) not in (float,int) or not math.isfinite(v):
            raise ValueError('选区坐标无效')
        return float(v)
    if selection.get('type')=='rect':
        r=selection.get('selection') or {}
        x,y,dx,dy=(coord(r.get(k)) for k in ('x','y','width','height'))
        if dx<=0 or dy<=0:raise ValueError('矩形选区无效')
        pts=[(x,y),(x+dx,y),(x+dx,y+dy),(x,y+dy)]
    elif selection.get('type')=='free':
        raw=selection.get('points')
        if not isinstance(raw,list) or not 3<=len(raw)<=50000:
            raise ValueError('自由选区路径无效')
        pts=[(coord(p.get('x')),coord(p.get('y'))) for p in raw if isinstance(p,dict)]
        if len(pts)!=len(raw):raise ValueError('自由选区路径无效')
    else:raise ValueError('未知选区类型')
    if any(not (0<=x<=w and 0<=y<=h) for x,y in pts):
        raise ValueError('选区超出原图范围')
    if len(set(pts))<3 or max(x for x,y in pts)==min(x for x,y in pts) or max(y for x,y in pts)==min(y for x,y in pts):
        raise ValueError('选区面积无效')
    return pts


def point_in_polygon(x,y,pts):
    """Even-odd containment, including edges, for both free and rectangular selection."""
    inside=False
    for (a,b),(c,d) in zip(pts,pts[1:]+pts[:1]):
        # A repeated point is not an entire boundary.
        if a==c and b==d:
            continue
        if min(a,c)-1e-7<=x<=max(a,c)+1e-7 and min(b,d)-1e-7<=y<=max(b,d)+1e-7:
            if abs((x-a)*(d-b)-(y-b)*(c-a))<=1e-7*max(1,math.hypot(c-a,d-b)):
                return True
        if (b>y)!=(d>y) and x < a+(c-a)*(y-b)/(d-b):
            inside=not inside
    return inside


def select_rows(items, polygon, image_size):
    """Keep an annotation if its final spatial anchor (box center) is selected."""
    w,h=image_size; selected=[]
    for row in items:
        b=row.get('bbox_px')
        if not isinstance(b,(tuple,list)) or len(b)!=4:continue
        try:x,y,X,Y=map(float,b)
        except (ValueError,TypeError):continue
        if not (0<=x<X<=w and 0<=y<Y<=h):continue
        if point_in_polygon((x+X)/2,(y+Y)/2,polygon):selected.append(row)
    return selected


def run(source, output, *, page=1, dpi=200, profile=None, unit=None,
        include_reference=True, start=None, cloud=False, authorized=False,
        model=MODELS[0], cloud_exe=None, route='auto', selection=None):
    if cloud and not authorized:
        raise ValueError('混合识别需要明确授权局部图像传输')
    if page < 1 or not 72 <= dpi <= 400 or (start is not None and start<1):
        raise ValueError('页码、DPI或编号起点超出范围')
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in EXT:
        raise ValueError('找不到图纸或文件类型不支持')
    if source.suffix.lower() != '.pdf' and page != 1:
        raise ValueError('此阶段图片仅支持第1帧；PDF可用 --page 选择页码')
    if profile is not None:
        raise ValueError('图纸专用模板已移除，请使用通用识别')
    # Imports here make --help usable in either environment.
    from PIL import Image, ImageOps
    import numpy as np
    import ocr_engine
    import geometry_detector
    import fusion
    import region_classifier as region
    import numbering
    import engineering_rules
    import validate
    import bubble

    # 同类补偿函数归入相应文件；下面取得各文件内的功能分区。
    assembly = fusion._section_annotation_assembler()
    details = engineering_rules._section_details()
    review = validate._section_review()
    describe = validate._section_describe()
    locate = bubble._section_locate()
    tag = re.sub(r'[^\w.-]+','_',source.stem).strip('._') or 'drawing'
    root = (Path(output)/f'{tag}_p{page}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:4]}').resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(version=VERSION, source=str(source), source_sha256=sha(source), page=page,
                    dpi=dpi if source.suffix.lower()=='.pdf' else None, mode='hybrid' if cloud else 'local',
                    profile=profile, route=None, steps=[], warnings=[], status='running', api_tokens=0)
    begun = time.perf_counter()
    last_checkpoint=begun
    def checkpoint(name, **fields):
        nonlocal last_checkpoint
        now=time.perf_counter()
        manifest['steps'].append({'step':name, 'seconds':round(now-last_checkpoint,3), **fields})
        last_checkpoint=now
        dump(root/'summary.json', manifest)
        print(name, '完成', flush=True)
    def warn(s):
        manifest['warnings'].append(s)
        print('提示：'+s, flush=True)
    try:
        import vector_dim
        vector_dim.clear_runtime_cache()
        region._section_table_regions().clear_table_cache()
        stage = '读取图纸'
        pdf = None
        if source.suffix.lower()=='.pdf':
            import pdf_extract
            image,pdf = pdf_extract.extract_pdf_page(source,page,dpi)
            dump(root/'pdf'/'text_layer.json',pdf)
            if os.environ.get('CAD_KEEP_DEBUG')=='1':
                pdf_extract.draw_text_boxes(image,pdf).save(root/'pdf'/'text_bbox.png')
            manifest['page_count'] = pdf['page_count']
            if pdf['page_count']>1:warn(f'本次仅处理第{page}页，共{pdf["page_count"]}页')
        else:
            with Image.open(source) as src:
                manifest['page_count']=getattr(src,'n_frames',1)
            if manifest['page_count']>1:warn('多帧图片仅处理第一帧')
            image=ocr_engine.load_image(source)
        region._section_table_regions().begin_table_cache(image)
        polygon=None
        if selection is not None:
            if selection.get('page')!=page or selection.get('source_sha256')!=manifest['source_sha256']:
                raise ValueError('选区与原始文件或页码不一致，请重新框选')
            polygon=selection_polygon(selection,image.size)
        ip=root/'page.png'; image.save(ip)
        image_sha=sha(ip)
        manifest.update(image_size_px=list(image.size),image_sha256=image_sha)
        checkpoint(stage, path=str(ip), pdf_lines=pdf['line_count'] if pdf else 0)
        stage='OCR识别'
        import runtime_evidence
        ocr_started=time.perf_counter()
        if cloud:os.environ.setdefault('CAD_REUSE_OCR','0')
        roi_box=None
        if polygon is not None and os.environ.get('CAD_SELECTION_FULL_OCR','0')!='1':
            box=ocr_engine.selection_ocr_box(polygon,image.size)
            if box!=(0,0,*image.size):
                roi_box=box
                dump(root/'selection_ocr.json',{'bbox_px':list(box),'polygon':polygon,'original_size_px':list(image.size)})
        # A scoped OCR never reuses page-wide evidence or becomes a full-page cache.
        cached=None if roi_box else runtime_evidence.load_previous(ROOT,source,page,manifest['source_sha256'],image_sha,image.size,root)
        if cached:
            ocr,provenance=cached
            op=root/'ocr'/'reused'
            dump(op/'ocr_result.json',ocr)
            (op/'ocr_result.txt').write_text(''.join(str(x['text'])+'\n' for x in ocr['lines']),encoding='utf-8')
            manifest['ocr_cache']=provenance
            print('OCR：复用原始识别证据（非最终答案），后处理重新计算',flush=True)
        else:
            if roi_box:
                op,ocr=ocr_engine.recognize_image(ip,output=root/'ocr',source=source,page=page,roi_box=roi_box)
                manifest['ocr_cache']={'kind':'cold_selection_ocr'}
                manifest['selection_ocr']=ocr['ocr_scope']
                print('选区OCR范围:',ocr['ocr_scope'],flush=True)
            else:
                op,ocr=ocr_engine.recognize_image(ip,output=root/'ocr',source=source,page=page)
                manifest['ocr_cache']={'kind':'cold_ocr'}
        if ocr.get('call_profile'):
            manifest['ocr_call_profile']={k:v for k,v in ocr['call_profile'].items() if k!='details'}
        manifest['ocr_cache']['wall_seconds']=round(time.perf_counter()-ocr_started,3)
        if ocr['image_size_px']!=list(image.size):raise ValueError('OCR坐标尺寸不符')
        if not ocr['lines']:warn('OCR没有识别到文字；检查图像质量')
        native_stat=next((s for s in ocr.get('pass_stats',[]) if s.get('pass_id')=='native_evidence_merge'),{})
        axis_stats=[s for s in ocr.get('pass_stats',[]) if str(s.get('pass_id','')).startswith('axis_guided_')]
        manifest['ocr_supplement']={'native_tile_passes':sum(str(s.get('pass_id','')).startswith('native_scan_') for s in ocr.get('pass_stats',[])),
                                    'native_added':native_stat.get('added',0),'native_replaced':native_stat.get('replaced',0),
                                    'native_conflicts':native_stat.get('conflicts',0),'axis_added':sum(s.get('added',0) for s in axis_stats)}
        print('OCR补充统计:',manifest['ocr_supplement'],flush=True)
        checkpoint(stage, lines=ocr['line_count'], path=str(op/'ocr_result.json'))
        stage='几何检测'
        gp,geo=geometry_detector.run(ip,root/'geometry')
        checkpoint(stage, markers=geo['marker_count'], frames=geo['frame_count'], path=str(gp/'geometry_result.json'))
        stage='文字合并与区域分类'
        regions={}
        for label,data in [('pdf',pdf),('ocr',ocr)]:
            if data is None:continue
            a=assembly.assemble(data,unit)
            dump(root/'assembly'/label/'result.json',a)
            rr=region.classify(copy.deepcopy(a),profile,image=image,geometry=geo)
            regions[label]=rr
            dump(root/'region'/label/'result.json',rr)
            if os.environ.get('CAD_KEEP_DEBUG')=='1':region.overlay(rr,ip,root/'region'/label/'check.png')
        checkpoint(stage, sources=list(regions))
        units={u for r in regions.values() for u in r['unit_evidence']}
        effective_unit=unit or (next(iter(units)) if len(units)==1 else None)
        if not profile:warn('通用区域分类：已启用小数与邻近线条判断；标题栏仅按明确字段过滤，其他证据保留供核查')
        stage='多源融合'
        f=fusion.fuse(regions.get('pdf'),regions['ocr'],geo,same_page=True)
        fusion.save(f,root/'fusion')
        checkpoint(stage, counts=f['counts'])
        stage='编号关联与复杂标注'
        n=numbering.associate(f,start)
        dump(root/'number'/'result.json',n)
        numbering.write_report(n,root/'number'/'report.md')
        if os.environ.get('CAD_KEEP_DEBUG')=='1':numbering.draw_check(f,n,ip,root/'number'/'check.png')
        # Always preserve complex evidence. Filter only explicitly classified non-drawing
        # frames; details() otherwise uses OCR source rows itself.
        geo_for_details=copy.deepcopy(geo)
        frame_ids={x['id'] for x in f['geometry'] if x['category']=='frames' and x['routing']=='candidate'}
        geo_for_details['frames']=[x for x in geo['frames'] if x['candidate_id'] in frame_ids]
        gray=np.asarray(ImageOps.grayscale(image))
        excluded_groups={g['group_id'] for g in regions['ocr']['groups'] if g.get('region_type') in ('drawing_border','title_revision','other_metadata','view_label','technical_note')}
        det=details.analyze(ocr,geo_for_details,gray,same_page=True,unit=effective_unit,excluded_groups=excluded_groups)
        details.save(det,root/'details')
        detected=n['counts']['marker_candidates']>0
        chosen=('numbered' if detected or (pdf and pdf['has_text'] and not det['items']) else 'complex') if route=='auto' else route
        if chosen=='complex' and detected:
            raise ValueError('检测到带数字的原号候选，不能强制走无编号分支；请用 auto 或 numbered')
        manifest['route']=chosen
        print('识别分支：'+('融合编号优先' if chosen=='numbered' else 'OCR复杂标注优先'),flush=True)
        if chosen=='numbered' and det['items']:warn('本次编号分支检测到复杂标注；已单独保存 details 证据，尚未自动合并为最终尺寸，需检查漏项')
        if chosen=='complex' and pdf and pdf['has_text']:warn('复杂标注分支以OCR为主；PDF文字证据已保存但尚未自动合入最终指标')
        checkpoint(stage, marker_candidates=n['counts']['marker_candidates'], complex_items=len(det['items']))
        stage='工程校验'
        if chosen=='numbered':
            v=validate.validate(n,f,effective_unit)
        else:
            # Keep non-dimension metadata in earlier files, not the measurement table.
            det_filtered,unclassified=partition_details(det,regions['ocr'])
            v=validate.validate(det_filtered,unit=effective_unit)
            v['other_evidence'].extend(unclassified)
            v['counts']['other_evidence']=len(v['other_evidence'])
        v['image_name']=source.name
        vp=validate.save(v,root/'validate')/'result.json'
        checkpoint(stage, counts=v['counts'], path=str(vp))
        stage='复核任务'
        job_folder,job=review.make_job(v,ip,vp,root/'review',8)
        review.finish(job_folder,job,[],[],model,False)
        rp=job_folder/'result.json'
        rr=read(rp)
        checkpoint(stage, counts=rr['counts'], path=str(rp))
        stage='描述整理'
        # Diagnostic timing only: same functions, arguments and results.
        profile_steps=manifest.setdefault('description_profile',{})
        def _timed(label,fn,*args,**kwargs):
            t=time.perf_counter()
            try:return fn(*args,**kwargs)
            finally:profile_steps[label]=round(profile_steps.get(label,0)+time.perf_counter()-t,4)
        d=_timed('describe.merge',describe.merge,vp,rp,image=image)
        # Preserve the original-file identity for traceability and cache validation.
        d['original_source_sha256']=manifest['source_sha256']
        d['original_source_name']=source.name
        # Reserve ALL numbers observed inside marker candidates, including unlinked ones.
        # In an unresolved original-number case, do not add preview numbers at all.
        actual_start=max([start or 1]+[int(x)+1 for x in n['reserved_numbers']])
        if n['counts']['unresolved_links']:
            warn('存在未关联原图编号，所有新增编号暂缓，避免重复')
            for item in d['items']:
                if item.get('source_number') is None:
                    item['bbox_scope']='unresolved_original_number'
                    item['preview_warnings'].append('原图编号关联未完成，暂缓补号')
        _c13_changed, _c13_passed = _c13_finish(d)
        print('C12.13 描述修正：', _c13_changed, '项；证据支持解除待复核：', _c13_passed, '项')
        # C12.27 evidence recovery
        if manifest.get('mode') in ('local','hybrid'):
            import recover as _c1219_module
            if _c1219_module.VERSION != 'C12.35': raise RuntimeError('recover.py 版本不一致，请重新安装 C12.35')
            print('C12.35 恢复模块路径：', _c1219_module.__file__, '| Python:', sys.executable, flush=True)
            _recover_report = _timed('recover.run',_c1219_module.run,d,image,root,source=source)
            manifest['recover_version'] = _c1219_module.VERSION
            manifest['recover_report'] = _recover_report
        # Final semantics run on the same original-page evidence in web and batch.
        # Never read the reference answer during recognition.
        try:
            semantic_lines=[]
            for path in [root/'pdf'/'text_layer.json',*root.glob('ocr/*/ocr_result.json')]:
                if not path.is_file():continue
                raw=read(path)
                if raw.get('image_size_px')!=list(image.size):continue
                semantic_lines.extend(raw.get('lines',[]))
            semantic_trial=copy.deepcopy(d)
            audit=_timed('engineering_rules.normalize_linear_dimensions',engineering_rules.normalize_linear_dimensions,semantic_trial,semantic_lines,source,page)
            d=semantic_trial
            manifest['linear_semantics_s3']=audit
            trial_s4=copy.deepcopy(d)
            audit_s4=_timed('engineering_rules.worksheet_finish_s4',engineering_rules.worksheet_finish_s4,trial_s4,semantic_lines)
            d=trial_s4
            manifest['worksheet_s4']=audit_s4
            print('S4 工作单元表：修正',len(audit_s4['changed']),'补检',len(audit_s4['added']),'排除',len(audit_s4['removed']),flush=True)
            print('S3 尺寸类型规范：',len(audit),'项',flush=True)
        except Exception as exc:
            warn('尺寸类型规范异常：'+str(exc))
        try:
            trial5=copy.deepcopy(d)
            changes5=_timed('engineering_rules.refine_s5',engineering_rules.refine_s5,trial5,semantic_lines,image)
            manifest['audit_s5']=changes5
            d=trial5
            print('C12.46-S5 证据复核',len(changes5),'项',flush=True)
        except Exception as exc:
            warn('S5复核未执行，保留前序结果：'+str(exc))
        # Final local evidence pass, shared by web, rectangle/free selection
        # and batch. Keep previous results on an unexpected recovery error.
        try:
            final_trial=copy.deepcopy(d)
            import vector_dim
            audit_vector=_timed('vector_dim.worksheet_vector_finish',vector_dim.worksheet_vector_finish,final_trial,semantic_lines,source,page)
            audit_vector+=_timed('vector_dim.worksheet_stroke_finish',vector_dim.worksheet_stroke_finish,final_trial,semantic_lines,source,page)
            audit_types=_timed('engineering_rules.finish_dimension_types',engineering_rules.finish_dimension_types,final_trial,semantic_lines)
            d=final_trial
            manifest['worksheet_vector_1222']=audit_vector
            manifest['semantic_finish_1222']=audit_types
            print('12.22 矢量补检',len(audit_vector),'项，类型修正',len(audit_types),'项',flush=True)
        except Exception as exc:
            warn('12.22 复核异常，保留前序结果：'+str(exc))
        try:
            import vector_dim
            detail_trial=copy.deepcopy(d)
            audit_detail=_timed('vector_dim.cad_detail_finish',vector_dim.cad_detail_finish,detail_trial,semantic_lines,source,page)
            if audit_detail:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(detail_trial)
                d=detail_trial
            manifest['cad_detail_1223']=audit_detail
            print('12.23 剖面与复合标注复核',len(audit_detail),'项',flush=True)
        except Exception as exc:
            warn('12.23 补充复核异常，保留前序结果：'+str(exc))
        # Independent transactions: a new vector review cannot discard
        # the previous recognition result if it fails on a particular PDF.
        for finish_name in ('numbered_symbol_detail_finish','numbered_position_finish','dual_unit_section_finish','numbered_profile_finish','shared_profile_finish','boxed_basic_finish','detail_extent_finish','description_context_finish'):
            try:
                import vector_dim
                next_trial=copy.deepcopy(d)
                changes=_timed(finish_name,getattr(vector_dim,finish_name),next_trial,semantic_lines,source,page)
                if changes:
                    from numbering import _section_numbered_extra
                    _section_numbered_extra().counts(next_trial)
                    d=next_trial
                manifest[finish_name]=changes
                print(f'{finish_name}: {len(changes)} 项',flush=True)
            except Exception as exc:
                warn(f'{finish_name} 未执行，保留前序结果：{exc}')
        # Scanned-PDF/TIFF evidence review, shared by web and batch.
        # No reference answers enter this transaction.
        try:
            import vector_dim
            raster_trial=copy.deepcopy(d)
            raster_markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_symbol_finish',vector_dim.raster_symbol_finish,raster_trial,semantic_lines,source,page,image=image,markers=raster_markers)
            changes+=_timed('vector_dim.raster_basic_finish',vector_dim.raster_basic_finish,raster_trial,semantic_lines,source,page,image=image)
            changes+=_timed('vector_dim.raster_callout_finish',vector_dim.raster_callout_finish,raster_trial,semantic_lines,source,page,image=image,markers=raster_markers)
            changes+=_timed('vector_dim.raster_note_finish',vector_dim.raster_note_finish,raster_trial,semantic_lines,source,page,image=image)
            changes+=_timed('vector_dim.raster_axis_finish',vector_dim.raster_axis_finish,raster_trial,semantic_lines,source,page,image=image,markers=raster_markers)
            changes+=_timed('vector_dim.raster_special_finish',vector_dim.raster_special_finish,raster_trial,semantic_lines,source,page,image=image,markers=raster_markers)
            changes+=_timed('vector_dim.raster_frame_finish',vector_dim.raster_frame_finish,raster_trial,semantic_lines,source,page,image=image,markers=raster_markers)
            changes+=_timed('vector_dim.raster_stacked_diameter_finish',vector_dim.raster_stacked_diameter_finish,raster_trial,semantic_lines,source,page,image=image,markers=raster_markers)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(raster_trial)
                d=raster_trial
            manifest['raster_symbol_finish']=changes
            print('扫描图符号复核:',len(changes),'项',flush=True)
        except Exception as exc:
            warn('扫描图符号复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            ref_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_reference_section_finish',vector_dim.raster_reference_section_finish,ref_trial,semantic_lines,source,page,image=image)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(ref_trial)
                d=ref_trial
            manifest['raster_reference_section_finish']=changes
        except Exception as exc:
            warn('剖视参考尺寸复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            plate_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_plate_reference_finish',vector_dim.raster_plate_reference_finish,plate_trial,semantic_lines,source,page,image=image)
            if changes:
                d=plate_trial
            manifest['raster_plate_reference_finish']=changes
        except Exception as exc:
            warn('板件尺寸语义复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            axis_trial=copy.deepcopy(d)
            axis_markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_axis_guided_finish',vector_dim.raster_axis_guided_finish,axis_trial,semantic_lines+ocr.get('axis_guided_evidence',[]),source,page,image=image,markers=axis_markers)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(axis_trial)
                d=axis_trial
            manifest['raster_axis_guided_finish']=changes
        except Exception as exc:
            warn('双箭头标注补检未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            ctx_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_local_context_finish',vector_dim.raster_local_context_finish,ctx_trial,semantic_lines,source,page,image=image)
            if changes:d=ctx_trial
            manifest['raster_local_context_finish']=changes
        except Exception as exc:
            warn('局部工程语义复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            groove_trial=copy.deepcopy(d)
            markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_groove_limits_finish',vector_dim.raster_groove_limits_finish,groove_trial,semantic_lines,source,page,image=image,markers=markers)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(groove_trial)
                d=groove_trial
            manifest['raster_groove_limits_finish']=changes
        except Exception as exc:
            warn('槽口极限尺寸复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            thick_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_section_thickness_finish',vector_dim.raster_section_thickness_finish,thick_trial,semantic_lines,source,page,image=image)
            if changes:d=thick_trial
            manifest['raster_section_thickness_finish']=changes
        except Exception as exc:
            warn('剖视厚度语义复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            edge_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_edge_two_leaders_finish',vector_dim.raster_edge_two_leaders_finish,edge_trial,semantic_lines,source,page,image=image)
            if changes:d=edge_trial
            manifest['raster_edge_two_leaders_finish']=changes
        except Exception as exc:
            warn('边缘要求复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            frame_trial=copy.deepcopy(d)
            markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_datum_frame_finish',vector_dim.raster_datum_frame_finish,frame_trial,semantic_lines,source,page,image=image,markers=markers)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(frame_trial)
                d=frame_trial
            manifest['raster_datum_frame_finish']=changes
        except Exception as exc:
            warn('多格形位公差复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            rough_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_general_roughness_finish',vector_dim.raster_general_roughness_finish,rough_trial,semantic_lines,source,page,image=image)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(rough_trial)
                d=rough_trial
            manifest['raster_general_roughness_finish']=changes
        except Exception as exc:
            warn('一般粗糙度复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            edge_trial=copy.deepcopy(d)
            markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_edge_limits_finish',vector_dim.raster_edge_limits_finish,edge_trial,semantic_lines,source,page,image=image,markers=markers)
            if changes:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(edge_trial)
                d=edge_trial
            manifest['raster_edge_limits_finish']=changes
        except Exception as exc:
            warn('边缘尺寸范围复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            flat_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_enclosed_flatness_finish',vector_dim.raster_enclosed_flatness_finish,flat_trial,semantic_lines,source,page,image=image)
            if changes:d=flat_trial
            manifest['raster_enclosed_flatness_finish']=changes
        except Exception as exc:
            warn('外封闭公差框复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            marker_trial=copy.deepcopy(d)
            markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_roughness_marker_rerender',vector_dim.raster_roughness_marker_rerender,marker_trial,semantic_lines,source,page,image=image,markers=markers)
            if changes:d=marker_trial
            manifest['raster_roughness_marker_rerender']=changes
        except Exception as exc:
            warn('粗糙度原编号复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            stacked_trial=copy.deepcopy(d)
            markers=read(root/'number'/'result.json').get('original_links',[])
            changes=_timed('vector_dim.raster_stacked_diameter_finish',vector_dim.raster_stacked_diameter_finish,stacked_trial,semantic_lines,source,page,image=image,markers=markers,merged_only=True)
            if changes:d=stacked_trial
            manifest['raster_merged_diameter_finish']=changes
        except Exception as exc:
            warn('叠排直径复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            nested_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_nested_section_finish',vector_dim.raster_nested_section_finish,nested_trial,semantic_lines,source,page,image=image)
            if changes:d=nested_trial
            manifest['raster_nested_section_finish']=changes
        except Exception as exc:
            warn('剖视厚度复核未执行，保留前序结果：'+str(exc))
        try:
            import vector_dim
            tail_trial=copy.deepcopy(d)
            changes=_timed('vector_dim.raster_tolerance_tail_finish',vector_dim.raster_tolerance_tail_finish,tail_trial,semantic_lines,source,page,image=image)
            if changes:d=tail_trial
            manifest['raster_tolerance_tail_finish']=changes
        except Exception as exc:
            warn('公差末位复核未执行，保留前序结果：'+str(exc))
        for finish_name in ('raster_tolerance_tail_rerender','raster_open_groove_width_finish','raster_oblique_radius_tail_finish'):
            try:
                import vector_dim
                next_trial=copy.deepcopy(d)
                changes=_timed(finish_name,getattr(vector_dim,finish_name),next_trial,semantic_lines,source,page,image=image)
                if changes:d=next_trial
                manifest[finish_name]=changes
            except Exception as exc:
                warn(f'{finish_name} 未执行，保留前序结果：{exc}')
        for finish_name in ('raster_oblique_max_radius_finish','raster_detail_thin_wall_finish','raster_concentric_frame_finish'):
            try:
                import vector_dim
                next_trial=copy.deepcopy(d)
                kw={'markers':read(root/'number'/'result.json').get('original_links',[])} if finish_name=='raster_oblique_max_radius_finish' else {}
                changes=_timed(finish_name,getattr(vector_dim,finish_name),next_trial,semantic_lines,source,page,image=image,**kw)
                if changes:
                    from numbering import _section_numbered_extra
                    _section_numbered_extra().counts(next_trial)
                    d=next_trial
                manifest[finish_name]=changes
            except Exception as exc:
                warn(f'{finish_name} 未执行，保留前序结果：{exc}')
        # Final bounded rescue: old high-confidence results remain intact;
        # new OCR is performed only on actual missing/ambiguous local marks.
        for finish_name in ('raster_basic_finish','raster_repeated_radius_finish','raster_nested_axial_pair_finish','raster_nested_axial_pair_rerender','raster_external_arrow_finish','raster_quantity_angle_finish','raster_weld_tolerance_finish','raster_long_radius_finish','raster_diameter_stack_finish','raster_targeted_rescue_finish','raster_native_small_radius_finish','raster_local_glyph_finish','raster_local_stacked_detail_finish'):
            finish_started=time.perf_counter()
            try:
                import vector_dim
                next_trial=copy.deepcopy(d)
                kw={'markers':read(root/'number'/'result.json').get('original_links',[])} if finish_name in ('raster_external_arrow_finish','raster_quantity_angle_finish','raster_weld_tolerance_finish','raster_long_radius_finish','raster_diameter_stack_finish','raster_targeted_rescue_finish','raster_native_small_radius_finish','raster_local_glyph_finish','raster_local_stacked_detail_finish') else {}
                changes=_timed(finish_name,getattr(vector_dim,finish_name),next_trial,semantic_lines,source,page,image=image,**kw)
                if changes:
                    from numbering import _section_numbered_extra
                    _section_numbered_extra().counts(next_trial)
                    d=next_trial
                manifest[finish_name]={'changes':changes,'seconds':round(time.perf_counter()-finish_started,3)}
                if finish_name=='raster_targeted_rescue_finish':
                    manifest[finish_name]['local_audit']=next_trial.get('targeted_rescue_audit',{})
            except Exception as exc:
                warn(f'{finish_name} 未执行，保留前序结果：{exc}')
        print('C12.46-1226 OCR local glyph detail finish patch: 局部证据复核已执行，模块路径：',getattr(sys.modules.get('vector_dim'),'__file__','未加载'),flush=True)
        # All late OCR rescues must pass the same evidence-only description
        # normalization before the WEB/batch results split. No reference I/O.
        try:
            import semantic_finish
            semantic_final_trial=copy.deepcopy(d)
            semantic_started=time.perf_counter()
            manifest['local_annotations_h033']=semantic_finish.reconcile_local_annotations(semantic_final_trial,semantic_lines,image,source=source,page=page)
            if manifest['local_annotations_h033']:
                from numbering import _section_numbered_extra
                _section_numbered_extra().counts(semantic_final_trial)
            final_semantic_changes=semantic_finish.finish(semantic_final_trial,semantic_lines)
            if polygon is None:
                try:
                    import description_vector
                    manifest['centerline_height']=_timed('description_vector.finish_centerline_height',description_vector.finish_centerline_height,semantic_final_trial,source,page)
                    manifest['axial_limit_length']=_timed('description_vector.finish_axial_limit_lengths',description_vector.finish_axial_limit_lengths,semantic_final_trial,source,page)
                except Exception as exc:
                    warn('中心线高度语义复核跳过：'+str(exc))
            d=semantic_final_trial
            manifest['semantic_final']={'changes':final_semantic_changes,'seconds':round(time.perf_counter()-semantic_started,3)}
            print('最终描述与类型规范：',len(final_semantic_changes),'项',flush=True)
        except Exception as exc:
            warn('最终描述规范未执行，保留原尺寸结果：'+str(exc))
        # H003: final annotation-only pass. Do not feed bubble changes into
        # OCR recovery or alter any of the already validated structural fields.
        try:
            import number_finish, description_finish
            started_number=time.perf_counter()
            number_trial=copy.deepcopy(d)
            final_number_audit=number_finish.finish(number_trial,image,geo,n,semantic_lines)
            try:
                variable_trial=copy.deepcopy(number_trial)
                variable_audit=number_finish.detach_variable_number(variable_trial,geo,n,semantic_lines,source,page)
                number_trial=variable_trial
                final_number_audit['variable_detach_h009']=variable_audit
                final_number_audit['reserved']=sorted(set(final_number_audit['reserved'])|{int(x['original_number']) for x in variable_audit})
            except Exception as exc:
                warn('H009纯变量编号核验跳过：'+str(exc))
            description_audit=_timed('description_finish.finish',description_finish.finish,number_trial)
            try:
                description_audit+=_timed('description_finish.finish_geometry',description_finish.finish_geometry,number_trial,source,page)
                description_audit+=_timed('description_finish.finish_raster_geometry',description_finish.finish_raster_geometry,number_trial,image)
                description_audit+=_timed('description_finish.finish_context',description_finish.finish_context,number_trial)
            except Exception as exc:
                warn('H004图形描述补充跳过：'+str(exc))
            d=number_trial
            actual_start=max([actual_start]+[int(x)+1 for x in final_number_audit['reserved']])
            manifest['number_finish_h003']={**final_number_audit,'description_changes':description_audit,'seconds':round(time.perf_counter()-started_number,3)}
            dump(root/'number'/'final_finish.json',manifest['number_finish_h003'])
        except Exception as exc:
            warn('H003 编号及描述复核未完成，保留已识别结果：'+str(exc))
        for row in d.get('items',[]):
            row.setdefault('suggested_new_number',None)
            row.setdefault('draw_new',False)
            row.setdefault('review_suggestion',None)
            row.setdefault('preview_warnings',[])
        # H007: cost-neutral PDF geometry only, before the model route.
        # Separate trial so any description-only failure leaves H006 intact.
        try:
            import description_finish
            desc_started=time.perf_counter()
            desc_trial=copy.deepcopy(d)
            desc_h007=_timed('description_finish.finish_endpoint_context',description_finish.finish_endpoint_context,desc_trial,source,page)
            desc_h010=_timed('description_finish.finish_intrinsic',description_finish.finish_intrinsic,desc_trial)
            manifest['description_intrinsic_h010']={'changes':desc_h010}
            d=desc_trial
            manifest['description_h007']={'changes':desc_h007,'seconds':round(time.perf_counter()-desc_started,3)}
        except Exception as exc:
            warn('H007尺寸端点描述增强跳过：'+str(exc))
        try:
            import description_relation, hybrid_assist
            desc_start=time.perf_counter()
            trial=copy.deepcopy(d)
            # No geometry outside a selected polygon is used for enrichment.
            if polygon is None:
                circle_changes=hybrid_assist.finish_local(trial,image)
                relation_changes=_timed('description_relation.finish',description_relation.finish,trial,source,page)
            else:
                circle_changes=[];relation_changes=[]
            d=trial
            manifest['description_h014']={'local_circle':circle_changes,'local_relation':relation_changes,'seconds':round(time.perf_counter()-desc_start,3)}
            dump(root/'number'/'description_h014.json',manifest['description_h014'])
        except Exception as exc:
            warn('H014 描述关系增强跳过：'+str(exc))
        try:
            import description_vector
            desc_start=time.perf_counter()
            if polygon is None:
                trial=copy.deepcopy(d)
                v15=_timed('description_vector.finish',description_vector.finish,trial,source,page)
                v15+=_timed('description_vector.finish_one_endpoint',description_vector.finish_one_endpoint,trial)
                d=trial
            else:v15=[]
            manifest['description_h015']={'changes':v15,'seconds':round(time.perf_counter()-desc_start,3)}
            dump(root/'number'/'description_h015.json',manifest['description_h015'])
        except Exception as exc:
            warn('H015 矢量对象描述增强跳过：'+str(exc))
        try:
            import description_angular
            start_h17=time.perf_counter()
            if polygon is None:
                trial=copy.deepcopy(d)
                h17=_timed('description_angular.finish',description_angular.finish,trial,source,page)
                d=trial
            else:h17=[]
            manifest['description_h017']={'changes':h17,'seconds':round(time.perf_counter()-start_h17,3)}
            dump(root/'number'/'description_h017.json',manifest['description_h017'])
        except Exception as exc:
            warn('H017圆心角描述增强跳过：'+str(exc))
        manifest['evidence_cache_profile']={'vector':vector_dim.evidence_cache_stats(),'table':region._section_table_regions().table_cache_stats()}
        if cloud:
            checkpoint(stage, counts=d['counts'])
            stage='大模型按需辅助'
            try:
                import hybrid_assist, hybrid_context
                title_docs=[]
                if polygon is None:
                    for region_file in (root/'region'/'pdf'/'result.json',root/'region'/'ocr'/'result.json'):
                        if region_file.is_file():
                            title_docs.append(read(region_file))
                title_context=hybrid_context.compact_title(title_docs,image.size)
                ai_trial=copy.deepcopy(d)
                ai_rows=select_rows(ai_trial['items'],polygon,image.size) if polygon is not None else None
                row_units={r.get('parsed',{}).get('unit') for r in ai_trial.get('items',[]) if r.get('parsed',{}).get('unit') in ('mm','in')}
                missing_context={'regions':list(regions.values()),'ocr_lines':ocr.get('lines',[]),
                    'markers':geo.get('markers',[]),'frames':geo.get('frames',[]),'unresolved_numbers':n['counts'].get('unresolved_links',0),
                    'unit':effective_unit or (next(iter(row_units)) if len(row_units)==1 else None),
                    'roi':list(roi_box) if roi_box else None}
                ai=hybrid_assist.run(ai_trial,image,rows=ai_rows,polygon=polygon,audit_dir=root/'debug'/'model_crops',title_context=title_context,source=source,page=page,region_docs=title_docs,missing_context=missing_context)
                # Only keep newly recovered rows if their complete balloon placement succeeds,
                # without making any existing drawable annotation unnumbered.
                if ai.get('missing_recovered'):
                    import hybrid_missing
                    hybrid_missing.finish_numbering(ai_trial,ai,image,bubble,locate,include_reference,actual_start,page,manifest.get('page_count',1),start)
                d=ai_trial
            except Exception as exc:
                ai={'version':'H026','status':'internal_failure_local_preserved','error_type':type(exc).__name__,
                    'call_count':None,'total_tokens':None,'accepted_count':None}
            dump(root/'hybrid_assist.json',ai)
            manifest['hybrid_assist']={k:v for k,v in ai.items() if k not in ('plan','calls','proposals','accepted_details','description_drafts')}
            manifest['api_tokens']=ai.get('total_tokens')
            if ai.get('status') not in ('completed','no_candidates'):
                warn('大模型辅助状态：'+str(ai.get('status'))+'；保留本地结果，详见 hybrid_assist.json')
        dp=describe.write(d,root/'describe')/'result.json'
        checkpoint(stage, counts=d['counts'], path=str(dp))
        stage='气泡预览'
        tasks=read(rp.with_name('tasks.json'))
        if tasks['image_sha256']!=image_sha or sha(ip)!=image_sha or tasks['source_sha256']!=sha(vp):
            raise ValueError('图像或校验数据来源变化，停止绘制')
        d['original_source_sha256'] = manifest['source_sha256']
        d['original_source_name'] = source.name
        if source.suffix.lower()=='.pdf' and manifest.get('page_count',1)>1:
            from number_finish import page_number_start
            before_start=actual_start
            actual_start=page_number_start(page,manifest['page_count'],actual_start,start,len(d.get('items',[])))
            manifest['new_number_allocation']={'policy':'page_local_after_original' if start is None else 'explicit_start','before':before_start,'start':actual_start}
        b,canvas,check=bubble.build(d,image,include_reference,actual_start)
        b.update(original_source_sha256=manifest['source_sha256'], original_source_name=source.name,
                 source_result=str(dp),source_result_sha256=sha(dp),image_sha256=image_sha,reference_numbering=include_reference)
        bubble.reset_confirmation_state(b)
        bp=bubble.write(b,canvas,check,root/'bubble')/'result.json'
        checkpoint(stage, counts=b['counts'], path=str(bp))
        stage='独立定位与最终预览'
        fp,final=locate.run(bp,ip,root/'final',include_reference,actual_start)
        from document_numbering import page_preview
        reserved=list(n.get('reserved_numbers',[]))+list((manifest.get('number_finish_h003') or {}).get('reserved',[]))
        final=page_preview(final,fp,image,reserved,page,start)
        manifest['new_number_allocation']=final['document_numbering']
        dump(root/'document_numbering.json',{'allocation':final['document_numbering'],'changes':final['document_number_changes']})
        # No local or cloud result is an approved inspection. Numbered route can miss
        # complex annotations, so its separately saved evidence is part of the report.
        if polygon is not None:
            stage='原页选区筛选'
            selected=select_rows(final['items'],polygon,image.size)
            full_count=len(final['items'])
            fp,final=bubble.write_selection(final,selected,image,root/'final',polygon,
                                             reserved=reserved,page=page,start=start)
            manifest['new_number_allocation']=final['document_numbering']
            dump(root/'document_numbering.json',{'allocation':final['document_numbering'],
                 'changes':final['document_number_changes'],'page_before_selection':final.get('page_numbering_before_selection')})
            manifest['selection']={'type':selection['type'],'page':page,'full_page_count':full_count,
                                   'selected_count':len(selected),'rule':'final_bbox_center_in_polygon',
                                   'recognition_scope':'padded_selection_ocr' if roi_box else 'full_page_ocr',
                                   'full_page_count_is_complete':not bool(roi_box)}
        if cloud:
            final['api_tokens']=manifest['api_tokens']
            final['hybrid_assist']=manifest.get('hybrid_assist',{})
            dump(fp/'result.json',final)
            fs=read(fp/'summary.json');fs.update(api_tokens=manifest['api_tokens'],hybrid_assist=final['hybrid_assist']);dump(fp/'summary.json',fs)
        checkpoint(stage, counts=final['counts'], located=final['located_count'], path=str(fp))
        # Generate a single light-weight interactive stage view, rather than
        # repeatedly encoding full-resolution copies of the same source image.
        try:
            import stage_debug
            started_debug=time.perf_counter()
            stage_debug.generate(root,final=final,manifest=manifest)
            manifest['stage_debug']={'path':str(root/'debug'/'index.html'),'seconds':round(time.perf_counter()-started_debug,3)}
        except Exception as exc:warn('中间结果报告生成失败：'+str(exc))
        vector_dim.clear_runtime_cache()
        manifest.update(status='preview_complete',
                        final_dir=str(fp), final_counts=final['counts'],
                        elapsed_seconds=round(time.perf_counter()-begun,2),
                        note='程序串联完成仅表示预览已生成；不代表识别完整、工程正确或人工验收通过。')
        dump(root/'summary.json',manifest)
        print('\n======= 全流程预览 =======')
        print('模式：',manifest['mode'],'| 分支：',chosen)
        print('指标候选：',final['counts']['total'],'| 继承编号：',final['counts'].get('original',0),'| 新增气泡：',final['counts'].get('new_preview',0),'| 暂不编号：',final['counts'].get('pending',0))
        print('API Token：',manifest['api_tokens'],'| 耗时（秒）：',manifest['elapsed_seconds'])
        print('结果目录：',fp,'\n总记录：',root/'summary.json')
        print(manifest['note'])
        return root,manifest
    except Exception as exc:
        # Keep intermediates and explicit failure status; never overwrite old demo.
        import traceback as _c1228_traceback; _c1228_traceback.print_exc()
        manifest.update(status='failed',failed_step=stage,error=type(exc).__name__+': '+str(exc),elapsed_seconds=round(time.perf_counter()-begun,2))
        dump(root/'summary.json',manifest)
        print('停止于：',stage,'；检查：',root/'summary.json',flush=True)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',nargs='?')
    p.add_argument('--page',type=int,default=1);p.add_argument('--dpi',type=int,default=200)
    p.add_argument('--unit',choices=['mm','in'])
    p.add_argument('--route',choices=['auto','numbered','complex'],default='auto')
    p.add_argument('--include-reference',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--start',type=int)
    p.add_argument('--output',type=Path,default=ROOT/'pipeline_results')
    p.add_argument('--selection-json',type=Path,help='原页选区元数据；选区带上下文裁剪OCR，保持原页坐标')
    p.add_argument('--hybrid',action='store_true',help='授权按需发送局部图像至已配置的单一模型')
    a=p.parse_args()
    raw=a.file or input('请输入图纸完整路径：')
    if not raw.strip():return
    try:
        _,m=run(Path(raw.strip().strip('"')),a.output,page=a.page,dpi=a.dpi,unit=a.unit,
                include_reference=a.include_reference,start=a.start,route=a.route,
                selection=read(a.selection_json) if a.selection_json else None,cloud=a.hybrid,authorized=a.hybrid)
        if m['status']=='preview_partial':raise SystemExit(2)
    except Exception as exc:
        print('运行失败：',type(exc).__name__,str(exc),file=sys.stderr)
        raise SystemExit(1)



# C12.28 guarded region call

# C12.29 complete annotation evidence

# C12.30 full-set refinement

# C12.31 vector axis proof

# C12.32 classifier root fix

# C12.35 recovery version gate


if __name__ == "__main__":
    main()
