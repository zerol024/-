# -*- coding: utf-8 -*-
"""V1.4.5-C1.3: classify assembled annotations into regions; offline only.
General layout and annotation evidence only.
No input edits, no API, no final inspection numbers.
"""
import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

VERSION = 'V1.4.5-C1.4'
ROOT = Path(__file__).resolve().parent
LABELS = {'title_revision':'标题栏/修改记录','technical_note':'技术要求',
          'drawing_border':'图框','view_label':'视图名/比例',
          'dimension_candidate':'尺寸语法候选','unresolved':'尚未分类',
          'boundary_review':'区域边界待复核','other_metadata':'其他非尺寸信息',
          'duplicate_fragment':'重复OCR片段'}

def valid_box(b):
    return isinstance(b,list) and len(b)==4 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in b) and b[0]<b[2] and b[1]<b[3]

def fraction(b,r):
    if not valid_box(b): return 0
    return max(0,min(b[2],r[2])-max(b[0],r[0]))*max(0,min(b[3],r[3])-max(b[1],r[1]))/((b[2]-b[0])*(b[3]-b[1]))

def compact(s): return re.sub(r'\s+', '', s.upper())

def is_view(s):
    return bool(re.fullmatch(r'(?:SECTION|VIEW|DETAIL|SCHNITT|ANSICHT)\s+[A-Z](?:\s*[-–]\s*[A-Z])?',s.strip(),re.I) or re.fullmatch(r'SCALE\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?(?:\s*&\s*NOTED)?',s.strip(),re.I))

def note_kind(text):
    t=compact(text)
    if 'DIMENSIONSAREINMILLIMETERS' in t or re.search(r'BEM[AÄ]SSUNGENSINDINMILLIMETER',t): return 'unit_mm'
    if 'DIMENSIONSAREININCHES' in t: return 'unit_in'
    if 'TOLERANCES:' in t or 'PLACEDECIMALS' in t or re.match(r'ANGLES[.±0-9]',t): return 'general_tolerance_evidence'
    if 'NUMBEREDHEXAGON' in t or 'NUMBEREDDOUBLECIRCLE' in t or 'IDENTIFYKEYCHARACTERISTICS' in t: return 'numbering_evidence'
    if 'SURFACEROUGHNESS' in t or 'FILLETRADII' in t: return 'global_feature_evidence'
    return None

def metadata_label(text):
    # Explicit field labels only; no fixed coordinates or filename-specific logic.
    t=compact(text).rstrip(':.-')
    return bool(re.fullmatch(r'(?:NAME|SIGNATUR|DATUM|BENENNUNG|GEZEICHNET|GEP(?:R[ÜUO]|[ÜUO])FT|GENEHMIGT|PRODUKTION|QUALIT[AÄ]T|QUALTAT|WERKSTOFF|ZEICHNUNGSNR|GEWICHT|[AÄ]NDERUNG|ZEICHNUNGNICHTSKALIEREN|MASSSTAB:?\d+:\d+|BLATT\d+VON\d+|PARTNUMBER|DRAWINGNUMBER|REVISIONS|CADDRAWING)', t))


def _vertical_dimension_line_evidence(ink, b):
    """Find a long vertical dimension/extension line beside a short numeric label."""
    import cv2
    import numpy as np
    x,y,X,Y=map(round,b); w=X-x; h=Y-y
    pad=max(24,round(h*2.0))
    x0=max(0,x-pad); x1=min(ink.shape[1],X+pad)
    y0=max(0,y-pad); y1=min(ink.shape[0],Y+pad)
    roi=np.ascontiguousarray(ink[y0:y1,x0:x1]).copy()
    if not roi.size:return None
    candidates=[]
    for frac in (.65,.9,1.2,1.5):
        k=max(8,round(h*frac))
        opened=cv2.morphologyEx(roi,cv2.MORPH_OPEN,np.ones((k,1),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(opened)
        for xx,yy,ww,hh,area in stats[1:]:
            ax=x0+int(xx); ay=y0+int(yy); ax1=ax+int(ww); ay1=ay+int(hh)
            edge_gap=min(abs(ax-x),abs(ax1-X))
            if ww>max(6,.22*w) or edge_gap>max(10,.40*w):continue
            if hh<1.25*h:continue
            candidates.append((ax,ay,ax1,ay1))
    if not candidates:return None
    # Join interrupted dimension lines (arrowheads can split the shaft).
    candidates.sort(key=lambda q:(round((q[0]+q[2])/2),q[1]))
    clusters=[]
    for c in candidates:
        cx=(c[0]+c[2])/2
        target=next((z for z in clusters if abs(z['cx']-cx)<=max(3,.12*w) and
                     c[1]<=z['y1']+max(8,.65*h) and c[3]>=z['y0']-max(8,.65*h)),None)
        if target is None:
            clusters.append({'cx':cx,'x0':c[0],'x1':c[2],'y0':c[1],'y1':c[3]})
        else:
            target['x0']=min(target['x0'],c[0]);target['x1']=max(target['x1'],c[2])
            target['y0']=min(target['y0'],c[1]);target['y1']=max(target['y1'],c[3])
    good=[z for z in clusters if z['y1']-z['y0']>=1.8*h]
    if not good:return None
    z=max(good,key=lambda q:q['y1']-q['y0'])
    return {'kind':'nearby_axis_line','orientation':'vertical_dimension_line',
            'line_relative_px':[z['x0']-x,z['y0']-y,z['x1']-z['x0'],z['y1']-z['y0']],
            'line_length_px':z['y1']-z['y0']}


def numeric_line_evidence(ink, b):
    """Detect a local dimension line, including vertical integer dimensions.

    Integer-only text is promoted only when a long axis line is physically
    attached to its text box. Enclosed title-block values remain unpromoted.
    """
    import cv2
    import numpy as np
    vertical_ev=_vertical_dimension_line_evidence(ink,b)
    if vertical_ev:return vertical_ev
    x,y,X,Y=map(round,b); w=X-x; h=Y-y
    vertical=h>w*1.2
    if vertical:
        ink=ink.T; x,y,X,Y=y,x,Y,X; w,h=X-x,Y-y
    if h<5 or w<.90*h:return None
    pad=round(h*2); l=max(0,x-pad); top=max(0,y-pad)
    r=min(ink.shape[1],X+pad); bot=min(ink.shape[0],Y+pad)
    roi=np.ascontiguousarray(ink[top:bot,l:r]).copy()
    if not roi.size:return None
    # Preserve narrow edge strips: a dimension line may run immediately beside
    # or just inside the OCR box (common for rotated integer labels).
    xa=max(0,x-l+3); xb=min(roi.shape[1],X-l-3)
    ya=max(0,y-top+3); yb=min(roi.shape[0],Y-top-3)
    if xb>xa and yb>ya:roi[ya:yb,xa:xb]=0
    k=max(6,round(h*.65))
    lines=cv2.morphologyEx(roi,cv2.MORPH_OPEN,np.ones((1,k),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(lines)
    hs=[(int(xx+l-x),int(yy+top-y),int(ww),int(hh)) for xx,yy,ww,hh,_ in stats[1:]]
    # Reject enclosed table cells/basic-dimension frames.
    above=any(-2*h<=yy+hh<=.1*h and max(0,min(w,xx+ww)-max(0,xx))>=.65*w for xx,yy,ww,hh in hs)
    below=any(.9*h<=yy<=3*h and max(0,min(w,xx+ww)-max(0,xx))>=.65*w for xx,yy,ww,hh in hs)
    if above and below:
        vl=cv2.morphologyEx(roi,cv2.MORPH_OPEN,np.ones((k,1),np.uint8))
        _,_,vs,_=cv2.connectedComponentsWithStats(vl)
        sides=[(int(xx+l-x),int(yy+top-y),int(ww),int(hh)) for xx,yy,ww,hh,_ in vs[1:]]
        left=any(-2*h<=xx+ww<=.1*h and max(0,min(h,yy+hh)-max(0,yy))>=.8*h for xx,yy,ww,hh in sides)
        right=any(w-.1*h<=xx<=w+2*h and max(0,min(h,yy+hh)-max(0,yy))>=.8*h for xx,yy,ww,hh in sides)
        if left and right:return None
    for xx,yy,ww,hh,_ in stats[1:]:
        xx=int(xx+l-x); yy=int(yy+top-y); ww=int(ww); hh=int(hh)
        if ww<.65*h or hh>max(5,.22*h):continue
        aligned=(.12*h<=yy+hh/2<=.88*h and
                 (-.75*h<=xx-w<=1.0*h or -1.0*h<=xx+ww<=.75*h))
        parallel=(-.4*h<=yy-h<=.55*h or -.55*h<=yy+hh<=.15*h) and max(0,min(w,xx+ww)-max(0,xx))>=.45*w
        if aligned or parallel:
            return {'kind':'nearby_axis_line','orientation':'vertical_text' if vertical else 'horizontal_text',
                    'line_relative_px':[xx,yy,ww,hh],'line_length_px':ww}
    return None


def _reference_diameter_evidence(gray, b):
    """Look for a horizontal reference dimension centred on a vertical axis line."""
    import cv2
    import numpy as np
    x,y,X,Y=map(round,b); w=X-x; h=Y-y
    pad_x=max(7*h,220); pad_y=max(5*h,150)
    x0=max(0,x-pad_x); x1=min(gray.shape[1],X+round(.4*h))
    y0=max(0,y-pad_y); y1=min(gray.shape[0],Y+round(.8*h))
    roi=np.ascontiguousarray(gray[y0:y1,x0:x1])
    if not roi.size:return None
    bw=cv2.threshold(roi,175,255,cv2.THRESH_BINARY_INV)[1]
    hkernel=max(35,round(1.8*h))
    hor=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((1,hkernel),np.uint8))
    _,_,hs,_=cv2.connectedComponentsWithStats(hor)
    horizontal=[]
    for xx,yy,ww,hh,area in hs[1:]:
        gy=y0+int(yy)
        if abs(gy-Y)>max(12,.45*h) or ww<1.8*h or hh>max(5,.16*h):continue
        horizontal.append((x0+int(xx),gy,x0+int(xx+ww)))
    if not horizontal:return None
    vk=max(25,round(1.2*h))
    ver=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((vk,1),np.uint8))
    _,_,vs,_=cv2.connectedComponentsWithStats(ver)
    vertical=[]
    for xx,yy,ww,hh,area in vs[1:]:
        gx=x0+int(xx); gy=y0+int(yy)
        if ww>max(5,.18*h) or hh<1.1*h:continue
        if any(gx>=lx-4 and gx<=rx+4 and gy<=ly+max(8,.3*h) and gy+hh>=ly-max(8,.3*h)
               for lx,ly,rx in horizontal):
            vertical.append((gx,gy,gy+hh))
    for lx,ly,rx in horizontal:
        ends=sorted({v[0] for v in vertical if lx-4<=v[0]<=rx+4})
        for a_i,left in enumerate(ends):
            for right in ends[a_i+1:]:
                span=right-left
                if span<1.6*h:continue
                mid=(left+right)/2
                # A centreline (often dashed) between the extension lines is
                # evidence that this is a diameter-direction measurement.
                cy0=max(0,ly-round(5.5*h));cy1=max(0,ly-round(1.8*h))
                if cy1<=cy0:continue
                xa=max(0,round(mid)-2);xb=min(gray.shape[1],round(mid)+3)
                col=gray[cy0:cy1,xa:xb]
                if col.size and float(np.count_nonzero(col<175))/col.size>=.02:
                    return {'kind':'diameter_direction_reference','dimension_line_px':[left,ly,right,ly],
                            'centerline_x':mid,'human_confirmed':False}
    return None



def _area(b):
    return max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])


def _intersection(a, b):
    return max(0.0, min(a[2],b[2])-max(a[0],b[0])) * max(0.0, min(a[3],b[3])-max(a[1],b[1]))


def _mark_duplicate_fragments(groups):
    """Suppress only a shorter OCR text fully contained in a highly-overlapping box."""
    for i, a in enumerate(groups):
        if a.get('routing') in ('metadata','notes') or not valid_box(a.get('bbox_px')):
            continue
        ta = re.sub(r'[^A-Z0-9]+', '', a.get('assembled_text','').upper())
        if len(ta) < 8 and not (ta.isdigit() and len(ta) >= 2):
            continue
        for j, b in enumerate(groups):
            if i == j or b.get('routing') in ('metadata','notes') or not valid_box(b.get('bbox_px')):
                continue
            tb = re.sub(r'[^A-Z0-9]+', '', b.get('assembled_text','').upper())
            numeric_fragment = ta.isdigit() and tb.isdigit() and len(tb) == 1 and tb in ta
            if (len(tb) < 8 and not numeric_fragment) or len(tb) >= len(ta) or tb not in ta:
                continue
            denom = min(_area(a['bbox_px']), _area(b['bbox_px']))
            if denom <= 0 or _intersection(a['bbox_px'], b['bbox_px']) / denom < (.85 if numeric_fragment else .72):
                continue
            b['region_type'] = 'duplicate_fragment'
            b['region_name'] = None
            b['region_reason'] = f"与完整标注 {a['group_id']} 高度重叠，且文字为其子串；作为OCR重复片段排除"
            b['routing'] = 'metadata'
            b['duplicate_of'] = a['group_id']
            b['source_review_reasons'] = list(b.get('review_reasons', []))
            b['review_reasons'] = []
    return groups


def _mark_border_grid_labels(groups, size):
    """Detect repeated one-character drawing-grid labels along page edges."""
    w, h = size
    chars = []
    for g in groups:
        if g.get('region_type') not in ('unresolved','other_metadata') or not valid_box(g.get('bbox_px')):
            continue
        t = g.get('assembled_text','').strip()
        if re.fullmatch(r'[A-Z]', t, re.I) or re.fullmatch(r'\d', t):
            b = g['bbox_px']
            chars.append((g, t.upper(), (b[0]+b[2])/2, (b[1]+b[3])/2))
    marked = set()
    # Top and bottom coordinate numbers: repeated digits on one horizontal band.
    for side in ('top','bottom'):
        band = [x for x in chars if (x[3] < .065*h if side=='top' else x[3] > .935*h) and x[1].isdigit()]
        if len(band) >= 3 and max(x[2] for x in band)-min(x[2] for x in band) > .25*w:
            marked.update(id(x[0]) for x in band)
    # Left and right grid letters: repeated letters in one vertical column.
    for side in ('left','right'):
        band = [x for x in chars if (.0 < x[2] < .18*w if side=='left' else .82*w < x[2] < w) and .05*h < x[3] < .95*h and x[1].isalpha()]
        band.sort(key=lambda x:x[2])
        clusters=[]
        for item in band:
            if not clusters or abs(item[2]-clusters[-1][-1][2]) > .025*w:
                clusters.append([item])
            else:
                clusters[-1].append(item)
        for cluster in clusters:
            ys=[x[3] for x in cluster]
            if len(cluster)>=3 and max(ys)-min(ys)>.25*h:
                marked.update(id(x[0]) for x in cluster)
    for g,_,_,_ in chars:
        if id(g) in marked:
            g['region_type']='drawing_border';g['region_name']='图框分区标记'
            g['region_reason']='重复排列在图框边缘的分区字母/数字，不作为尺寸候选'
            g['routing']='metadata'
    return groups


def _mark_title_block_values(groups, size):
    """Treat a cluster of unresolved non-dimensional text in the lower-right title-block area as metadata."""
    w,h=size
    candidates=[]
    for g in groups:
        if g.get('region_type')!='unresolved' or not valid_box(g.get('bbox_px')):
            continue
        t=g.get('assembled_text','').strip()
        if re.search(r'\d+[.,]\d+|[ØΦ⌀R±°]|\d+\s*[xX×]',t):
            continue
        b=g['bbox_px'];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
        if cx>.62*w and cy>.80*h:
            candidates.append(g)
    if len(candidates)>=3:
        for g in candidates:
            g['region_type']='title_revision';g['region_name']='右下标题栏信息区'
            g['region_reason']='位于右下角标题栏信息集中区，非尺寸标注'
            g['routing']='metadata'
    return groups

def classify(data, profile_name=None, *, image=None, geometry=None):
    if data.get('module_version')!='V1.4.5-B' or not isinstance(data.get('groups'),list):
        raise ValueError('请输入 V1.4.5-B 的 assembly_result.json')
    size=data.get('image_size_px')
    if not isinstance(size,list) or len(size)!=2 or any(not isinstance(v,(int,float)) or v<=0 for v in size): raise ValueError('缺少有效图像尺寸')
    if profile_name is not None: raise ValueError("不支持图纸专用模板，请使用通用识别")
    ink=None; gray=None
    if image is not None:
        import numpy as np
        from PIL import ImageOps
        if list(image.size)!=size: raise ValueError('区域分类图像与文字坐标不一致')
        gray=np.asarray(ImageOps.grayscale(image))
        ink=(gray<170).astype('uint8')
    if geometry is not None and geometry.get('image_size_px')!=size: raise ValueError('几何坐标尺寸不符')
    shapes=[s.get('bbox_px') for k in ('markers','frames') for s in (geometry or {}).get(k,[]) if valid_box(s.get('bbox_px'))]
    groups=[]; evidence=[]
    integer_evidence = {}
    if ink is not None:
        for source_group in data['groups']:
            raw_text=source_group.get('assembled_text','').strip()
            raw_box=source_group.get('bbox_px')
            if not re.fullmatch(r'[1-9]\d*',raw_text) or not valid_box(raw_box):
                continue
            ev=numeric_line_evidence(ink,raw_box)
            if ev:
                integer_evidence[source_group['group_id']]=ev
    for g in data['groups']:
        t=g['assembled_text']; b=g.get('bbox_px'); region=None; reason=''; name=None
        if not valid_box(b) or b[0]<-1 or b[1]<-1 or b[2]>size[0]+1 or b[3]>size[1]+1:
            region='boundary_review'; reason='无有效页内坐标'
        if region is None:
            if is_view(t): region='view_label'; reason='明确的视图标题或带SCALE的比例'
            elif re.fullmatch(r'L\s+(?:Ra|Rz|Rt|Rq)\s*\d+(?:[.,]\d+)?\s*(?:[μµu]m)?',t,re.I):
                # Preserve an explicit roughness annotation as evidence.
                from engineering_rules import parse_annotation
                parsed=parse_annotation(t,context='roughness')
                g=dict(g,rule_result=parsed,status='candidate')
                region='dimension_candidate'; name='带L标记的粗糙度'
                reason='明确的L前缀全局粗糙度要求，保留为独立候选'
            elif note_kind(t): region='technical_note'; reason='明确的技术说明关键词'
            elif metadata_label(t): region='other_metadata'; reason='明确的标题栏字段或图幅标签'
            elif re.fullmatch(r'(?:WENN\s*NICHT\s*ANDERS\s*DEFINIERT|OBERFL[AÄ]CHEN[A-ZÄÖÜ]+|ENTGRATEN|UND\s*SCHARFE|KANTEN|BRECHEN|TOLERANZEN|WINKEL|LINEAR\s*:\s*[+−-].*)\s*[:.]?',t,re.I):
                region='technical_note'; reason='明确的德语技术要求字段'
            elif re.fullmatch(r'(?:\d+\s*[xX×]\s*)?M\s*\d+(?:[.,]\d+)?Gewinde\s+durchgehend',t,re.I):
                from engineering_rules import parse_annotation
                fixed=re.sub(r'(?<=\d)(?=Gewinde)', ' ',t,flags=re.I)
                parsed=parse_annotation(fixed,context='dimension',unit=data.get('unit_hint'))
                if parsed['status']=='parsed':
                    old=list(g.get('review_reasons',[]))
                    keep=[r for r in old if r not in ('未覆盖的标注语法','需先确认文字属于尺寸标注，而非编号、标题栏或其他文本')]
                    g=dict(g,rule_result=parsed,status='candidate',source_review_reasons=old,review_reasons=keep)
                    region='dimension_candidate'; reason='明确的贯通螺纹语法，空格规范化；保留原始OCR文字'
            elif re.fullmatch(r'0+(?:[.,]0+)?',t.strip()) and not any(fraction(b,z)>.6 for z in shapes):
                region='other_metadata'; name='零点或偏差片段'; reason='独立零值不是可测长度；原始证据保留，允许复杂标注模块组合为偏差'
            elif image is not None and re.match(r'^0\d',t.strip()) and valid_box(b):
                # OCR may read the slashed Ø glyph as 0. Recover only when the
                # first glyph itself contains the diagonal stroke in the source image.
                from engineering_rules import _section_details; _diameter_glyph = _section_details()._diameter_glyph
                if _diameter_glyph(gray,b):
                    from engineering_rules import parse_annotation
                    parsed=parse_annotation('Ø'+t.strip()[1:],context='dimension',unit=data.get('unit_hint'))
                    if parsed.get('value') is not None and parsed.get('status')=='parsed' and parsed.get('type') == '直径' and re.fullmatch(r'\d+(?:\.\d+)?', str(parsed['value'])) and float(parsed['value']) > 0:
                        parsed.update(raw_text=t,recovered_symbol='Ø',status='review',
                                      review_reasons=list(parsed.get('review_reasons',[]))+[
                                          '首字符OCR读作0，但原图首字符存在Ø斜线图形证据；按Ø候选恢复，需核对原图'])
                        g=dict(g,rule_result=parsed,status='review')
                        region='dimension_candidate'; name='直径尺寸候选'
                        reason='首字符斜线图形支持Ø，恢复直径语义并保留原始OCR文字'
            elif (ink is not None and g.get('status')=='review' and
                  re.fullmatch(r'\d+[.,]\d+',t.strip()) and
                  not any(fraction(b,z)>.5 for z in shapes)):
                ev=numeric_line_evidence(ink,b)
                if ev:
                    from engineering_rules import parse_annotation
                    parsed=parse_annotation(t,context='dimension',unit=data.get('unit_hint'))
                    if parsed['status']=='parsed' and parsed.get('value') is not None:
                        old=list(g.get('review_reasons',[]))
                        keep=[r for r in old if r!='需先确认文字属于尺寸标注，而非编号、标题栏或其他文本']
                        g=dict(g,rule_result=parsed,status='candidate',source_review_reasons=old,
                               geometry_evidence=ev,review_reasons=keep)
                        region='dimension_candidate'; reason='小数标注与邻近尺寸线相符，已提升为尺寸候选'
            elif image is not None and g.get('group_id') in integer_evidence:
                # Bare integers are admitted only with a nearby long dimension
                # line. The title-block region was screened above.
                from engineering_rules import parse_annotation
                ev=integer_evidence[g['group_id']]
                parsed=parse_annotation(t,context='dimension',unit=data.get('unit_hint'))
                if parsed.get('status')=='parsed' and parsed.get('value') is not None:
                    parsed['geometry_evidence']=ev
                    if g.get('status')=='review':
                        parsed['status']='review'
                        parsed['review_reasons']=list(parsed.get('review_reasons',[]))+[
                            '整数尺寸依据邻近尺寸线提升为候选，仍需核对原图']
                    g=dict(g,rule_result=parsed,status='review' if g.get('status')=='review' else 'candidate')
                    region='dimension_candidate'; name='尺寸线关联候选'
                    reason='整数文字与邻近尺寸线相符，保留为尺寸候选'
            if region is None:
                # Explicit dimension grammar remains a candidate even when OCR
                # confidence is low. Preserve the original review flag/reasons.
                from engineering_rules import _section_rule_batch_test; classify_syntax = _section_rule_batch_test().classify
                from engineering_rules import parse_annotation
                context_hint,_=classify_syntax(t)
                if context_hint=='dimension':
                    parsed=parse_annotation(t,context='dimension',unit=data.get('unit_hint'))
                    if parsed.get('value') is not None and parsed.get('type')!='待确认':
                        old_reasons=list(g.get('review_reasons',[]))
                        if parsed.get('reference') and image is not None:
                            ref_ev=_reference_diameter_evidence(gray,b)
                            if ref_ev:
                                parsed.update(type='直径',
                                              feature='直径方向参考尺寸',
                                              reference=True,reference_kind='diameter_direction',
                                              display_value=t,geometry_evidence=ref_ev)
                        parsed['raw_text']=t
                        if g.get('status')=='review' or old_reasons:
                            parsed['status']='review'
                            parsed['review_reasons']=list(dict.fromkeys(
                                parsed.get('review_reasons',[])+old_reasons+
                                ['原始OCR标记待复核；语法可解析，保留为尺寸候选']))
                        g=dict(g,rule_result=parsed,status='review' if parsed.get('status')=='review' else 'candidate')
                        region='dimension_candidate'; reason='明确尺寸语法已提升为候选；OCR复核状态仍保留'
            if region is None and g.get('status')=='candidate': region='dimension_candidate'; reason='仅符合工程标注语法，未验证被测对象'
            elif region is None and g.get('status')=='excluded': region='other_metadata'; reason='上游已排除，保留原始证据'
            elif region is None: region='unresolved'; reason='需几何/语义证据；不将纯数字直接判为尺寸或编号'
        route={'title_revision':'metadata','drawing_border':'metadata','view_label':'metadata','other_metadata':'metadata',
               'duplicate_fragment':'metadata','technical_note':'notes','dimension_candidate':'candidate','unresolved':'review','boundary_review':'review'}[region]
        # Strong technical note phrases are retained as evidence even if in a metadata region.
        nk=note_kind(t) if region not in ('title_revision','drawing_border') else None
        if nk: evidence.append({'group_id':g['group_id'],'kind':nk,'text':t,'bbox_px':b})
        groups.append(dict(g,region_type=region,region_name=name,region_reason=reason,routing=route))
    groups=_mark_border_grid_labels(groups,size)
    groups=_mark_title_block_values(groups,size)
    groups=_mark_duplicate_fragments(groups)
    ids=[g['group_id'] for g in groups]
    lines=[i for g in groups for i in g['source_line_ids']]
    if len(ids)!=len(set(ids)) or len(lines)!=len(set(lines)) or len(lines)!=data['input_line_count']:
        raise ValueError('输入组ID或原始行完整性校验失败')
    units=sorted({e['kind'][5:] for e in evidence if e['kind'] in ('unit_mm','unit_in')})
    return {**{k:v for k,v in data.items() if k!='groups'},'region_version':VERSION,
            'profile':None,'profile_regions':[],
            'region_counts':dict(Counter(g['region_type'] for g in groups)),
            'routing_counts':dict(Counter(g['routing'] for g in groups)),
            'unit_evidence':units,'technical_evidence':evidence,'groups':groups}

def overlay(result, image_path, dest):
    from PIL import Image, ImageDraw
    with Image.open(image_path) as src:
        if list(src.size)!=result['image_size_px']: raise ValueError('检查图尺寸与输入坐标不一致')
        im=src.convert('RGB')
    draw=ImageDraw.Draw(im)
    colors={'metadata':'#888888','notes':'#d97706','candidate':'#15803d','review':'#2563eb'}
    width=max(1,round(max(im.size)/1300))
    for g in result['groups']:
        if valid_box(g.get('bbox_px')): draw.rectangle(g['bbox_px'],outline=colors[g['routing']],width=width)
    for k,n,b in result['profile_regions']: draw.rectangle(b,outline='#d946ef',width=width*2)
    im.save(dest)






# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 table_regions.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_table_regions():
    """C12.19: suppress text inside actual ruled table cells; no drawing names or answers.
Use original pixels, keep coordinate system. No blanket page-edge masking.
"""
    import cv2
    import numpy as np
    import re

    VERSION='C12.19'

    class TableRegions(list):
        pass
    def bbox(row):
        b=row.get('bbox_px')
        if isinstance(b,(list,tuple)) and len(b)==4:
            try:
                b=tuple(float(x) for x in b)
                if all(np.isfinite(b)) and b[2]>b[0] and b[3]>b[1]:return b
            except (ValueError,TypeError):pass
        return None

    def contains(c,b):
        x,y,X,Y=b; a,d,A,D=c
        area=(X-x)*(Y-y)
        return max(0,min(A,X)-max(a,x))*max(0,min(D,Y)-max(d,y)) >= .80*area

    def _detect_table_cells(image):
        a=np.asarray(image.convert('L') if hasattr(image,'convert') else image)
        if a.ndim==3:a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        H,W=a.shape; scale=min(1.,2400/max(H,W)); g=cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else a
        h,w=g.shape
        # Faint vector rules need a sensitive threshold; morphology removes glyphs.
        ink=(g<242).astype('uint8')*255
        horiz=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(18,round(w*.021)),1)))
        vert=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(15,round(h*.012)))))
        grid=cv2.dilate(cv2.bitwise_or(horiz,vert),np.ones((3,3),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(255-grid,8)
        cells=[]
        for x,y,cw,ch,area in stats[1:]:
            if x==0 or y==0 or x+cw>=w or y+ch>=h:continue
            if cw<max(12,w*.012) or ch<max(7,h*.003) or area<.88*cw*ch or cw*ch>.18*w*h:continue
            cells.append((int(x),int(y),int(x+cw),int(y+ch)))
        # Only groups of neighboring cells sharing grid boundaries count as tables.
        # Single rectangular part contours / tolerance frames do not qualify.
        parents=list(range(len(cells)))
        def find(i):
            while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
            return i
        def join(i,j):parents[find(i)]=find(j)
        for i,(x,y,X,Y) in enumerate(cells):
            for j in range(i):
                a,b,A,B=cells[j]
                hx=min(X,A)-max(x,a);vy=min(Y,B)-max(y,b)
                if (min(abs(X-a),abs(A-x))<=8 and vy>=.55*min(Y-y,B-b)) or (min(abs(Y-b),abs(B-y))<=8 and hx>=.55*min(X-x,A-a)):join(i,j)
        groups={}
        for i,c in enumerate(cells):groups.setdefault(find(i),[]).append(c)
        out=[]
        for cs in groups.values():
            if len(cs)<10:continue
            # Require multiple rows and columns, not a long chain of control-frame cells.
            rows=len({round(c[1]/8) for c in cs});cols=len({round(c[0]/8) for c in cs})
            if rows<3 or cols<2:continue
            for x,y,X,Y in cs:
                # Do not mask merged drawing cells or other large content blocks.
                if (X-x)*(Y-y)>.065*w*h or Y-y>.15*h:continue
                out.append([round((x-2)/scale,2),round((y-2)/scale,2),round((X+2)/scale,2),round((Y+2)/scale,2)])
        return out

    import threading
    import weakref
    table_runtime=threading.local()
    def clear_table_cache():
        table_runtime.entry=None;table_runtime.active=None;table_runtime.hits=0;table_runtime.misses=0
    def begin_table_cache(image):
        clear_table_cache();table_runtime.active=weakref.ref(image)
    def table_cache_stats():
        return {'hits':getattr(table_runtime,'hits',0),'misses':getattr(table_runtime,'misses',0)}
    def find_tables(image,lines=()):
        # Pipeline uses the same unmodified original PIL page throughout.
        # Candidate/header-dependent exceptions are recomputed every time.
        entry=getattr(table_runtime,'entry',None)
        if entry is not None and entry[0]() is image:
            out=[list(c) for c in entry[1]]
            table_runtime.hits=getattr(table_runtime,'hits',0)+1
        else:
            out=_detect_table_cells(image)
            table_runtime.misses=getattr(table_runtime,'misses',0)+1
            active=getattr(table_runtime,'active',None)
            if active is not None and active() is image:
                table_runtime.entry=(weakref.ref(image),tuple(tuple(c) for c in out))
        # E.g. general roughness specified in a title-block cell is a real technical requirement.
        # Preserve only explicitly labelled Ra/Rz or a general surface-finish heading.
        result=TableRegions(out)
        # The project previously accepted explicitly designated general roughness in
        # the drawing title area (E). Do not exempt roughness values in arbitrary tables.
        headers=[bbox(r) for r in lines if re.search(r'general\s*surface\s*finish|general\s*roughness|generell\s*ytstruktur|通用粗糙度|未注粗糙度',str(r.get('text','')),re.I) and bbox(r)]
        result.general_roughness_cells=[c for c in out if any(contains(c,b) for b in headers)]
        return result

    def in_table(row,regions):
        b=bbox(row)
        if not b:return False
        text=' '.join(str(x) for x in row.get('raw_texts',[])) or str(row.get('text',row.get('assembled_text','')))
        # No broad exception for number-like strings; actual roughness callouts only.
        if any(contains(c,b) for c in getattr(regions,'general_roughness_cells',[])):
            if re.fullmatch(r'\s*(?:[LU]\s*)?R[azq]\s*\d+(?:[.,]\d+)?\s*',text,re.I):return False
            p=row.get('parsed') or {}
            if p.get('type')=='表面粗糙度' and re.search(r'\bR[azq]\s*\d',text,re.I):return False
        # Some OCR groups span neighboring columns; avoid letting a table row through
        # merely because its text crosses a narrow grid line.
        if any(contains(c,b) for c in regions):return True
        x,y,X,Y=b
        return sum(max(0,min(X,c[2])-max(x,c[0]))*max(0,min(Y,c[3])-max(y,c[1])) for c in regions) >= .80*(X-x)*(Y-y)

    def filter_rows(data,regions):
        from collections import Counter
        removed=[]; kept=[]
        for row in data.get('items',[]):
            if in_table(row,regions):removed.append(row)
            else:kept.append(row)
        data['items']=kept
        data['table_exclusions']=[{'id':r.get('id'),'bbox_px':r.get('bbox_px'),'raw_texts':r.get('raw_texts'),'parsed':r.get('parsed'),'reason':'封闭多行多列表格单元格'} for r in removed]
        counts=data.setdefault('counts',{});counts['total']=len(kept);counts['reference']=sum(r.get('inspection_role')=='reference' for r in kept);counts['source_numbers']=sum(r.get('source_number') is not None for r in kept)
        for k in set(r.get('review_state','未复核') for r in kept+removed):counts.pop(k,None)
        counts.update(Counter(r.get('review_state','未复核') for r in kept))
        return len(removed)
    return _MergedNamespace(**locals())


# ===== 原 output_scope.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_output_scope():
    """Output-only scope: keep context for unit/geometry decisions, exclude non-measurement notes.
No file names, fixed drawing values or reference answers are used.
"""
    import re, json, unicodedata
    from pathlib import Path
    from collections import Counter
    bbox = _section_table_regions().bbox; contains = _section_table_regions().contains; find_tables = _section_table_regions().find_tables

    def normalize(s):
        return unicodedata.normalize('NFKC',str(s)).casefold().replace('−','-')

    # Explicit marking and material requirements, not part geometry. Avoid generic
    # depth/height/edge/roughness keywords that also describe valid geometry.
    MATERIAL=re.compile(r'硬度|孔隙率|气孔率|\bhardness\b|\bporosity\b|\bh[aä]rte\b|\b(?:hbw|hvr|hrc|hrb)\b',re.I)

    def read_lines(root,size):
        root=Path(root); out=[]
        for path in [root/'pdf'/'text_layer.json',*root.glob('ocr/*/ocr_result.json')]:
            if not path.is_file():continue
            d=json.loads(path.read_text(encoding='utf-8-sig'))
            if list(d.get('image_size_px',[]))!=list(size):continue
            out.extend(r for r in d.get('lines',[]) if bbox(r))
        return out

    def table_hit(b,regions):
        if any(contains(c,b) for c in regions):return True
        x,y,X,Y=b; return sum(max(0,min(X,c[2])-max(x,c[0]))*max(0,min(Y,c[3])-max(y,c[1])) for c in regions)>=.80*(X-x)*(Y-y)

    def apply(data,image,root):
        lines=read_lines(root,data.get('image_size_px',[])); regions=find_tables(image,lines)
        kept=[]; removed=[]
        for row in data.get('items',[]):
            b=bbox(row); p=row.get('parsed') or {}; kind=str(p.get('type',''))
            raw=normalize(' '.join(str(t) for t in row.get('raw_texts',[])))
            desc=normalize(row.get('description','')); reason=None
            if b and table_hit(b,regions):reason='表格内标注不作为检测输出'
            # Material notes are unambiguously out of scope. Marking dimensions are not
            # globally removed: reference decisions differ between drawings.
            elif kind in ('硬度','孔隙率','气孔率') or MATERIAL.search(raw+' '+desc):
                reason='材料性能说明不作为尺寸输出'
            elif b and kind in ('长度','距离','高度','深度','厚度','待确认'):
                for l in lines:
                    if not contains(bbox(l),b):continue
                    text=normalize(l.get('text',''))
                    if MATERIAL.search(text):
                        reason='对应文字行属于材料说明';break
            if reason:removed.append({'id':row.get('id'),'reason':reason,'item':row})
            else:kept.append(row)
        if removed:
            data['items']=kept; data.setdefault('output_scope_exclusions',[]).extend(removed)
            counts=data.setdefault('counts',{});counts['total']=len(kept);counts['reference']=sum(r.get('inspection_role')=='reference' for r in kept);counts['source_numbers']=sum(r.get('source_number') is not None for r in kept)
            for k in {r.get('review_state','未复核') for r in kept+[x['item'] for x in removed]}:counts.pop(k,None)
            counts.update(Counter(r.get('review_state','未复核') for r in kept))
        return removed
    return _MergedNamespace(**locals())
