# -*- coding: utf-8 -*-
"""V1.4.5: deterministic mechanical annotation parsing (standard library only).
Input is one already-associated annotation, NOT an arbitrary OCR line or whole page.
Run --self-test or interactive mode. No cloud calls or changes to existing files.
"""
import argparse
import json
import re
from decimal import Decimal
from pathlib import Path
from datetime import datetime

VERSION = 'V1.4.5'
N = r'(?:\d+(?:\.\d+)?|\.\d+)'
S = r'[+-]?' + N
GDT = {'⌖':'位置度','⏥':'平面度','⏤':'直线度','○':'圆度','⌭':'圆柱度',
       '∥':'平行度','⟂':'垂直度','⊥':'垂直度','∠':'倾斜度','◎':'同轴度/同心度',
       '⌒':'线轮廓度','⌓':'面轮廓度','↗':'圆跳动','⌰':'全跳动','⌯':'对称度'}


def normalize(raw):
    # Do not use NFKC: it destroys circled modifiers such as Ⓜ.
    table = str.maketrans('０１２３４５６７８９．，＋－−／：ｘＸ', '0123456789.,+--/:xX')
    s = raw.translate(table).replace('（','(').replace('）',')').strip()
    # Parenthesized deviation pair with an explicit signed first value: preserve separator.
    s = re.sub(r'\(([+-]\d+(?:[.,]\d+)?)\s*,\s*([+-]?\d+(?:[.,]\d+)?)\)', r'(\1/\2)', s)
    s = re.sub(r'(?<=\d),(?=\d)', '.', s)
    s = re.sub(r'[Φφ⌀∅]', 'Ø', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def display_fields(p):
    """UI/export formatting only; keep parsed numeric values and type untouched."""
    t=p.get('type');v=p.get('display_value') or p.get('value')
    label='参考直径' if p.get('reference_kind')=='diameter_direction' else ('距离' if t=='坐标尺寸' else '角度' if t=='角度（理论正确尺寸）' else t)
    if p.get('reference') and label in ('距离','长度','宽度','高度','厚度','深度','直径','半径','角度'):
        label='参考'+label
    if v is None:return label,v
    v=str(v)
    if t in ('角度','角度（理论正确尺寸）') and not v.endswith(('°','°)')):v+='°'
    if t=='角度' and p.get('reference') and re.fullmatch(r'\d+(?:\.\d+)?°',v):v='('+v+')'
    if (t=='直径' and not p.get('reference')) or (t in GDT.values() and p.get('zone')=='diameter'):
        if not v.startswith(('Ø','⌀','Φ','φ')):v='Ø'+v
    if t=='半径' and not v.startswith('R'):v='R'+v
    if p.get('fit') and t in ('直径','半径','长度','宽度','高度','厚度','坐标尺寸') and not v.endswith(' '+p['fit']):v+=' '+p['fit']
    return label,v


def describe(d):
    if d['status'] == 'excluded':
        return '非检测尺寸，不进入尺寸表。'
    if d['type'] == '待确认':
        return '标注含义尚未确认，请核对原图。'
    name = d['type']
    val = d['value'] or ''
    unit = d['unit'] or ''
    u = (' ' + unit) if unit else ''
    if unit == '°' or val.endswith('°'):
        u = '°' if not val.endswith('°') else ''
    feature = d['feature'] or name
    if d['reference']:
        feature = '参考' + feature
    if d['basic']:
        feature = '理论正确' + feature
    if d['limit_mode'] == 'range':
        out = f'{feature}应在{d["lower_limit"]}至{d["upper_limit"]}{u}之间'
    elif d['limit_mode'] in ('max','min'):
        out = f'{feature}不得{"大" if d["limit_mode"]=="max" else "小"}于{val}{u}'
    elif name in GDT.values():
        datum = '相对于基准' + '、'.join(d['datums']) + '的' if d['datums'] else ''
        out = f'{datum}{feature}公差为{val}{u}'
        if d['modifiers']:
            labels = {'CZ':'公共公差带','Ⓜ':'最大实体要求','Ⓛ':'最小实体要求','Ⓡ':'可逆要求'}
            out += '，采用' + '、'.join(labels[m] for m in d['modifiers'])
    elif name == '螺纹':
        out = f'{feature}规格为{val}' + ('，贯通' if d['through'] else '')
    elif name == '表面粗糙度':
        scope = d.get('feature')
        out = f'{scope}为{val}{u}' if scope else f'该表面的粗糙度参数为{val}{u}'
    elif name == '倒角':
        out = f'{feature}尺寸为{val}'
    else:
        out = f'{feature}为{val}{u}'
    if d['quantity'] is not None:
        out = f'共{d["quantity"]}处，' + out
    if d['fit']:
        out += f'，公差带代号为{d["fit"]}'
    hi, lo = d['upper_deviation'], d['lower_deviation']
    if hi is not None and lo is not None:
        if Decimal(hi) == -Decimal(lo) and Decimal(hi) > 0:
            out += f'，公差为±{hi.lstrip("+")}{u}'
        else:
            out += f'，上偏差为{hi}{u}，下偏差为{lo}{u}'
    return out + '。'


def parse_annotation(raw, *, context='unknown', feature=None, unit=None):
    """context: unknown, dimension, roughness, gdt, metadata, note, marker.
    dimension means the source has already been verified as a dimension annotation.
    feature/unit are supplied by upstream evidence, never inferred from position alone.
    Use | between confirmed GDT cells; use / between explicit deviations.
    """
    if context not in {'unknown','dimension','roughness','gdt','metadata','note','marker'}:
        raise ValueError('invalid context')
    s = normalize(raw)
    d = dict(raw_text=raw, normalized_text=s, context=context, type='待确认', value=None,
             unit=unit, feature=feature, quantity=None, fit=None, upper_deviation=None,
             lower_deviation=None, lower_limit=None, upper_limit=None, limit_mode=None,
             reference=False, basic=False, datums=[], modifiers=[], through=False, display_value=None,
             status='parsed', review_reasons=[])
    def review(reason):
        d['review_reasons'].append(reason)
        d['status'] = 'review'
    def done():
        d['description'] = describe(d)
        if d['status']=='review' and d['type']!='待确认':
            d['description'] += '【待复核】'
        return d
    if context in {'metadata','marker','note'} or re.fullmatch(r'(?:(?:SCALE|比例)\s*)?\d+\s*:\s*\d+',s,re.I) or re.fullmatch(r'(?:SECTION|DETAIL|VIEW|SCHNITT)\s+[A-Z](?:\s*-\s*[A-Z])?',s,re.I):
        d['status']='excluded' if context != 'note' else 'review'
        if context == 'note': review('技术要求需单独分类，不能直接作为尺寸或直接丢弃')
        return done()
    if context == 'gdt':
        parts = [p.strip() for p in s.split('|')]
        if len(parts)<2 or parts[0] not in GDT:
            review('形位公差特征符号或完整框格缺失'); return done()
        m = re.fullmatch(r'(Ø\s*)?('+N+r')\s*((?:(?:CZ|Ⓜ|Ⓛ|Ⓡ)\s*)*)',parts[1])
        if not m:
            review('公差值或修饰符无法安全解析'); return done()
        d.update(type=GDT[parts[0]],value=('Ø' if m[1] else '')+m[2],modifiers=re.findall(r'CZ|Ⓜ|Ⓛ|Ⓡ',m[3]),unit=unit)
        for p in parts[2:]:
            if re.fullmatch(r'[A-Z](?:[A-Z0-9]*)(?:Ⓜ|Ⓛ|Ⓡ)?(?:-[A-Z][A-Z0-9]*(?:Ⓜ|Ⓛ|Ⓡ)?)?',p): d['datums'].append(p)
            else: review('基准格式需核对：'+p)
        if d['type']=='同轴度/同心度': review('需结合被控要素与图纸适用标准确定具体类别')
        if d['type'] in {'平面度','直线度','圆度','圆柱度'} and d['datums']: review('形状公差与基准组合异常')
        return done()
    m = re.fullmatch(r'(L\s+)?(Ra|Rz|Rt|Rq)\s*('+N+r')\s*(?:[μµu]m)?',s,re.I)
    if m:
        # Preserve the explicit L mark; do not infer a global scope.
        mark = 'L' if m[1] else None
        scope = feature
        d.update(type='表面粗糙度',
                 value=m[2][0].upper()+m[2][1:].lower()+' '+m[3],
                 unit='μm', feature=scope, annotation_mark=mark)
        return done()
    if context == 'roughness':
        review('裸数字粗糙度需依据图纸标准或说明确认参数，不能默认Ra'); return done()
    if context != 'dimension':
        review('需先确认文字属于尺寸标注，而非编号、标题栏或其他文本'); return done()
    # reference/basic dimensions only when the entire annotation is enclosed
    if s.startswith('(') and s.endswith(')'):
        d['reference']=True
        d['display_value']=str(raw).strip()
        s=s[1:-1].strip()
    if s.startswith('[') and s.endswith(']'):
        d['basic']=True; s=s[1:-1].strip()  # brackets are a transcription of confirmed rectangular frame
    if re.match(r'^\d+\s*[xX×]\s*0\d',s):
        review('疑似OCR将直径符号识别为0，禁止自动改写'); return done()
    q = re.match(r'^(\d+)\s*[xX×]\s*(?=(?:S?Ø|SR|R|M|⌴|⌵))',s,re.I)
    if q:
        d['quantity']=int(q[1]); s=s[q.end():].strip()
        if d['quantity']<=0: review('数量应为正整数')
    # Compound holes need actual depth/counterbore evidence and component association.
    if re.search(r'[↧⌴⌵]|\bV\b',s) or re.search(r'Ø\s*'+N+r'\s+'+N,s):
        review('复合孔或深度标注需要拆分并保留关联，不能按单一尺寸处理'); return done()
    m=re.fullmatch(r'M\s*('+N+r')(?:\s*[xX×]\s*('+N+r'))?(?:\s*-\s*([0-9]+[A-Za-z][A-Za-z0-9]*))?(?:\s+(THRU|THROUGH|Gewinde durchgehend|贯通))?',s,re.I)
    if m:
        v='M'+m[1]+('×'+m[2] if m[2] else '')+('-'+m[3] if m[3] else '')
        d.update(type='螺纹',value=v,through=bool(m[4]),unit=None); return done()
    m=re.fullmatch(r'('+N+r')\s*[xX×]\s*('+N+r')\s*°\s*(.*)',s)
    if m:
        d.update(type='倒角',value=m[1]+'×'+m[2]+'°')
        if m[3]:
            # Do not assume a tolerance applies to the linear leg or angle.
            review('倒角附加偏差需确认作用于长度还是角度：'+m[3])
        return done()
    m=re.fullmatch(r'('+N+r')\s*[~～–—-]\s*('+N+r')',s)
    if m:
        a,b=m.groups(); d.update(type='长度',limit_mode='range',value=a+'–'+b,lower_limit=a,upper_limit=b)
        if Decimal(a)>Decimal(b): review('范围上下限顺序异常')
        return done()
    # Explicit stacked limits are provided by upstream as upper/lower with newline.
    if '\n' in raw and re.fullmatch(N+r'\s+'+N,s):
        a,b=s.split(); d.update(type='长度',limit_mode='range',value=b+'–'+a,lower_limit=b,upper_limit=a)
        review('上下排列数值需确认共用同一尺寸线且为极限尺寸')
        if Decimal(a)<Decimal(b): review('上下极限顺序异常')
        return done()
    m=re.fullmatch(r'(?:((?:MAX|MIN|≤|≥))\s*)?(SØ|SR|Ø|R)?\s*('+N+r')\s*(°)?\s*(.*)',s,re.I)
    if not m:
        review('未覆盖的标注语法'); return done()
    pre,prefix,value,degree,tail=m.groups(); prefix=(prefix or '').upper(); tail=tail.strip()
    d.update(type={'SØ':'球径','SR':'球半径','Ø':'直径','R':'半径'}.get(prefix,'角度' if degree else '长度'),value=value,unit='°' if degree else unit)
    if prefix=='Ø' and not degree and re.fullmatch(r'THRU|THROUGH|贯通',tail,re.I):
        d.update(through=True,feature='通孔直径'); tail=''
    if prefix and degree: review('径向尺寸与角度符号冲突')
    if tail in ('mm','in','inch','"'):
        d['unit']='mm' if tail=='mm' else 'in'; tail=''
    if pre or re.fullmatch(r'MAX|MIN',tail,re.I):
        tag=(pre or tail).upper(); d['limit_mode']='max' if tag in ('MAX','≤') else 'min'; d['upper_limit' if d['limit_mode']=='max' else 'lower_limit']=value
        if pre and tail: review('极限标注后有未解析内容：'+tail)
        return done()
    fit=re.match(r'^([A-Za-z]{1,2}\d{1,2})(?=\s|$)',tail)
    if fit and re.fullmatch(r'(?:[A-HJ-NP-Z]|[a-hj-np-z]|JS|js|ZA|ZB|ZC|za|zb|zc|CD|EF|FG|cd|ef|fg)\d{1,2}',fit[1]):
        d['fit']=fit[1]; tail=tail[fit.end():].strip()
    sym=re.fullmatch(r'±\s*('+N+r')\s*°?',tail)
    pair=re.fullmatch(r'\(?\s*('+S+r')\s*°?\s*/\s*('+S+r')\s*°?\s*\)?',tail)
    if sym:
        d.update(upper_deviation='+'+sym[1],lower_deviation='-'+sym[1])
    elif pair:
        d.update(upper_deviation=pair[1],lower_deviation=pair[2])
    elif tail:
        review('尚未解析的附加内容：'+tail)
    if d['upper_deviation'] is not None:
        hi,lo=Decimal(d['upper_deviation']),Decimal(d['lower_deviation'])
        if hi<lo: review('上偏差小于下偏差')
        else:
            d.update(upper_limit=str(Decimal(value)+hi),lower_limit=str(Decimal(value)+lo))
        if d['reference'] or d['basic']: review('参考或理论正确尺寸带显式偏差，需核对原图')
    return done()


def self_test():
    cases = [
      ('R10,00','dimension',{'type':'半径','value':'10.00'}),
      ('4 x M8 Gewinde durchgehend','dimension',{'quantity':4,'through':True}),
      ('2×Ø8,80 H8','dimension',{'quantity':2,'fit':'H8','value':'8.80'}),
      ('Ø4.80 +0.1/0','dimension',{'upper_deviation':'+0.1','lower_deviation':'0','upper_limit':'4.90'}),
      ('35.36±0.03','dimension',{'lower_limit':'35.33','upper_limit':'35.39'}),
      ('16.00\n15.50','dimension',{'limit_mode':'range','status':'review'}),
      ('(24.32)','dimension',{'reference':True}),
      ('[Ø6.15]','dimension',{'basic':True}),
      ('9.60 MAX','dimension',{'limit_mode':'max','upper_limit':'9.60'}),
      ('4.00 MIN','dimension',{'limit_mode':'min','lower_limit':'4.00'}),
      ('≤1','dimension',{'limit_mode':'max'}),
      ('30-35','dimension',{'limit_mode':'range'}),
      ('Rz 6.3','unknown',{'type':'表面粗糙度','unit':'μm'}),
      ('L Rz 2.5','roughness',{'type':'表面粗糙度','value':'Rz 2.5','unit':'μm','feature':None,'annotation_mark':'L'}),
      ('1.6','roughness',{'status':'review'}),
      ('1×45°','dimension',{'type':'倒角','value':'1×45°'}),
      ('2:1','unknown',{'status':'excluded'}),
      ('DETAIL C','unknown',{'status':'excluded'}),
      ('L','unknown',{'status':'review'}),
      ('20','marker',{'status':'excluded'}),
      ('20','unknown',{'status':'review'}),
      ('Ø8 f7 -0.013/-0.028','dimension',{'upper_deviation':'-0.013','lower_deviation':'-0.028','fit':'f7'}),
      ('Ø38 H12','dimension',{'fit':'H12','upper_deviation':None}),
      ('38° +1/-2','dimension',{'unit':'°','upper_deviation':'+1','lower_deviation':'-2'}),
      ('⌖|Ø0.3 CZⓂ|AⓂ','gdt',{'type':'位置度','modifiers':['CZ','Ⓜ'],'datums':['AⓂ']}),
      ('⌖|Ø0.2Ⓜ|A','gdt',{'type':'位置度','datums':['A']}),
      ('⏥|0.2','gdt',{'type':'平面度','status':'parsed'}),
      ('∥|0.2|B','gdt',{'type':'平行度','datums':['B']}),
      ('∠|0.4|C','gdt',{'type':'倾斜度','datums':['C']}),
      ('○|0.15|A','gdt',{'status':'review'}),
      ('Ø0.3CZ(M','gdt',{'status':'review'}),
      ('2x08,80 H8','dimension',{'status':'review'}),
      ('4 x Ø11,00 V 20,00','dimension',{'status':'review'}),
      ('Ø18,00 12,00','dimension',{'status':'review'}),
      ('10 +0.1/+0.7','dimension',{'status':'review'}),
      ('Ø10 +2/+0.7','dimension',{'status':'parsed','lower_limit':'10.7'}),
      ('字体高度3mm','note',{'status':'review'}),
      ('PART NUMBER','metadata',{'status':'excluded'}),
      ('4X R0.80','dimension',{'quantity':4,'type':'半径'}),
      ('φ34（+0.5,0）','dimension',{'status':'parsed','upper_deviation':'+0.5','lower_deviation':'0'}),
      ('0.5×45° ±0.2','dimension',{'type':'倒角','status':'review'}),
    ]
    results=[]
    for raw,ctx,expected in cases:
        d=parse_annotation(raw,context=ctx,unit='mm' if ctx in {'dimension','gdt'} else None)
        diff={k:{'expected':v,'actual':d.get(k)} for k,v in expected.items() if d.get(k)!=v}
        results.append({'pass':not diff,'expected':expected,'differences':diff,'result':d})
        print(('PASS' if not diff else 'FAIL')+' | '+repr(raw)+' | '+d['description'])
    return results








# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 rule_batch_test.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_rule_batch_test():
    """V1.4.5-A: offline integration test of extracted text -> engineering rules.
No API, OCR rerun, geometry inference or modifications to existing files.
All accepted syntax remains a candidate, not a confirmed inspection feature.
"""
    import argparse
    import json
    import re
    from collections import Counter
    from datetime import datetime
    from pathlib import Path
    from uuid import uuid4
    from engineering_rules import normalize, parse_annotation, VERSION as RULE_VERSION

    VERSION = 'V1.4.5-A.1'
    ROOT = Path(__file__).resolve().parent
    N = r'(?:\d+(?:\.\d+)?|\.\d+)'


    def classify(text):
        s = normalize(text)
        # This is only a syntax hint, not a decision based on drawing geometry.
        if (re.fullmatch(r'(?:PART NUMBER|DRAWING (?:NO\.?|NUMBER)|CAD DRAWING|REVISIONS|RELEASE STATUS|3D MODEL|3D MODEL LINKED|CATIA V[0-9]+|REV(?:ISION)?\s*[:.]?\s*\d{1,2}/\d{1,2}/\d{2,4})',s,re.I)
            or re.fullmatch(r'(?:SCALE\s*)?\d+\s*:\s*\d+\s*&\s*NOTED',s,re.I)):
            return 'metadata', '明确的标题栏标签或比例说明'
        if re.fullmatch(r'(?:L\s+)?(?:Ra|Rz|Rt|Rq)\s*'+N+r'\s*(?:[μµu]m)?', s, re.I):
            return 'roughness', '明确粗糙度参数字样'
        if re.match(r'^\d+\s*[xX×]\s*0\d', s):
            return 'dimension', '疑似OCR直径符号错误，交规则模块拦截'
        if re.search(r'CZ|Ⓜ|Ⓛ|Ⓡ', s) or re.match(r'^Ø\s*'+N+r'\s*M\s*$',s):
            return 'gdt', '疑似公差框残片，尚未恢复完整框格'
        if re.match(r'^(?:\d+\s*[xX×]\s*)?(?:S?Ø|SR|R|M|⌴|⌵)\s*(?:\d|\.)',s,re.I):
            return 'dimension', '具有尺寸或螺纹前缀，实际归属待空间确认'
        if (re.fullmatch(r'\(\s*(?:S?Ø|SR|R)?\s*'+N+r'\s*\)',s,re.I)
            or re.fullmatch(N+r'\s*[xX×]\s*'+N+r'\s*°.*',s)
            or re.fullmatch(N+r'\s*°',s)
            or re.fullmatch(N+r'\s*±\s*'+N+r'\s*°?',s)
            or re.fullmatch(r'(?:MAX|MIN|≤|≥)\s*'+N,s,re.I)
            or re.fullmatch(N+r'\s*(?:MAX|MIN)',s,re.I)):
            return 'dimension', '具有明确尺寸语法，实际归属待空间确认'
        return 'unknown', '文字上下文未确认；不将裸数字或标题栏强制当尺寸'
    return _MergedNamespace(**locals())


# ===== 原 details.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_details():
    """Offline complex annotation candidates. Reuse existing OCR and geometry JSON.
No API, no final numbering, no silent symbol repair. Python 3.11+.
"""
    import argparse
    import math
    import json
    import re
    from pathlib import Path
    from datetime import datetime
    from uuid import uuid4
    from collections import Counter
    from engineering_rules import normalize, parse_annotation
    from fusion import _section_annotation_assembler; assemble = _section_annotation_assembler().assemble

    ROOT = Path(__file__).resolve().parent
    VERSION = 'V1.4.5-C4.5'
    N = r'\d+(?:\.\d+)?'
    HOLE = re.compile(r'(?:(\d+)\s*[xX×]\s*)?([⌴⌵U]?)\s*Ø\s*('+N+r')\s*([↧↓V▽]?)\s*('+N+r')', re.I)

    def read(p):
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))

    def box_area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])
    def overlap(a,b):
        return box_area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    def valid(b,size):
        return isinstance(b,list) and len(b)==4 and 0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1]
    def centre(b): return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def near_rows(a,b):
        h=max(a[3]-a[1],b[3]-b[1]); gap=b[1]-a[3]
        return -.15*h<=gap<=1.1*h and abs(a[0]-b[0])<=1.2*h and max(0,min(a[2],b[2])-max(a[0],b[0]))>=.7*min(a[2]-a[0],b[2]-b[0])

    def position_shape(image, b):
        """Heuristic: a roughly centered circle with four axial arms outside it.
    It is evidence for a position symbol, not a definitive GD&T classification.
    """
        if image is None: return False
        import cv2
        import numpy as np
        x,y,X,Y=map(round,b); w=X-x; h=Y-y
        pad=max(2,round(min(w,h)*.055))
        c=image[y+pad:Y-pad,x+pad:X-pad]
        if min(c.shape)<20 or max(c.shape)>2*min(c.shape): return False
        c=cv2.resize(c,(65,65),interpolation=cv2.INTER_AREA if min(c.shape)>65 else cv2.INTER_LINEAR)
        circles=cv2.HoughCircles(cv2.medianBlur(c,3),cv2.HOUGH_GRADIENT,1,15,param1=100,param2=15,minRadius=9,maxRadius=23)
        if circles is None: return False
        ink=c<145
        for xx,yy,rr in circles[0]:
            if abs(xx-32)>9 or abs(yy-32)>9: continue
            xx,yy,rr=round(float(xx)),round(float(yy)),float(rr)
            arms=[]
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                samples=[]
                for t in range(round(rr)+2,round(rr)+9):
                    a=xx+dx*t; z=yy+dy*t
                    if 1<=a<64 and 1<=z<64: samples.append(bool(np.any(ink[z-1:z+2,a-1:a+2])))
                arms.append(len(samples)>=4 and sum(samples)/len(samples)>=.65)
            if all(arms): return True
        return False

    def frame_symbol(image,b):
        """Conservative contour/line evidence from first enclosed frame cell."""
        if image is None:return None
        import cv2
        import numpy as np
        import math
        x,y,X,Y=map(round,b); pad=max(2,round(min(X-x,Y-y)*.065))
        c=image[y+pad:Y-pad,x+pad:X-pad]
        if min(c.shape)<20:return None
        c=cv2.resize(c,(65,65)); bw=(c<160).astype('uint8')*255
        cs,hr=cv2.findContours(bw,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        if hr is None:return None
        roots=[(i,q) for i,q in enumerate(cs) if hr[0,i,3]<0 and cv2.contourArea(q)>75]
        if position_shape(image,b):return '⌖'
        # Parallelism: two distinct long, parallel, narrow strokes.
        if len(roots)==2:
            strokes=[]
            for _,q in roots:
                (_, _),(w,h),_=cv2.minAreaRect(q)
                if min(w,h)<1 or max(w,h)<30 or max(w,h)/min(w,h)<5:break
                vx,vy,xx,yy=cv2.fitLine(q,cv2.DIST_L2,0,.01,.01).flatten()
                strokes.append((math.degrees(math.atan2(vy,vx))%180,xx,yy))
            if len(strokes)==2:
                a,z=strokes
                if min(abs(a[0]-z[0]),180-abs(a[0]-z[0]))<10 and abs(a[1]-z[1])>9 and abs(a[2]-z[2])<9 and 25<min(a[0],180-a[0])<85:return '∥'
        if len(roots)!=1:return None
        i,q=roots[0]; holes=[v for j,v in enumerate(cs) if hr[0,j,3]==i and cv2.contourArea(v)>100]
        # Flatness: skewed four-sided closed outline, not an ordinary rectangle.
        if len(holes)==1:
            h=holes[0]; poly=cv2.approxPolyDP(h,.035*cv2.arcLength(h,True),True).reshape(-1,2)
            if len(poly)==4:
                pts=sorted(poly.tolist(),key=lambda v:v[1]); top=sorted(pts[:2]); bot=sorted(pts[2:]);
                if abs(top[0][1]-top[1][1])<6 and abs(bot[0][1]-bot[1][1])<6 and bot[0][1]-top[0][1]>20 and top[1][0]-top[0][0]>18 and bot[1][0]-bot[0][0]>18 and abs(top[0][0]-bot[0][0])>8 and abs(top[1][0]-bot[1][0]-(top[0][0]-bot[0][0]))<8:return '⏥'
        # Angularity: joined long horizontal base and rising diagonal, no closed hole.
        if not holes and cv2.contourArea(q)<850:
            lines=cv2.HoughLinesP(bw,1,np.pi/180,15,minLineLength=27,maxLineGap=4)
            if lines is not None:
                horiz=[];diags=[]
                # OpenCV builds may return HoughLinesP as (N, 1, 4) or (N, 4).
                # Flatten both layouts before unpacking each line segment.
                for x1,y1,x2,y2 in np.asarray(lines).reshape(-1,4):
                    if x1>x2:x1,y1,x2,y2=x2,y2,x1,y1
                    if abs(y2-y1)<5 and x2-x1>27:horiz.append((x1,y1,x2,y2))
                    if x2-x1>20 and y1-y2>20:diags.append((x1,y1,x2,y2))
                if any(abs(a[0]-z[0])<9 and abs(a[1]-z[1])<9 and abs(a[2]-z[2])<12 for a in horiz for z in diags):return '∠'
        return None


    def circled_modifier(image,cell):
        """OCR must separately support M; this only tests a large round outline at the right."""
        if image is None:return False
        import cv2,math
        x,y,X,Y=map(round,cell);h=Y-y; pad=max(2,round(h*.06));c=image[y+pad:Y-pad,x+pad:X-pad]
        if min(c.shape)<12:return False
        bw=(c<160).astype('uint8')*255
        cs,hr=cv2.findContours(bw,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        if hr is None:return False
        for i,q in enumerate(cs):
            a,b,w,z=cv2.boundingRect(q);per=cv2.arcLength(q,True)
            if hr[0,i,2]<0 or not .70<=w/max(z,1)<=1.3 or not .48*h<=z<=.90*h or a+w<c.shape[1]-.38*h or per==0:continue
            if 4*math.pi*cv2.contourArea(q)/per**2>.73:return True
        return False


    def union_box(a,b):
        return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]


    def hole_parts(match, group, quantity, role, pair_id, inherited=False, pair_review=False):
        q,mark,diam,depth_sign,depth=match.groups()
        reasons=[]
        if role=='沉孔' and mark!='⌴': reasons.append('沉孔符号缺失或不明确，需核对图像')
        if role=='主孔' and mark: reasons.append('主孔角色与前置符号需核对')
        if depth_sign not in ('↧','↓'): reasons.append('深度符号缺失或疑似被OCR识别成其他字符')
        if inherited: reasons.append('数量来自相邻主孔标注，需核对两行是否共用引线')
        if pair_review: reasons.append('复合孔两行空间关联尚未确认')
        if role=='锥形沉孔': reasons.append('锥形沉孔第二个值含义需核对，不按深度处理')
        typ='沉孔' if role=='沉孔' else '孔'
        value=f'Ø{diam}×{depth}'
        desc=(f'共{quantity}处，' if quantity else '')+f'{typ}直径{diam}、深度{depth}。'
        return [dict(type=typ,value=value,quantity=quantity,unit=None,group_id=pair_id,
                     source_groups=[group['group_id']],raw_text=group['assembled_text'],
                     bbox_px=group['bbox_px'],bbox_scope='whole_annotation',
                     status='review' if reasons else 'candidate',review_reasons=list(reasons),description=desc)]


    def paired_hole_item(main_match, main_group, counter_match, counter_group, quantity, pair_id):
        _,main_mark,main_dia,main_depth_sign,main_depth=main_match.groups()
        _,counter_mark,counter_dia,counter_depth_sign,counter_depth=counter_match.groups()
        reasons=[]
        if main_depth_sign not in ('↧','↓'): reasons.append('主孔深度符号缺失或疑似被OCR识别成其他字符')
        if counter_mark!='⌴': reasons.append('沉孔符号缺失或不明确，需核对图像')
        if counter_depth_sign not in ('↧','↓'): reasons.append('沉孔深度符号缺失或疑似被OCR识别成其他字符')
        reasons.append('主孔与沉孔两行已按相邻位置组合；请人工确认共用同一孔位')
        raw=f"{main_group['assembled_text']}\n{counter_group['assembled_text']}"
        value=f'主孔Ø{main_dia}×{main_depth}；沉孔Ø{counter_dia}×{counter_depth}'
        return dict(type='阶梯孔' if float(counter_dia)>float(main_dia) else '沉孔',value=value,quantity=quantity,unit=None,group_id=pair_id,
                    components=[{'role':'主孔','quantity':quantity,'diameter':main_dia,'depth':main_depth},{'role':'圆柱沉孔','quantity':quantity,'diameter':counter_dia,'depth':counter_depth}],
                    source_groups=[main_group['group_id'],counter_group['group_id']],raw_text=raw,
                    bbox_px=union_box(main_group['bbox_px'],counter_group['bbox_px']),
                    bbox_scope='whole_annotation',status='review',review_reasons=list(dict.fromkeys(reasons)),
                    description=f'共{quantity}处沉孔，主孔直径{main_dia}、深度{main_depth}；沉孔直径{counter_dia}、深度{counter_depth}。')

    def _boxed_angle(image,b):
        """Require 4 visible rectangle sides plus a small round degree glyph at upper right."""
        import cv2
        import numpy as np
        x,y,X,Y=map(round,b); h=Y-y; w=X-x
        if min(h,w)<12 or w/h<1.0:return None
        pad=round(h*.4); l=max(0,x-pad); t=max(0,y-pad)
        crop=image[t:min(image.shape[0],Y+pad),l:min(image.shape[1],X+pad)]
        bw=(crop<150).astype('uint8')*255
        hs=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((1,max(8,round(w*.65))),np.uint8))
        vs=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((max(8,round(h*.55)),1),np.uint8))
        def boxes(a):return [tuple(map(int,q[:4])) for q in cv2.connectedComponentsWithStats(a)[2][1:]]
        hls=boxes(hs);vls=boxes(vs)
        for a in hls:
            for z in hls:
                ax,ay,aw,ah=a;zx,zy,zw,zh=z; dh=zy-ay
                if not .55*h<=dh<=1.25*h or zx>ax+.16*w or zx+zw<ax+aw-.16*w:continue
                if abs(l+ax-x)>.30*w or abs(t+ay-y)>.35*h:continue
                if not .65*w<=aw<=1.35*w:continue
                sides=[v for v in vls if v[1]<=ay+.22*h and v[1]+v[3]>=zy-.22*h]
                if not any(abs(v[0]-ax)<.13*w for v in sides) or not any(abs(v[0]+v[2]-(ax+aw))<.15*w for v in sides):continue
                cs,hr=cv2.findContours(bw,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                if hr is None:continue
                # Reject a second small circle in the right-hand lower half (possible percent sign).
                rings=[]
                for i,c in enumerate(cs):
                    cx,cy,cw,ch=cv2.boundingRect(c)
                    if hr[0,i,3]<0 or not .68<=cw/max(ch,1)<=1.45:continue
                    if not .10*dh<=ch<=.36*dh or not ax+.55*aw<=cx<=ax+aw or not ay<=cy<=zy:continue
                    if cv2.contourArea(c)/(cw*ch)<.45:continue
                    rings.append((cx,cy))
                if any(cx>=ax+.68*aw and cy<=ay+.48*dh for cx,cy in rings) and not any(cy>ay+.48*dh for cx,cy in rings):
                    return [l+ax,t+ay,l+ax+aw,t+zy+zh]
        return None


    def _hough_segments(lines):
        """Normalize OpenCV HoughLinesP output across supported OpenCV builds.

    OpenCV may return either (N, 1, 4) or (N, 4). Both represent the same
    line-segment records (x1, y1, x2, y2); normalize before indexing.
    """
        import numpy as np
        if lines is None:
            return np.empty((0, 4), dtype=float)
        arr = np.asarray(lines)
        if arr.size == 0:
            return np.empty((0, 4), dtype=float)
        try:
            return arr.reshape(-1, 4)
        except ValueError:
            return np.empty((0, 4), dtype=float)


    def _diameter_glyph(image,b):
        """Detect the diagonal slash in a leading Ø glyph using local image evidence.

    OCR often reads Ø as 0. Inspect only the first glyph-sized crop and require
    a long diagonal stroke through the circular glyph; a plain zero or a later
    digit (notably 4) must not be enough to trigger recovery.
    """
        import cv2
        import numpy as np
        x,y,X,Y=map(round,b); w=X-x; h=Y-y
        if min(w,h)<14:
            return False
        cw=min(w,max(18,round(1.08*h)))
        crop=np.asarray(image[y:Y,x:min(X,x+cw)])
        if crop.size==0:
            return False
        if crop.ndim==3:
            crop=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
        bw=cv2.threshold(crop,175,255,cv2.THRESH_BINARY_INV)[1]
        lines=cv2.HoughLinesP(
            bw,1,np.pi/180,
            threshold=max(7,round(h*.18)),
            minLineLength=max(10,round(h*.50)),
            maxLineGap=max(2,round(h*.12))
        )
        if lines is None:
            return False
        for line in _hough_segments(lines):
            x1,y1,x2,y2=map(float,line)
            dx,dy=x2-x1,y2-y1
            length=math.hypot(dx,dy)
            slope=abs(dy)/max(abs(dx),1.0)
            mx=(x1+x2)/2; my=(y1+y2)/2
            # Ø slash crosses the centre-left of the first glyph. The next
            # character's diagonal (e.g. the 4 in Ø42) lies farther right.
            if (length>=.55*h and .55<=slope<=2.5 and
                    .18*h<=mx<=.68*h and .18*h<=my<=.82*h):
                return True
        return False


    def _quantity_diameter_glyph(image,b):
        """Slashed diameter has two enclosed white lobes; a plain zero has one.
    Only look just after the quantity prefix, not arbitrarily across the text.
    """
        import cv2
        x,y,X,Y=map(round,b);w=X-x;h=Y-y
        if min(w,h)<15:return False
        crop=image[max(0,y):min(image.shape[0],Y),max(0,x):min(image.shape[1],X)]
        bw=(crop<150).astype('uint8')*255
        cs,hr=cv2.findContours(bw,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        if hr is None:return False
        for i,c in enumerate(cs):
            cx,cy,cw,ch=cv2.boundingRect(c)
            if hr[0,i,3]>=0 or not .10*w<=cx<=.30*w or not .7<=cw/max(ch,1)<=1.4 or not .18*h<=ch<=1.1*h:continue
            kids=[q for j,q in enumerate(cs) if hr[0,j,3]==i and cv2.contourArea(q)>=.09*cw*ch]
            if len(kids)!=2:continue
            a,z=sorted([cv2.boundingRect(q) for q in kids],key=lambda r:r[0])
            # Diagonal divider produces offset lobes, unlike the vertically stacked holes of an 8.
            if z[0]-a[0]>=.12*cw and z[1]-a[1]>=.10*ch and all(.35<=q[2]/max(q[3],1)<=1.7 for q in (a,z)):return True
        return False


    def _matches_deviation_fragment(raw, parsed):
        # Suppress only fragments whose values match the parent annotation's
        # already established deviations. The caller also requires spatial containment.
        from decimal import Decimal, InvalidOperation
        text=normalize(raw).strip()
        try:
            value=abs(Decimal(text))
            return any(value==abs(Decimal(str(parsed[k]))) for k in ('upper_deviation','lower_deviation') if parsed.get(k) is not None)
        except (InvalidOperation, ValueError, TypeError):
            pass
        pair=re.fullmatch(r'([+-]?'+N+r')\s*/?\s*([+-]'+N+r')',text)
        if not pair or parsed.get('upper_deviation') is None or parsed.get('lower_deviation') is None:
            return False
        try:
            return (Decimal(pair[1]),Decimal(pair[2]))==(Decimal(str(parsed['upper_deviation'])),Decimal(str(parsed['lower_deviation'])))
        except (InvalidOperation,ValueError,TypeError):
            return False


    def recover_simple(rows,image,used,items,unit=None):
        if image is None:return
        def append(parsed,gs,b,why):
            raw=' / '.join(g['assembled_text'] for g in gs)
            items.append(dict(parsed,group_id=gs[0]['group_id'],source_groups=[g['group_id'] for g in gs],raw_text=raw,bbox_px=b,bbox_scope='whole_annotation',status='review',review_reasons=[why]))
            used.update(g['group_id'] for g in gs)
        for g in rows:
            if g['group_id'] in used:continue
            t=normalize(g['assembled_text']);b=g['bbox_px']
            a=re.fullmatch(r'('+N+r')\s*[%°]',t)
            if a:
                box=_boxed_angle(image,b)
                if box:
                    parsed=parse_annotation('['+a[1]+'°]',context='dimension')
                    append(parsed,[g],box,'方框及右上角圆形字符支持理论正确角度；保留原始OCR，待核对')
                    continue
            # General leading-zero/diameter recovery for simple diameter callouts.
            # Only rewrite the parsed candidate when the first glyph visibly contains
            # the Ø slash; the original OCR text remains in raw_text/source evidence.
            m0=re.fullmatch(r'0(?=\d)(.+)',t)
            if m0 and _diameter_glyph(image,b):
                candidate='Ø'+m0[1]
                parsed=parse_annotation(candidate,context='dimension',unit=unit)
                if parsed['status']=='parsed' and parsed.get('value') is not None and parsed.get('type') == '直径' and re.fullmatch(r'\d+(?:\.\d+)?', str(parsed['value'])) and float(parsed['value']) > 0:
                    parsed['raw_text']=g['assembled_text']
                    parsed['review_reasons']=list(parsed.get('review_reasons',[]))+[
                        '首字符OCR读作0，但原图首字符存在Ø斜线图形证据；按Ø候选恢复，需核对原图'
                    ]
                    parsed['status']='review'
                    append(parsed,[g],b,'原图首字符斜线支持直径符号Ø；保留原始OCR文字并标记待复核')
                    continue
            # Restricted to quantity + suspected diameter + explicit fit or deviation.
            m=re.fullmatch(r'(\d+\s*[xX×]\s*)0('+N+r')\s+((?:[A-Za-z]{1,2}\d{1,2})|(?:[+-]'+N+r'\s*/\s*[+-]?'+N+r'))',t)
            if m and float(m[2]) > 0 and _quantity_diameter_glyph(image,b):
                parsed=parse_annotation(m[1]+'Ø'+m[2]+' '+m[3],context='dimension')
                if parsed['status']=='parsed':append(parsed,[g],b,'数量后图形具有斜线分隔双内腔，支持Ø而非0；原文保留待复核')
        # Rotated stacked deviation: a base + signed lower deviation on one OCR line,
        # plus a separate zero beside the lower deviation. Only accept unique adjacency.
        for g in rows:
            if g['group_id'] in used:continue
            b=g['bbox_px'];w=b[2]-b[0];h=b[3]-b[1]
            m=re.fullmatch(r'('+N+r')\s+(-'+N+r')',normalize(g['assembled_text']))
            if not m or h<3*w:continue
            options=[]
            for z in rows:
                if z is g or z['group_id'] in used:continue
                zb=z['bbox_px'];zw=zb[2]-zb[0];zh=zb[3]-zb[1]
                if not re.fullmatch(r'0(?:\.0+)?',normalize(z['assembled_text'])):continue
                if not .6*w<=zw<=1.5*w or not .2*h<=zh<=.55*h:continue
                if not -.12*w<=b[0]-zb[2]<=.4*w or abs(zb[1]-b[1])>.18*w:continue
                options.append(z)
            if len(options)!=1:continue
            z=options[0];box=union_box(b,z['bbox_px']);p=parse_annotation(m[1]+' '+normalize(z['assembled_text'])+'/'+m[2],context='dimension')
            if p['status']!='parsed':continue
            append(p,[g,z],box,'旋转文字的名义值与相邻上下偏差组合，待核对')
            # Do not leave short overlapping numeric fragments as independent dimensions.
            for fragment in rows:
                if fragment['group_id'] not in used and box_area(fragment['bbox_px'])>0 and overlap(box,fragment['bbox_px'])/box_area(fragment['bbox_px'])>=.8 and (re.fullmatch(r'\d{1,2}',normalize(fragment['assembled_text'])) or _matches_deviation_fragment(fragment['assembled_text'],p)):
                    used.add(fragment['group_id']);items[-1]['source_groups'].append(fragment['group_id'])


    def _rect_gap(a,b):
        dx=max(0,max(a[0],b[0])-min(a[2],b[2]))
        dy=max(0,max(a[1],b[1])-min(a[3],b[3]))
        return math.hypot(dx,dy)


    def _near_annotation(a,b):
        aw=max(1,a[2]-a[0]); ah=max(1,a[3]-a[1])
        bw=max(1,b[2]-b[0]); bh=max(1,b[3]-b[1])
        ox=max(0,min(a[2],b[2])-max(a[0],b[0]))
        oy=max(0,min(a[3],b[3])-max(a[1],b[1]))
        xratio=ox/min(aw,bw); yratio=oy/min(ah,bh)
        vg=max(0,max(a[1],b[1])-min(a[3],b[3]))
        hg=max(0,max(a[0],b[0])-min(a[2],b[2]))
        return (xratio>=.25 and vg<=3.0*max(ah,bh)) or (yratio>=.25 and hg<=2.5*max(aw,bw))


    def associate_position_features(rows, items, *, unit=None):
        """Attach a position-tolerance frame to a nearby multi-hole callout only
    when the spatial nearest-neighbour is unique. This remains a review candidate.
    """
        hole_groups=[]
        for g in rows:
            raw=normalize(g.get('assembled_text',''))
            p=parse_annotation(raw,context='dimension',unit=unit)
            if p.get('type')!='直径' or not isinstance(p.get('quantity'),int) or p['quantity']<2:
                continue
            if not (p.get('fit') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None):
                continue
            b=g.get('bbox_px')
            if not isinstance(b,list) or len(b)!=4:
                continue
            hole_groups.append((g,p,b))

        # OCR may read the diameter glyph Ø as the digit 0. The conservative
        # parser correctly leaves that text unconfirmed, but recover_simple()
        # can still recover a diameter candidate from the same image evidence.
        # Reuse only those already-recovered diameter items with an explicit
        # multi-hole count and a valid bbox; do not rewrite the OCR text.
        known_groups = {g.get('group_id') for g, _, _ in hole_groups}
        for item in items:
            if item.get('type') != '直径' or not isinstance(item.get('quantity'), int) or item['quantity'] < 2:
                continue
            if not (item.get('fit') or item.get('upper_deviation') is not None or item.get('lower_deviation') is not None):
                continue
            gid = item.get('group_id')
            b = item.get('bbox_px')
            if not gid or gid in known_groups or not isinstance(b, list) or len(b) != 4:
                continue
            parsed = {k: item.get(k) for k in
                      ('type', 'value', 'quantity', 'unit', 'fit', 'upper_deviation', 'lower_deviation')}
            group = {'group_id': gid, 'assembled_text': item.get('raw_text') or item.get('normalized_text') or ''}
            hole_groups.append((group, parsed, b))
            known_groups.add(gid)

        proposals=[]
        for index,item in enumerate(items):
            if item.get('type')!='位置度' or item.get('feature_symbol')!='⌖':
                continue
            fb=item.get('bbox_px')
            if not isinstance(fb,list) or len(fb)!=4:
                continue
            fh=max(1,fb[3]-fb[1])
            options=[]
            for g,p,b in hole_groups:
                if not _near_annotation(fb,b):
                    continue
                scale=max(fh,b[3]-b[1],1)
                score=_rect_gap(fb,b)/scale
                if score<=4.0:
                    options.append((score,g,p,b))
            options.sort(key=lambda x:(x[0],x[1]['group_id']))
            if not options:
                continue
            if len(options)>1 and options[1][0] <= options[0][0]*1.6 + .15:
                item.setdefault('review_reasons',[]).append('附近存在多个孔组候选，位置度关联不唯一，未自动指定被测孔组')
                continue
            score,g,p,b=options[0]
            q=p['quantity']
            count={2:'两处',3:'三处',4:'四处'}.get(q,f'{q}处')
            val=str(p['value'])
            effective_unit=p.get('unit') or unit
            u=(' '+str(effective_unit)) if effective_unit else ''
            phrase=f'{count}直径为{val}{u}'
            if p.get('fit'):
                phrase+='、采用'+str(p['fit'])+'公差带'
            if p.get('upper_deviation') is not None and p.get('lower_deviation') is not None:
                phrase+=f'、上偏差为{p["upper_deviation"]}{u}、下偏差为{p["lower_deviation"]}{u}'
            item['feature']=phrase+'的孔'
            item['quantity']=q
            item['related_dimension']={'group_id':g['group_id'],'raw_text':g['assembled_text'],
                                       'parsed':{k:(effective_unit if k=='unit' and p.get(k) is None else p.get(k))
                                                 for k in ('type','value','quantity','unit','fit','upper_deviation','lower_deviation')},
                                       'bbox_px':b,'spatial_score':round(score,3)}
            item.setdefault('review_reasons',[]).append('位置度与邻近孔组的空间关联为候选，仍需人工核对')
        return items


    def recover_oriented_annotations(groups, ocr, image, used, items, unit=None, excluded_groups=None):
        """Conservative composition in the text's own baseline coordinates.
    Only existing OCR evidence and local pixels are used; no sample IDs/values.
    """
        if image is None:return
        import cv2
        import numpy as np
        from collections import Counter
        source={r['line_id']:r for r in ocr['lines']}
        excluded_groups=set(excluded_groups or ())
        rows=[]
        for g in groups:
            if g['group_id'] in used or len(g['source_line_ids'])!=1:continue
            r=source.get(g['source_line_ids'][0],{})
            p=np.asarray(r.get('polygon_px',[]),dtype=float)
            if p.shape!=(4,2):continue
            edges=np.roll(p,-1,axis=0)-p
            lengths=np.linalg.norm(edges,axis=1)
            u=edges[int(np.argmax(lengths))]/max(lengths.max(),1)
            if (u[0]<0 if abs(u[0])>.3 else u[1]>0):u=-u
            rows.append(dict(g=g,r=r,p=p,u=u,t=normalize(g['assembled_text'])))
        def project(r,u):
            v=np.array([-u[1],u[0]]); x=r['p']@u;y=r['p']@v
            return np.array([x.min(),y.min(),x.max(),y.max()])
        def local_image(r,pad=1.1):
            u=r['u'];v=np.array([-u[1],u[0]]);x,y,X,Y=project(r,u);h=Y-y
            l=x-pad*h;t=y-.65*h
            crop=cv2.warpAffine(image,np.array([[*u,-l],[*v,-t]]),(max(1,round(X-x+2*pad*h)),max(1,round(h*2.3))),borderValue=255)
            return crop,(l,t),h
        def frame(r):
            crop,(l,t),h=local_image(r);u=r['u'];b=project(r,u)
            if h<10 or b[2]-b[0]<h*.85:return None
            bw=(crop<160).astype('uint8')*255
            contours,_=cv2.findContours(bw,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            options=[]
            for c in contours:
                x,y,w,z=cv2.boundingRect(c)
                if not (.65*h<=z<=1.8*h and .90*(b[2]-b[0])<=w<=b[2]-b[0]+2.3*h):continue
                if x+l>b[0]+.25*h or x+w+l<b[2]-.25*h or y+t>b[1]+.35*h or y+z+t<b[3]-.35*h:continue
                if cv2.contourArea(c)<.78*w*z:continue
                a=cv2.approxPolyDP(c,.025*cv2.arcLength(c,True),True)
                if len(a)!=4:continue
                options.append((w*z,x,y,w,z))
            if not options:return None
            _,x,y,w,z=min(options)
            return crop,(x,y,w,z),(l,t),h
        def diameter_in(crop):
            # Slashed circle has two enclosed lobes diagonally separated. A plain
            # zero, 8, or merely a sloped dimension leader is not sufficient.
            bw=(crop<160).astype('uint8')*255
            cs,hr=cv2.findContours(bw,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
            if hr is None:return False
            for i,c in enumerate(cs):
                x,y,w,h=cv2.boundingRect(c)
                if min(w,h)<8 or not .55<=w/h<=1.6:continue
                kids=[cv2.boundingRect(z) for j,z in enumerate(cs) if hr[0,j,3]==i and cv2.contourArea(z)>.055*w*h]
                if len(kids)!=2:continue
                a,b=sorted(kids,key=lambda x:x[0]);dx=b[0]-a[0];dy=b[1]-a[1]
                if dx>.18*w and abs(dy)<.65*h:return True
            return False
        def active(r):return r['g']['group_id'] not in used
        def eligible(r):return active(r) and r['g']['group_id'] not in excluded_groups
        def same_dir(a,b):return abs(float(a['u']@b['u']))>.94
        def accept(parsed,rs,why,extra_box=None):
            gs=[r['g'] for r in rs];box=gs[0]['bbox_px']
            for g in gs[1:]:box=union_box(box,g['bbox_px'])
            if extra_box:box=union_box(box,extra_box)
            # Only remove fragments almost entirely inside the confirmed annotation;
            # never delete another complete explicit dimension just by proximity.
            u=rs[0]['u'];bs=np.array([project(r,u) for r in rs]);pbox=[bs[:,0].min(),bs[:,1].min(),bs[:,2].max(),bs[:,3].max()]
            for r in rows:
                if not active(r) or r['g'] in gs:continue
                q=project(r,u);a=(q[2]-q[0])*(q[3]-q[1]);inter=max(0,min(q[2],pbox[2])-max(q[0],pbox[0]))*max(0,min(q[3],pbox[3])-max(q[1],pbox[1]))
                if a>0 and (inter/a>=.80 or (inter/a>=.65 and r['r'].get('confidence',1)<.6)):
                    t=r['t'];p=parse_annotation(t,context='dimension')
                    if p.get('type') in ('长度','待确认') or t in (rs[0]['t'],) or (p.get('type')==parsed.get('type') and p.get('value')==parsed.get('value')):gs.append(r['g'])
            used.update(g['group_id'] for g in gs)
            items.append(dict(parsed,group_id=gs[0]['group_id'],source_groups=[g['group_id'] for g in gs],raw_text=' / '.join(g['assembled_text'] for g in gs),bbox_px=box,bbox_scope='whole_annotation',status='review',review_reasons=[why]))
        # Explicit signed deviation pairs, including split signed decimal observed
        # in alternate OCR readings. Never infer an absent sign from a nominal value.
        def signed_for(u):
            signed=[]
            for r in rows:
                if re.fullmatch(r'[+-]'+N,r['t']):signed.append((r['t'],[r]));continue
                for alt in r['r'].get('ocr_alternatives',[]):
                    s=normalize(alt.get('text',''))
                    if not re.fullmatch(r'[+-]\d+\.',s):continue
                    a=project(r,u);h=a[3]-a[1]
                    for z in rows:
                        if z is r or not re.fullmatch(r'\d{1,3}',z['t']):continue
                        b=project(z,u);gap=b[0]-a[2]
                        if -.35*h<=gap<=.45*h and abs((a[1]+a[3]-b[1]-b[3])/2)<.38*h:
                            signed.append((s+z['t'],[r,z]))
            return signed
        for r in rows:
            if not eligible(r):continue
            t=r['t'];m=re.fullmatch(r'(\d+\s*[xX×]\s*)D\s*('+N+r')',t,re.I)
            if m:
                crop,_,_=local_image(r)
                if not diameter_in(crop):continue
                t=m[1]+'Ø'+m[2]
            if not re.fullmatch(r'(?:\d+\s*[xX×]\s*)?(?:Ø|R)?'+N,t):continue
            u=r['u'];a=project(r,u);h=a[3]-a[1];w=a[2]-a[0]
            if w<1.45*h:continue
            opts=[[],[]]
            for s,rs in signed_for(u):
                if any(z is r or not active(z) for z in rs):continue
                bs=np.array([project(z,u) for z in rs]);b=np.array([bs[:,0].min(),bs[:,1].min(),bs[:,2].max(),bs[:,3].max()]);dy=((b[1]+b[3])-(a[1]+a[3]))/(2*h)
                if not -.30*h<=b[0]-a[2]<=.85*h or not .35*h<=b[3]-b[1]<=1.5*h:continue
                if s.startswith('+') and -1.1<=dy<=-.12:opts[0].append((s,rs,b))
                if s.startswith('-') and -.1<=dy<=.95:opts[1].append((s,rs,b))
            if any(len(x)!=1 for x in opts):continue
            (hi,up,ub),(lo,dn,db)=[x[0] for x in opts]
            if abs(ub[0]-db[0])>.6*h or ub[3]>db[1]+.3*h:continue
            p=parse_annotation(t+' '+hi+'/'+lo,context='dimension',unit=unit)
            if p['status']=='parsed':accept(p,[r,*up,*dn],'局部方向坐标中的上下偏差组合；保留原始OCR证据')
        # Stacked unsigned decimal limits: same baseline direction, matching decimal
        # precision, aligned ends and a nearby dimension line, unique pair only.
        from region_classifier import numeric_line_evidence
        ink=(image<160).astype('uint8')*255
        proposals=[]
        for r in rows:
            if not eligible(r) or not re.fullmatch(r'\d+\.\d+',r['t']):continue
            a=project(r,r['u']);h=a[3]-a[1];w=a[2]-a[0]
            if w<1.45*h:continue
            for z in rows:
                if z is r or not eligible(z) or not same_dir(r,z) or not re.fullmatch(r'\d+\.\d+',z['t']):continue
                if len(r['t'].split('.')[1])!=len(z['t'].split('.')[1]) or float(r['t'])<=float(z['t']):continue
                b=project(z,r['u']);gap=b[1]-a[3]
                if not -.22*h<=gap<=.15*h or abs(a[0]-b[0])>.28*h or abs(a[2]-b[2])>.28*h or not .7*h<=b[3]-b[1]<=1.3*h:continue
                bb=union_box(r['g']['bbox_px'],z['g']['bbox_px'])
                if not any(numeric_line_evidence(ink,q) for q in (bb,r['g']['bbox_px'],z['g']['bbox_px'])):continue
                if frame(r) or frame(z):continue
                proposals.append((r,z))
        counts=Counter(r['g']['group_id'] for pair in proposals for r in pair)
        for r,z in proposals:
            if not all(active(x) and counts[x['g']['group_id']]==1 for x in (r,z)):continue
            p=parse_annotation(r['t']+'\n'+z['t'],context='dimension',unit=unit)
            p['display_value']=r['t']+'/'+z['t']
            accept(p,[r,z],'同方向上下排列数值、精度与尺寸线证据支持极限尺寸')
        # Single-value rectangular frames; separate from multi-cell GD&T frames.
        for r in rows:
            if not eligible(r) or not re.fullmatch(r'(?:Ø|R)?'+N+r'°?',r['t']):continue
            f=frame(r)
            if not f:continue
            crop,(x,y,w,h),(l,t),th=f;txt=r['t'];a=project(r,r['u'])
            if re.fullmatch(N,txt):
                # Only restore a missing prefix if the frame's leading glyph has
                # visible Ø lobes, not merely a nearby circle or a leading digit.
                lead_end=min(x+w,round(x+1.20*th))
                if lead_end>x and diameter_in(crop[y:y+h,x:lead_end]):txt='Ø'+txt
            p=parse_annotation('['+txt+']',context='dimension',unit=unit)
            if p['status']!='parsed':continue
            if p.get('type')=='角度':p['feature']='理论正确角度'
            u=r['u'];v=np.array([-u[1],u[0]]);points=np.array([u*xx+v*yy for xx in (x+l,x+w+l) for yy in (y+t,y+h+t)])
            b=[max(0,float(points[:,0].min())),max(0,float(points[:,1].min())),min(image.shape[1],float(points[:,0].max())),min(image.shape[0],float(points[:,1].max()))]
            accept(p,[r],'单格矩形轮廓支持理论正确尺寸',b)


    def analyze(ocr, geometry=None, image=None, *, same_page=False, unit=None, excluded_groups=None):
        size=ocr.get('image_size_px')
        if ocr.get('source')!='ocr' or not isinstance(size,list) or len(size)!=2: raise ValueError('请输入 ocr_result.json')
        if geometry is not None:
            if geometry.get('source')!='geometry' or geometry.get('image_size_px')!=size or not same_page: raise ValueError('几何结果必须来自同一页同尺寸图像，且已确认同源')
        if image is not None and list(image.shape[1::-1])!=size: raise ValueError('图像与OCR坐标尺寸不一致')
        groups=assemble(ocr)['groups']; rows=[g for g in groups if valid(g.get('bbox_px'),size)]
        used=set(); items=[]; frames=[]; pairs=[]
        for f in (geometry or {}).get('frames',[]):
            b=f.get('bbox_px'); cells=f.get('cell_bboxes_px',[])
            if not valid(b,size) or len(cells)<2 or not all(valid(c,size) for c in cells): continue
            contents=[]; framegroups=set()
            for c in cells:
                hits=[g for g in rows if overlap(c,g['bbox_px'])/box_area(g['bbox_px'])>=.75]
                hits.sort(key=lambda g:centre(g['bbox_px'])[0]); framegroups.update(g['group_id'] for g in hits)
                contents.append(' '.join(g['assembled_text'] for g in hits))
            # OCR may group two neighboring cells in one line. Recover only a strict
            # tolerance + single datum grammar with actual overlap on both cells.
            if len(cells)==3 and not contents[1]:
                spanning=[]
                for g in rows:
                    gb=g['bbox_px']; area=box_area(gb)
                    if overlap(b,gb)/area<.9 or min(overlap(cells[1],gb),overlap(cells[2],gb))/area<.10:continue
                    m2=re.fullmatch(r'(Ø?\s*'+N+r'\s*(?:CZ)?\s*[MⓂ]?)\s+([A-Z]\s*[MⓂ]?)',normalize(g['assembled_text']))
                    if m2:spanning.append((g,m2))
                if len(spanning)==1:
                    g,m2=spanning[0];contents[1],contents[2]=m2.groups();framegroups.add(g['group_id'])
            if not framegroups: continue
            text=normalize(contents[1]); m=re.fullmatch(r'(Ø\s*)?('+N+r')\s*(.*)',text)
            # Require tolerance-like cell content; table shapes do not become confirmed GD&T.
            if not m: continue
            suffix=m[3].strip(); sym=normalize(contents[0]); inferred=frame_symbol(image,cells[0])
            explicit=sym in ('⌖','⏥','⏤','○','⌭','∥','⟂','⊥','∠','◎','⌒','⌓','↗','⌰','⌯')
            feature=sym if explicit else inferred
            pos=feature=='⌖'
            if len(cells)==2 and feature not in ('⏥','⏤','○','⌭','⌒','⌓'):continue
            datums=[]; modifiers=[]; reasons=['公差框与文字关联为候选，需核对原图']
            if inferred and not explicit: reasons.append('特征符号由图形启发式检测，尚未确认')
            elif not explicit: reasons.append('特征符号未识别，不能确定几何公差类型')
            if 'CZ' in suffix: modifiers.append('CZ')
            for ch in ('Ⓜ','Ⓛ','Ⓡ'):
                if ch in suffix: modifiers.append(ch)
            if 'M' in suffix:
                if circled_modifier(image,cells[1]):
                    if 'Ⓜ' not in modifiers:
                        modifiers.append('Ⓜ')
                else:
                    reasons.append('OCR读到M，但未能从原图确认圆圈；最大实体修饰符需人工核对')
            if re.sub(r'CZ|Ⓜ|Ⓛ|Ⓡ|[()M\s]','',suffix): reasons.append('公差修饰符存在未解析文字')
            for ci,txt in enumerate(contents[2:],2):
                s=normalize(txt); s=re.sub(r'^([A-Z]) \1$',r'\1',s); dm=re.fullmatch(r'([A-Z])\s*([ⓂⓁⓇM]?)',s)
                if dm:
                    datum_modifier = dm[2] if dm[2] in ('Ⓜ','Ⓛ','Ⓡ') else None
                    if dm[2] == 'M':
                        if circled_modifier(image,cells[ci]):
                            datum_modifier = 'Ⓜ'
                        else:
                            reasons.append('基准后的M未能确认带圈；基准修饰符需人工核对')
                    datums.append({'datum':dm[1],'modifier':datum_modifier,'raw':txt})
                else: reasons.append('基准单元未完整解析：'+txt)
            typ=parse_annotation(feature+'|'+('Ø' if m[1] else '')+m[2],context='gdt')['type'] if feature else '几何公差（类型待确认）'
            items.append(dict(type=typ,value=m[2],zone='diameter' if m[1] else None,quantity=None,unit=None,modifiers=modifiers,datums=datums,feature_symbol=feature,feature_evidence='text' if explicit else 'shape_candidate' if inferred else 'missing',raw_text=' | '.join(contents),group_id=f['candidate_id'],source_groups=sorted(framegroups),bbox_px=b,bbox_scope='whole_frame',status='review',review_reasons=reasons,description=f'{typ}公差带'+('直径' if m[1] else '数值')+f'为{m[2]}。'))
            frames.append({'id':f['candidate_id'],'cells':contents,'cell_bboxes_px':cells,'source_groups':sorted(framegroups)})
            # Preserve overlapped OCR fragments as source evidence, not duplicate dimensions.
            framegroups.update(g['group_id'] for g in rows if overlap(b,g['bbox_px'])/box_area(g['bbox_px'])>=.90)
            items[-1]['source_groups']=sorted(framegroups);frames[-1]['source_groups']=sorted(framegroups)
            used.update(framegroups)
        recover_simple(rows,image,used,items,unit=unit)

        # Surface texture marks such as "L Rz 2.5" are global drawing
        # requirements when they are not attached to a single feature. OCR may
        # read them correctly while the old pipeline left them in remaining_groups.
        for g in rows:
            if g['group_id'] in used:
                continue
            raw = g.get('assembled_text', '').strip()
            text = normalize(raw)
            rm = re.fullmatch(r'(L\s+)?(Ra|Rz|Rt|Rq)\s*('+N+r')\s*(?:[μµu]m)?', text, re.I)
            if not rm:
                continue
            parsed = parse_annotation(text, context='roughness')
            # Keep L as a separate annotation mark; the numeric parameter remains Rz 2.5.
            parsed.update(raw_text=raw, unit='μm')
            items.append(dict(parsed, group_id=g['group_id'],
                              source_groups=[g['group_id']], raw_text=raw,
                              bbox_px=g['bbox_px'], bbox_scope='whole_annotation',
                              status='parsed', review_reasons=[]))
            used.add(g['group_id'])

        matches=[(g,HOLE.fullmatch(normalize(g['assembled_text']))) for g in rows if g['group_id'] not in used]
        matches=[(g,m) for g,m in matches if m]
        # Pair only spatially aligned rows where a positive quantity is present above
        # and a counterbore-like (or missing) prefix appears below. Ambiguity is preserved.
        proposals=[]
        for g,m in matches:
            if not m[1] or int(m[1])<=0 or m[2]: continue
            for h,n in matches:
                if g is h or n[1] or n[2] not in ('','⌴','U') or not near_rows(g['bbox_px'],h['bbox_px']): continue
                if float(n[3])<=float(m[3]): continue
                proposals.append((g,m,h,n))
        counts=Counter(k for g,m,h,n in proposals for k in (g['group_id'],h['group_id']))
        for g,m,h,n in proposals:
            if any(counts[k]!=1 or k in used for k in (g['group_id'],h['group_id'])): continue
            key=f'H{len(pairs)+1:03d}'; q=int(m[1]); pairs.append({'id':key,'source_groups':[g['group_id'],h['group_id']],'status':'review'})
            items.append(paired_hole_item(m,g,n,h,q,key)); used.update((g['group_id'],h['group_id']))
        for g,m in matches:
            if g['group_id'] in used: continue
            # Standalone diameter+depth only when explicit depth glyph or OCR V is present.
            # Other bare pairs are retained unresolved (e.g., limit dimensions).
            if not m[4]: continue
            if m[2]=='⌵': continue  # countersink angle requires separate grammar
            role='沉孔' if m[2]=='⌴' else '主孔' if not m[2] else '孔'
            items.extend(hole_parts(m,g,int(m[1]) if m[1] else None,role,g['group_id'])); used.add(g['group_id'])
        recover_oriented_annotations(rows,ocr,image,used,items,unit=unit,excluded_groups=excluded_groups)
        associate_position_features(rows,items,unit=unit)
        rest=[g for g in groups if g['group_id'] not in used]
        return dict(version=VERSION,image_name=ocr.get('image_name'),image_size_px=size,api_tokens=0,items=items,frames=frames,hole_groups=pairs,remaining_groups=rest,counts=dict(complex_items=len(items),hole_groups=len(pairs),frames=len(frames),review_items=sum(i['status']=='review' for i in items),remaining_groups=len(rest)),note='候选非最终指标；行级坐标不可当作子项精确坐标；不自动补符号或编号。')

    def save(d,folder):
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'result.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        (folder/'summary.json').write_text(json.dumps(d['counts'],ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['# 复杂标注解析（候选）','','|组|类型|值|数量|关联对象|原始文字|复核原因|','|---|---|---|---|---|---|---|']
        for i in d['items']:
            vals=[i['group_id'],i['type'],i['value'],i['quantity'] if i['quantity'] is not None else '—',i.get('feature') or '—',i['raw_text'],'；'.join(i['review_reasons'])]
            lines.append('| '+' | '.join(str(v).replace('|','\\|').replace('\n',' ') for v in vals)+' |')
        lines+=['','## 其余标注（原样保留，交给原有规则或后续复核）','']
        lines += [f"- {g['group_id']}: {g['assembled_text']}" for g in d['remaining_groups']]
        (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    def find_latest(root,filename,image_name):
        candidates=[]
        for p in root.glob('*/'+filename):
            try:
                if read(p).get('image_name')==image_name: candidates.append(p)
            except (OSError,ValueError): continue
        if not candidates: raise ValueError(f'未找到 {image_name} 对应的 {filename}，请指定实际路径')
        return max(candidates,key=lambda p:(p.stat().st_mtime,str(p)))
    return _MergedNamespace(**locals())


# C12.46-S3: semantic normalization of already-recognized linear measurements.
# Reference answers define the vocabulary, not a lookup table for recognition.
def normalize_linear_dimensions(data, lines=(), source=None, page=1):
    """Use only source text/geometry; never add measurements or replace nominal/tolerance."""
    import math
    import statistics
    from collections import Counter
    generic={'距离','长度','宽度','高度','厚度','深度','坐标尺寸'}
    labels={
        '厚度':r'板厚|壁厚|总厚|厚度|料厚|片厚|thickness|wandstärke|blechdicke|\bdicke\b',
        '宽度':r'槽宽|孔宽|开口宽|宽度|总宽|带宽|\bwidth\b|nutbreite|\bbreite\b',
        '高度':r'中心高度|定位高度|总高|高度|\bheight\b|\bhöhe\b|\bhoehe\b',
        '深度':r'槽深|孔深|深度|\bdepth\b|\btiefe\b',
        '长度':r'轴向长度|轴向总长|总长度|全长|总长|伸出长度|压装长度|\blength\b|\blänge\b|\blaenge\b',
        '距离':r'中心距|圆心距|间距|定位距离|轴向定位距离|中心线[上下]|中心线[的]?距离|\bspacing\b|\bdistance\b|\babstand\b',
    }
    def number(v):
        try:return Decimal(str(v).replace(',','.').strip())
        except (ArithmeticError,ValueError,TypeError):return None
    def box(x):
        b=x.get('bbox_px')
        if not isinstance(b,(tuple,list)) or len(b)!=4:return None
        try:a,b_,c,d=map(float,b)
        except (ValueError,TypeError):return None
        return (a,b_,c,d) if a<c and b_<d else None
    def hits(s):
        # A generic word followed by its numeric value or an explicit
        # feature name is interpreted; welds and characters are separate.
        if re.search(r'焊缝|焊脚|字符|刻字|文字|螺纹|沉孔|倒角',s):return set()
        return {t for t,pat in labels.items() if re.search(pat,s,re.I)}
    def raw_match(s,v,t):
        if t not in hits(s):return False
        # Only an explicit single-dimension label, not a paragraph with many values.
        if len(s)>90 or re.search(r'备注|技术要求|型号|图号|材料|尺寸表|数量',s):return False
        m=re.search(labels[t]+r'\s*(?:为|[:：=])?\s*([0-9]+(?:[.,][0-9]+)?)',s,re.I)
        return bool(m and number(m[1])==v)
    def confirmed(r):
        return bool(r.get('inspection_confirmed') or r.get('human_confirmed') or r.get('manual_override') or r.get('review_state') in ('人工确认','人工已确认') or r.get('status') in ('confirmed','approved','human_confirmed'))
    def size(b):return min(b[2]-b[0],b[3]-b[1])
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def intersect(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    def area(b):return (b[2]-b[0])*(b[3]-b[1])
    line_data=[]
    for l in lines:
        b=box(l);txt=str(l.get('text') or '').strip()
        if b and txt and (l.get('confidence') is None or l.get('confidence',0)>=.84):
            line_data.append((b,txt))
    # PDF vector geometry: identify narrow bounded parallel profiles, not the
    # direction of the text. An actual opposing arrow pair is mandatory.
    profile=None
    if source and Path(source).suffix.lower()=='.pdf':
        try:
            import pymupdf
            from vector_dim import arrow_paths
            with pymupdf.open(str(source)) as doc:
                pg=doc[page-1]
                if not pg.rotation:
                    w,h=data['image_size_px'];sx=w/pg.rect.width;sy=h/pg.rect.height
                    drawings=pg.get_drawings()
                    widths=Counter(round(x.get('width') or 0,3) for x in drawings if x.get('type')=='s' and (x.get('width') or 0)>0)
                    # Separate true contours from thin dimension/extension strokes.
                    levels=sorted(k for k,v in widths.items() if v>=8)
                    if len(levels)>=2 and levels[-1]>=1.55*levels[0]:
                        thin=levels[0];thick=next((k for k in levels if k>=1.7*thin),None)
                        if thick:
                            _,ar=arrow_paths(pg,list(pg.rect))
                            arrows=[(tuple(map(float,a)),tuple(map(float,u)),float(hl)) for a,u,hl in ar]
                            segments=[[],[]];slants=[]
                            for path in drawings:
                                wid=path.get('width') or 0
                                if path.get('type') not in ('s','fs') or path.get('color') is None or max(path['color'])>.75:continue
                                for item in path['items']:
                                    if item[0]!='l':continue
                                    P,Q=item[1:];dx=abs(P.x-Q.x);dy=abs(P.y-Q.y)
                                    if wid>=thick*.9:
                                        if dx<=.25 and dy>2:segments[0].append(((P.x+Q.x)/2,min(P.y,Q.y),max(P.y,Q.y)))
                                        if dy<=.25 and dx>2:segments[1].append(((P.y+Q.y)/2,min(P.x,Q.x),max(P.x,Q.x)))
                                    elif min(dx,dy)>1 and .25<dx/dy<4:
                                        slants.append((P.x,P.y,Q.x,Q.y))
                            # CAD exporters frequently split a continuous contour
                            # into several collinear segments at vertices.
                            for axis in (0,1):
                                merged=[]
                                for pos,lo,hi in sorted(segments[axis]):
                                    if merged and abs(merged[-1][0]-pos)<.20 and lo<=merged[-1][2]+.35:
                                        P,L,H=merged[-1];merged[-1]=(P,min(lo,L),max(hi,H))
                                    else:merged.append((pos,lo,hi))
                                segments[axis]=merged
                            if arrows and sum(map(len,segments))<10000:profile=(sx,sy,arrows,segments,slants)
        except (OSError,ValueError,TypeError,ImportError,RuntimeError,IndexError):profile=None

    def profile_type(b,p):
        if not profile or p.get('basic') or p.get('reference') or p.get('limit_mode') or p.get('fit'):return None
        sx,sy,arrows,segments,slants=profile
        x,y,X,Y=b[0]/sx,b[1]/sy,b[2]/sx,b[3]/sy
        cx,cy=(x+X)/2,(y+Y)/2
        textheight=min(X-x,Y-y);v=number(p.get('value'))
        if v is None or v<=0:return None
        candidates=[]
        for a in (0,1):
            # In engineering PDFs some vertical dimensions have horizontal
            # captions. Match the arrow baseline and the caption itself.
            u,z=(cx,cy) if a==0 else (cy,cx)
            L,R=(x,X) if a==0 else (y,Y)
            T,B=(y,Y) if a==0 else (x,X)
            nearby=[]
            for pt,vec,hl in arrows:
                if abs(vec[a])<.98:continue
                A,C=pt[a],pt[1-a]
                if max(T-C,C-B,0)>max(2,.35*textheight) or max(L-A,A-R,0)>6*textheight:continue
                nearby.append((A,C,vec[a],hl))
            for j,(A,C,sign,hl) in enumerate(nearby):
                for D,E,s2,hl2 in nearby[j+1:]:
                    span=abs(D-A)
                    if sign*s2>=0 or abs(C-E)>max(.5,.14*min(hl,hl2)) or span<2 or span>textheight*2.6:continue
                    # Use plausible scales only as a sanity check, not as a dimension value.
                    ratio=span/float(v)
                    if not .35<ratio<35:continue
                    lo,hi=sorted((A,D));base=(C+E)/2
                    # Caption can sit outside an outward arrow pair but must be connected
                    # along the same baseline, not merely near another annotation.
                    gap=max(L-hi,lo-R,0)
                    if gap>3.5*textheight:continue
                    score=abs(z-base)/max(textheight,1)+gap/max(textheight,1)
                    candidates.append((score,a,lo,hi,base,span))
        candidates.sort()
        if not candidates:return None
        supported=[]
        for cand in candidates:
            score,a,lo,hi,base,span=cand
            if span>textheight*.65:continue
            seg=segments[a];tol=max(.5,span*.10);pairs=[]
            # Only evaluate geometrically aligned edges; avoid quadratic work
            # on all drawing segments.
            left=[(l,A,B) for l,A,B in seg if abs(l-lo)<=tol]
            right=[(r,C,D) for r,C,D in seg if abs(r-hi)<=tol]
            for l,A,B in left:
                for r,C,D in right:
                    overlap=min(B,D)-max(A,C)
                    if overlap<max(2.2*span,3):continue
                    if min(B,D)<=base+tol:
                        dist=base-min(B,D);near=abs(B-D)
                    elif max(A,C)>=base-tol:
                        dist=max(A,C)-base;near=abs(A-C)
                    else:continue
                    if dist>7*textheight or near>max(1,.3*span):continue
                    pairs.append((dist,overlap,l,r,max(A,C),min(B,D)))
            if not pairs:continue
            dist,overlap,l,r,A,B=min(pairs)
            hatch=0
            for u,v0,U,V in slants:
                if a==1:u,v0,U,V=v0,u,V,U
                if min(u,U)<=l+tol and max(u,U)>=r-tol and min(v0,V)>=A-tol and max(v0,V)<=B+tol:hatch+=1
            # Very narrow profiles with long co-extending edges are a width;
            # hatching between these edges establishes material thickness.
            typ='厚度' if hatch>=3 else '宽度'
            supported.append((score,typ,cand,{'method':'paired_pdf_arrows_and_parallel_contours','axis':a,'arrow_span_pt':span,'contour_overlap_pt':overlap,'hatch_lines':hatch}))
        if not supported:return None
        best=supported[0]
        if any(q[0]<best[0]+.35 and (q[2][1]!=best[2][1] or max(abs(q[2][2]-best[2][2]),abs(q[2][3]-best[2][3]))>1) for q in supported[1:]):return None
        return best[1],best[3]

    # Orthographic shaft/profile context: independently recognized diameter
    # callouts fix the transverse direction. Only classify a perpendicular
    # measurement lying between two such callouts in the same local profile.
    anchor_rows=[]
    for r in data.get('items',[]):
        q=r.get('parsed') or {};b=box(r);e=r.get('evidence') or {}
        raw=' '.join(map(str,r.get('raw_texts') or []))
        if q.get('type')!='直径' or not b or q.get('quantity',1) not in (1,None) or q.get('reference'):continue
        if not (re.search(r'[Ø⌀Φφ]',raw) or e.get('c1239_diameter') or r.get('semantic_geometry',{}).get('kind')=='circle_tangent_dimension'):continue
        bw,bh=b[2]-b[0],b[3]-b[1]
        if max(bw,bh)<1.7*min(bw,bh):continue
        axis=1 if bw>bh else 0    # axial direction perpendicular to diameter
        anchor_rows.append((b,axis,center(b)))
    def axial_type(b,p):
        bw,bh=b[2]-b[0],b[3]-b[1]
        if max(bw,bh)<1.8*min(bw,bh) or p.get('reference') or p.get('basic') or p.get('limit_mode') or p.get('fit'):return None
        axis=0 if bw>bh else 1
        c=center(b);height=min(bw,bh)
        if p.get('upper_deviation') is None or p.get('lower_deviation') is None:return None
        # Exclude tiny values where missing GD&T symbols are a common hazard.
        if number(p.get('value'))<Decimal('0.5'):return None
        candidates=[]
        for j,(A,a,C) in enumerate(anchor_rows):
            if a!=axis:continue
            for B,e,D in anchor_rows[j+1:]:
                if e!=axis:continue
                length=abs(C[axis]-D[axis])
                if length<5*max(size(A),size(B)) or length>35*max(size(A),size(B)):continue
                if abs(C[1-axis]-D[1-axis])>2.0*max(A[3-axis]-A[1-axis],B[3-axis]-B[1-axis],height):continue
                if not min(C[axis],D[axis])+height<c[axis]<max(C[axis],D[axis])-height:continue
                distance=max(0,min(C[1-axis],D[1-axis])-c[1-axis],c[1-axis]-max(C[1-axis],D[1-axis]))
                if distance>max(8*height,.48*length):continue
                candidates.append((distance,A,B))
        if not candidates:return None
        distance,A,B=min(candidates,key=lambda x:x[0])
        return '长度',{'method':'perpendicular_between_verified_diameter_callouts','diameter_boxes':[list(A),list(B)],'axis':axis}

    audit=[]
    for row in data.get('items',[]):
        p=row.get('parsed') or {};old=p.get('type');v=number(p.get('value'));b=box(row)
        if old not in generic or not b or v is None or not v.is_finite() or confirmed(row) or p.get('components') or p.get('datums') or row.get('bbox_scope')=='whole_text_group':continue
        # Preserve valid specific semantics unless explicitly contradicted by the
        # source text. Never replace an existing type based only on orientation.
        ev={};typ=None;subject=None
        own=[str(s) for s in row.get('raw_texts',[]) if s]
        own+= [t for q,t in line_data if intersect(b,q)>=.7*min(area(b),area(q)) and area(q)<5*area(b)]
        explicit={k for k in labels for t in own if raw_match(t,v,k)}
        if len(explicit)==1:typ=next(iter(explicit));ev={'method':'explicit_dimension_label'}
        if not typ:
            feature=str(p.get('feature') or '')
            hs=hits(feature)
            if len(hs)==1 and row.get('semantic_geometry') and '深度' not in hs:typ=next(iter(hs));ev={'method':'existing_feature_evidence'};subject=feature
        if not typ and old in ('距离','长度'):
            hit=profile_type(b,p)
            if hit:typ,ev=hit
        if not typ and old=='距离' and p.get('context')=='dimension':
            hit=axial_type(b,p)
            if hit:typ,ev=hit
        if not typ or typ==old:continue
        old_desc=row.get('description') or p.get('description') or ''
        if subject:
            phrase=subject if subject.endswith(typ) else subject+'的'+typ
            # Preserve identified view prefix, and all original tolerance wording.
            desc=re.sub(r'(?:所标注的)?(?:竖直方向的|水平(?:方向)?的)?(?:距离|长度|宽度|高度|厚度|深度)(?=均?为|不得|不小于|不大于)',phrase,old_desc,count=1)
        else:
            desc=re.sub(r'(?:竖直方向的|水平(?:方向)?的)?'+re.escape(old)+r'(?=均?为|不得|不小于|不大于)',typ,old_desc,count=1)
        if desc==old_desc:
            # This occurs for nonstandard or contradictory descriptions; build a
            # consistent description only when the scalar fields are complete.
            q=dict(p,type=typ,feature=subject or typ,status='parsed',unit=p.get('unit') or 'mm')
            try:desc=describe(q).replace('共1处，','')
            except (KeyError,ValueError,TypeError,ArithmeticError):continue
        p['type']=typ;p['description']=row['description']=desc
        if subject:p['feature']=subject
        row.setdefault('evidence',{})['linear_semantics_s3']={'before':old,'after':typ,**ev}
        audit.append({'id':row.get('id'),'before':old,'after':typ,'evidence':ev})
    return audit

def worksheet_finish_s4(data, lines):
    """Local worksheet-only reconciliation. Reference files and drawing IDs are never read."""
    import copy
    from collections import Counter, defaultdict
    audit={'changed':[], 'added':[], 'removed':[]}
    rows=data['items']
    def b(o):
        q=o.get('bbox_px')
        return q if isinstance(q,(list,tuple)) and len(q)==4 and q[0]<q[2] and q[1]<q[3] else None
    def mid(q):return ((q[0]+q[2])/2,(q[1]+q[3])/2)
    def area(q):return (q[2]-q[0])*(q[3]-q[1])
    def ov(a,c):return max(0,min(a[2],c[2])-max(a[0],c[0]))*max(0,min(a[3],c[3])-max(a[1],c[1]))/max(1,min(area(a),area(c)))
    def union(a,c):return [min(a[0],c[0]),min(a[1],c[1]),max(a[2],c[2]),max(a[3],c[3])]
    def clean(t):
        t=normalize(str(t).replace('，','；').replace('、','；'))
        t=re.sub(r'(\d{3,5}/\d{3,5})\s+(?=\d)',r'\1:',t)
        return re.sub(r'\s+','',t).replace('º','°').replace('–','-')
    def safe(r):return not (r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('human_confirmed') or r.get('bbox_scope')=='unresolved_original_number')
    records=[]
    for l in lines:
        for x in [l]+l.get('ocr_alternatives',[]):
            q=b(x) or b(l); t=clean(x.get('text',''));c=x.get('confidence',l.get('confidence'))
            if q and t and (c is None or c>=.83):records.append((q,t,float(c if c is not None else 1),x.get('ocr_pass') or l.get('ocr_pass') or 'pdf'))
    def find(t):return [q for q,s,c,_ in records if t in s and c>=.85]
    a,c,e=find('总时间'),find('主要组成件'),find('本工作单元表还适')
    if not (a and c and e and find('工作单元表')):return audit
    zone=[0,max(q[3] for q in a),min(q[0] for q in e),min(q[1] for q in c)]
    if zone[1]>=zone[3]:return audit
    def inside(q):return q and zone[0]<=mid(q)[0]<=zone[2] and zone[1]<=mid(q)[1]<=zone[3]
    local=[r for r in records if inside(r[0])]
    notes=[(q,s) for q,s,c,k in records if not inside(q) and k=='pdf']
    def fmt(r,reason,**kw):
        p=r['parsed'];before=copy.deepcopy(p);description=kw.pop('description',None);p.update(kw)
        if description is not None:p['description']=r['description']=description
        if p!=before:
            r.setdefault('evidence',{})['s4']={'reason':reason,'previous':before}
            audit['changed'].append({'id':r['id'],'reason':reason,'value':p.get('value')})
    def add(q,p,raw,reason):
        if not inside(q) or any(b(r) and ov(b(r),q)>.35 for r in rows):return
        id_='S4-'+str(round(q[0]))+'-'+str(round(q[1]))+'-'+str(len(rows))
        p.setdefault('quantity',1);p.setdefault('reference',False);p.setdefault('basic',False)
        p.setdefault('unit','°' if p['type']=='角度' else 'mm')
        for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit','limit_mode','fit','display_value','feature'):p.setdefault(k,None)
        p.update(status='review',context='dimension',datums=[],modifiers=[],through=False)
        desc=p.get('description') or describe(p).replace('共1处，','')
        p['description']=desc
        rows.append(dict(id=id_,number=None,source_number=None,suggested_new_number=None,raw_texts=list(raw),parsed=p,bbox_px=list(q),bbox_scope='whole_annotation',description=desc,evidence={'s4':{'reason':reason,'raw':list(raw)}},original_parsed=copy.deepcopy(p),errors=[],reasons=[reason],status='review',inspection_confirmed=False,inspection_role='reference' if p['reference'] else 'candidate',needs_human_review=True,preview_rule_status='review',review_state='未复核',preview_warnings=[reason],draw_new=False,review_suggestion=None))
        audit['added'].append({'id':id_,'type':p['type'],'value':p['value'],'reason':reason})
    def groups(parse):
        out=[]
        for q,t,c,k in local:
            key=parse(t)
            if key is None:continue
            old=next((g for g in out if g['key']==key and ov(g['q'],q)>.68),None)
            if old:old['passes'].add(k);old['score']=max(c,old['score']);old['raw'].add(t);old['q']=union(old['q'],q)
            else:out.append(dict(key=key,q=list(q),passes={k},score=c,raw={t}))
        return out
    def strong(g):return g['score']>=.90 and (len(g['passes'])>=2 or 'pdf' in g['passes'])
    def txt(r):return ' '.join(clean(t) for t in r.get('raw_texts',[]))
    # Remove only pure variables, never a physical value or an L1-L2 inequality.
    for r in list(rows):
        if not safe(r):continue
        p=r['parsed'];t=txt(r)
        if re.fullmatch(r'\(?[LM]\d?\)?',t,re.I) or re.fullmatch(r'\(?[LM]\d?\)?',clean(p.get('value','')),re.I):
            if not re.search(r'[≤≥=<>±]|\d{2}',t):
                rows.remove(r);audit['removed'].append({'id':r['id'],'reason':'纯变量尺寸'})
    # A lone weak OCR decimal near a small triangle is not sufficient for a weld size.
    # Require an independent local repeat or the full weld annotation.
    for r in list(rows):
        if not safe(r) or not inside(b(r)):continue
        p=r['parsed']; t=txt(r)
        ev=(r.get('evidence') or {}).get('worksheet_evidence') or {}
        fr=ev.get('fragments') or []
        if p.get('type')=='焊脚尺寸' and re.fullmatch(N,t) and '三角符号' in ev.get('rule','') and fr and max(float(x.get('confidence') or 0) for x in fr)<.90:
            corroborating={k for q,s,conf,k in local if s==t and ov(q,b(r))>.45}
            if len(corroborating)<=1 and 'pdf' not in corroborating:
                rows.remove(r);audit['removed'].append({'id':r['id'],'reason':'单次低可信小数且无独立焊缝证据，排除误检'})
    for r in list(rows):
        if not safe(r) or not inside(b(r)):continue
        p=r['parsed'];t=txt(r);desc=r.get('description','');v=str(p.get('value',''))
        if p.get('limit_mode') in ('max','min') and re.fullmatch(r'[≤≥]'+N+r'\([^)]*处\)',t):
            fmt(r,'原图不等式和处数完整保留',type='长度',display_value=('≤' if p['limit_mode']=='max' else '≥')+v)
        m=re.fullmatch(r'(\d+)[xX×]('+N+r')',t)
        if m and p.get('type')=='焊缝长度' and '点固焊' in desc and p.get('quantity')==int(m[1]):
            fmt(r,'点固焊复合标注不能拆掉处数',type='焊接标注',value=m[1]+'×'+m[2],display_value=m[1]+'×'+m[2])
        if p.get('type')=='焊接尺寸' and p.get('weld_leg') and p.get('weld_length'):
            fmt(r,'同一焊接符号的焊脚和焊缝长度合并',type='焊接标注')
        if p.get('type')=='距离' and re.fullmatch(r'弹(?:簧板)?座:'+N+r'±'+N,t) and (b(r)[3]-b(r)[1])>1.7*(b(r)[2]-b(r)[0]):
            fmt(r,'端视图弹簧座竖直定位标注',type='高度',description=f"弹簧板座定位高度为{v} mm，公差为±{str(p.get('upper_deviation')).lstrip('+')} mm。")
        if p.get('type')=='长度' and re.search(r'参考距离|定位距离|竖直方向的距离|所标注的距离',desc):
            fmt(r,'已明确描述为定位距离，类型同步',type='距离')
    for r in rows:
        if not safe(r) or not inside(b(r)):continue
        p=r['parsed'];t=txt(r);v=str(p.get('value',''))
        if p.get('reference') and p.get('type')=='距离' and re.fullmatch(r'\('+N+r'-'+N+r'\)',t) and any('补焊' in x and '焊缝长度' in x and '交汇' in x for _,x in notes):
            fmt(r,'交汇处补焊范围的参考长度',type='长度',description='补焊区域参考长度为'+v.replace('–','～')+' mm。')
        if p.get('reference') and p.get('type')=='距离' and re.fullmatch(N+r'/'+N,v) and re.search(r'\d{3,5}/\d{3,5}',t):
            a_,c_=v.split('/')
            fmt(r,'型号条件尺寸不是上下极限',display_value='('+a_+')/('+c_+')',limit_mode=None,upper_limit=None,lower_limit=None)
    # A truncated vector nominal may be repaired only if another repeated view
    # contains the complete value, and at least two other dimensions establish
    # the same translation between the views, plus a source specification.
    def same_text(a,c):return txt(a)==txt(c) and a['parsed'].get('value')==c['parsed'].get('value')
    for r in rows:
        p=r['parsed'];q=b(r);v=str(p.get('value',''))
        if not safe(r) or not inside(q) or not re.fullmatch(r'\d{2,4}',v) or p.get('upper_deviation') is not None or not (r.get('evidence') or {}).get('c1240'):continue
        for other in rows:
            op=other['parsed'];z=b(other);vv=str(op.get('value',''));up=op.get('upper_deviation');lo=op.get('lower_deviation')
            if not inside(z) or not vv.startswith(v+'.') or not up or not lo or not re.fullmatch(r'[+-]?'+N,str(up)) or not re.fullmatch(r'[+-]?'+N,str(lo)) or Decimal(up)!=-Decimal(lo):continue
            dx,dy=mid(q)[0]-mid(z)[0],mid(q)[1]-mid(z)[1]
            if abs(dy)<100 or abs(dx)>30:continue
            if not any(re.search(r'(?<![\d.])'+re.escape(vv)+r'±'+re.escape(str(up).lstrip('+'))+r'(?![\d.])',t) for _,t in notes):continue
            count=0
            for x in rows:
                if x is r or x is other or not inside(b(x)):continue
                for y in rows:
                    if x is y or y is r or y is other or not inside(b(y)) or not same_text(x,y):continue
                    if abs(mid(b(x))[0]-mid(b(y))[0]-dx)<20 and abs(mid(b(x))[1]-mid(b(y))[1]-dy)<19:count+=1;break
            if count>=2:
                fmt(r,'重复视图平移配准及工艺尺寸互证，修正截断小数',value=vv,upper_deviation=up,lower_deviation=lo,display_value=None,description=f'距离为{vv} mm，公差为±{str(up).lstrip("+")} mm。')
                # Expand truncated text box only to the translated extent of
                # the complete matching label, never use its original position.
                r['bbox_px']=union(q,[q[0],z[1]+dy,q[0]+z[2]-z[0],z[3]+dy]);break
    # For two/three matching positioning labels, a lone generic length is a
    # classification inconsistency only if the same complete raw annotation
    # is independently present on multiple nearby repeated views.
    for r in rows:
        p=r['parsed'];q=b(r)
        if not safe(r) or not inside(q) or p.get('type')!='长度' or not re.fullmatch(N+r'±'+N,txt(r)):continue
        peers=[x for x in rows if x is not r and inside(b(x)) and txt(x)==txt(r) and x['parsed'].get('type')=='距离' and x['parsed'].get('upper_deviation')==p.get('upper_deviation') and x['parsed'].get('lower_deviation')==p.get('lower_deviation')]
        if len(peers)>=2:fmt(r,'重复视图同一定位尺寸的类型一致',type='距离',description=peers[0].get('description','').replace('上组','').replace('下组',''))
    # Full local model-condition strings with damaged delimiters. Model codes
    # must themselves appear in the source page's applicable-model list.
    code_set={m for q,t,c,k in records for m in re.findall(r'[A-Z0-9]{5,}-(\d{3,5})',t) if not inside(q)}
    def model(t):
        m=re.fullmatch(r'[\[({|]?(\d{3,5})/(\d{3,5})[:：]?('+N+r')[\])}|]?',t)
        if not m or m[1] not in code_set:
            m=re.fullmatch(r'1(\d{3,5})/(\d{3,5}):('+N+r')[\])}|]?',t)
        if not m:return None
        # A separator between second model and value must be observable;
        # the compacted source may have lost whitespace, so demand colon
        # unless the code prefix is uniquely known.
        u,v,val=m.groups()
        if u not in code_set or v not in code_set:return None
        if ':' not in t:return None
        return (u+'/'+v,val)
    gg=[g for g in groups(model) if strong(g) or g['score']>=.95 or g['score']>=.91 and any(t.startswith('1') and t.endswith((']',')','}')) for t in g['raw'])]
    def pair(g,h):
        q,z=g['q'],h['q'];H=max(1,(q[3]-q[1]+z[3]-z[1])/2)
        return g is not h and not set(g['key'][0].split('/'))&set(h['key'][0].split('/')) and .55*H<abs(mid(q)[1]-mid(z)[1])<2.1*H and abs(mid(q)[0]-mid(z)[0])<max(H*1.35,.30*max(q[2]-q[0],z[2]-z[0]))
    for g in gg:
        opts=sorted((h for h in gg if pair(g,h)),key=lambda h:abs(mid(g['q'])[1]-mid(h['q'])[1])+.35*abs(mid(g['q'])[0]-mid(h['q'])[0]))
        if not opts:continue
        h=opts[0]
        rev=sorted((k for k in gg if pair(h,k)),key=lambda k:abs(mid(k['q'])[1]-mid(h['q'])[1])+.35*abs(mid(k['q'])[0]-mid(h['q'])[0]))
        if not rev or rev[0] is not g or mid(g['q'])[1]>=mid(h['q'])[1]:continue
        if len(opts)>1 and abs(mid(g['q'])[1]-mid(opts[1]['q'])[1])-abs(mid(g['q'])[1]-mid(h['q'])[1])<4:continue
        q=union(g['q'],h['q']); cs=[dict(model=x['key'][0],value=x['key'][1]) for x in sorted([g,h],key=lambda z:z['key'][0])]
        val='/'.join(x['value'] for x in cs);display='/'.join('('+x['value']+')' for x in cs)
        add(q,dict(type='距离',value=val,display_value=display,reference=True,conditional_sizes=cs,description='型号条件参考距离：'+'；'.join(x['model']+'型号为'+x['value']+' mm' for x in cs)+'。'),sorted(g['raw']|h['raw']),'同位置型号条件两行独立复读')
    # Source quality-table stacked deviations corroborate local fragments;
    # they are not independently output as table dimensions.
    stacks=defaultdict(set)
    for q,t in notes:
        m=re.fullmatch(r'(Ø)?('+N+r')([+-]'+N+r'|0(?:\.0+)?)',t)
        if not m:continue
        dia,v,up=m.groups()
        for z,s in notes:
            lo=re.fullmatch(r'(-'+N+r')(?:\([^)]*\))?',s)
            if lo and 0<z[0]-q[0]<q[2]-q[0]+8 and abs(z[1]-q[1])<25 and abs(z[0]-q[2])<22:
                u=Decimal(up)
                if u>=0:stacks[(bool(dia),v)].add((('+'+str(u) if u else '0'),lo[1]))
    def stacklocal(t):
        m=re.fullmatch(r'\|?([\u4e00-\u9fff]*直径:)?[Ø0]?('+N+r')(-'+N+r')',t)
        if m and m[1]:return (True,m[2],m[3])
        m=re.fullmatch(r'('+N+r')-0(?:\.0+)?',t)
        if m:return (False,m[1],None)
    for g in groups(stacklocal):
        dia,v,lo=g['key']; opts=stacks.get((dia,v),set())
        if len(opts)!=1 or not (strong(g) or g['score']>=.98 or dia and len(g['passes'])>=2 and g['score']>=.85):continue
        up,low=next(iter(opts))
        if lo is not None and Decimal(lo)!=Decimal(low):continue
        if dia or any('整形高度' in t and v in t for _,t in notes):
            typ='直径' if dia else '高度'; feature='打磨焊缝直径' if dia else '整形高度'
            add(g['q'],dict(type=typ,value=v,upper_deviation=up,lower_deviation=low,feature=feature,description=f'{feature}为{v} mm，上偏差{up} mm，下偏差{low} mm。'),sorted(g['raw']),'图中局部残缺读数与原PDF同名工艺字段的完整上下偏差一致')
    for r in rows:
        p=r['parsed'];q=b(r);v=str(p.get('value',''))
        if not safe(r) or not inside(q) or p.get('type')!='长度' or p.get('upper_deviation') is not None:continue
        opts=stacks.get((False,v),set())
        if len(opts)!=1:continue
        up,lo=next(iter(opts))
        if any(ov(q,z)>.8 and re.search(r'压装长度:'+re.escape(v)+re.escape(lo)+r'$',t) and c>=.9 for z,t,c,k in local):
            fmt(r,'压装长度局部读数和PDF检验字段偏差互证',upper_deviation=up,lower_deviation=lo,description=f'压装长度为{v} mm，上偏差{up} mm，下偏差{lo} mm。')
    # Explicit range, corroborated by a source note naming the actual geometric
    # feature. Do not treat arbitrary hyphenated model or weld number as range.
    for g in groups(lambda t:t if re.fullmatch(N+r'-'+N,t) else None):
        if not strong(g):continue
        val=g['key'];a_,c_=val.split('-')
        if Decimal(a_)>=Decimal(c_):continue
        if any(re.search(r'辅助圆距离:?'+re.escape(val)+r'(?![\d.])',t) for _,t in notes):
            add(g['q'],dict(type='距离',value=a_+'–'+c_,limit_mode='range',lower_limit=a_,upper_limit=c_,description=f'辅助圆定位距离为{a_}～{c_} mm。'),sorted(g['raw']),'图形区范围尺寸与原PDF辅助圆距离说明互证')
    # Recovery of complete explicitly angular strings from multiple independent
    # OCR orientations; notes can corroborate a single strong local read.
    def angle(t):
        m=re.fullmatch(r'\(?('+N+r')°(?:±('+N+r')([°′\']))?\)?',t)
        if not m:return None
        if t.startswith('(')!=t.endswith(')'):return None
        v,tol,unit=m.groups()
        if not 0<Decimal(v)<=360:return None
        return (v,tol,unit,t.startswith('('))
    for g in groups(angle):
        v,tol,u,ref=g['key']
        proven=strong(g) or (g['score']>=.92 and tol and any(re.search(r'(?<![\d.])'+re.escape(v)+'°±'+re.escape(tol)+(r'°?' if u=='°' else r'[′\']'),t) for _,t in notes))
        if not proven:continue
        if not tol and not ref:continue
        q=g['q'];p=dict(type='角度',value=v,unit='°',reference=ref,display_value=('('+v+'°)' if ref else v+'°'),description=('参考角度' if ref else '角度')+'为'+v+'°'+(f'，公差为±{tol}{u}' if tol else '')+'。')
        if tol:p.update(upper_deviation='+'+tol+(u if u!='°' else ''),lower_deviation='-'+tol+(u if u!='°' else ''))
        add(q,p,sorted(g['raw']),'完整角度字符及度/分符号多方向复读或原PDF互证')
    data.setdefault('counts',{})['total']=len(rows)
    return audit

def refine_s5(data, lines, image=None):
    """图纸局部证据复核。只读同页文字、标注及图像，不依赖图号或参考集。"""
    import copy
    from collections import defaultdict
    rows=data['items']
    log=[]
    def center(b):
        return (b[0]+b[2])/2,(b[1]+b[3])/2
    def cover(a,b):
        return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    def overlap(a,b):
        area=lambda q:(q[2]-q[0])*(q[3]-q[1])
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min(area(a),area(b)))
    def edit(r,why,desc,**changes):
        p=r['parsed']
        before=copy.deepcopy(p)
        p.update(changes)
        if desc:r['description']=p['description']=desc
        if p==before:return
        r.setdefault('evidence',{}).setdefault('s5',[]).append(dict(reason=why,previous=before))
        log.append([r['id'],why])
    def add(q,raw,typ,v,desc,reason,**more):
        if any(r.get('bbox_px') and overlap(q,r['bbox_px'])>.35 for r in rows):return
        ident='S5-%d-%d'%(round(q[0]),round(q[1]))
        if any(r['id']==ident for r in rows):return
        p=dict(type=typ,value=v,display_value=None,raw_text=raw,normalized_text=normalize(raw),
               context='dimension',status='review',quantity=1,unit='°' if typ=='角度' else 'mm',
               basic=False,reference=False,description=desc,fit=None,feature=None,datums=[],modifiers=[],
               through=False,limit_mode=None,upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None)
        p.update(more)
        rows.append(dict(id=ident,parsed=p,original_parsed=copy.deepcopy(p),raw_texts=[raw],description=desc,
             number=None,source_number=None,suggested_new_number=None,bbox_px=list(q),bbox_scope='whole_annotation',
             status='review',inspection_confirmed=False,inspection_role='reference' if p['reference'] else 'candidate',
             evidence={'s5':[dict(reason=reason,raw=raw)]},review_suggestion=None,review_state='未复核',
             preview_rule_status='review',preview_warnings=[reason],needs_human_review=True,draw_new=False,errors=[],reasons=[reason]))
        log.append([ident,reason])
    def discard(r,why):
        log.append([r['id'],why,r.get('raw_texts'),r.get('bbox_px'),r.get('source_number')])
        rows.remove(r)
    obs=[]
    for l in lines:
        for x in [l]+(l.get('ocr_alternatives') or []):
            q=x.get('bbox_px') or l.get('bbox_px')
            score=x.get('confidence')
            if not q or len(q)!=4 or score is not None and score<.8:continue
            t=re.sub(r'\s+','',normalize(x.get('text') or '')).replace('–','-').replace("'",'′')
            obs.append((q,t,float(score if score is not None else 1),x.get('ocr_pass') or l.get('ocr_pass') or 'pdf'))
    pdf=[(q,t) for q,t,c,k in obs if k=='pdf']
    def find(part):return [q for q,t in pdf if part in t]
    a,e,f=find('总时间'),find('本工作单元表还适'),find('主要组成件')
    sheet=bool(a and e and f and find('工作单元表'))
    def inside(q):return sheet and max(x[3] for x in a)<center(q)[1]<min(x[1] for x in f) and center(q)[0]<min(x[0] for x in e)
    local=[o for o in obs if inside(o[0])]
    notes='\n'.join(t for q,t in pdf if not inside(q))
    # Repeated datum target symbols: same nominal, aligned stacked labels,
    # matching font height and sequential distinct target indices.
    targets=defaultdict(dict)
    codes=[(q,t) for q,t in pdf if re.fullmatch('[A-Z][1-9]',t)]
    for q,v in pdf:
        if not re.fullmatch(N,v):continue
        h=q[3]-q[1]
        for z,tag in codes:
            if .8*h<z[1]-q[1]<1.1*h and .2*h<q[0]-z[0]<.55*h and abs(z[3]-z[1]-h)<.1*h:
                targets[tag[0],v][tag]=cover(q,z)
    for (letter,v),group in targets.items():
        if not all(letter+str(j) in group for j in (1,2,3)):continue
        for tag,q in group.items():
            add(q,v+' '+tag,'基准目标',v,f'基准{letter}的目标区域{tag}为直径{v} mm的圆形区域。','同组连续目标代号和上栏直径成组对齐',display_value='Ø'+v,feature=tag)
    # A detail scale caption governs the dimensions immediately above it.
    captions=[]
    for q,t in pdf:
        m=re.fullmatch(r'(\d+)PLACES[;,]?SCALE:\d+:\d+',t,re.I)
        if m:captions.append((q,int(m[1])))
    for q,num in captions:
        h=q[3]-q[1];x,y=center(q)
        if not 2<=num<=100:continue
        region=[]
        for r in rows:
            z=r.get('bbox_px')
            if not z:continue
            X,Y=center(z)
            if x-29*h<X<x+9*h and 1*h<y-Y<34*h:region.append(r)
        if len(region)<2 or not any('局部放大图' in (r.get('description') or '') for r in region):continue
        for r in region:
            p=r['parsed']
            if r.get('human_confirmed') or r.get('inspection_confirmed') or p.get('quantity')!=1 or p.get('type') not in ('直径','距离','角度'):continue
            if re.search(r'\d+处|\d+[x×X]',str(r.get('raw_texts'))+str(r.get('description'))):continue
            edit(r,'局部视图 PLACES 与比例标题',f'该局部结构共{num}处。'+r['description'],quantity=num)
    # Angular tolerance suffixes must not be dropped during serialization.
    minutes=[(q,m[1],m[2]) for q,t,c,k in local if (m:=re.fullmatch('('+N+')°±('+N+')′',t)) and c>=.90]
    for q,v,u in minutes:
        if f'{v}°±{u}′' in notes:
            add(q,f'{v}°±{u}′','角度',v,f'角度为{v}°，公差为±{u}′。','角分符号与检验栏复核',upper_deviation='+'+u+'′',lower_deviation='-'+u+'′')
    for r in list(rows):
        if r.get('human_confirmed') or r.get('inspection_confirmed') or not r.get('bbox_px'):continue
        q=r['bbox_px'];p=r['parsed'];typ=p.get('type');v=str(p.get('value') or '')
        ev=r.get('evidence') or {};x,y=center(q);h=max(1,q[3]-q[1])
        raw=' '.join(map(str,r.get('raw_texts') or []))
        if typ=='角度':
            u=str(p.get('upper_deviation') or '');lo=str(p.get('lower_deviation') or '')
            if re.fullmatch(S,u) and re.fullmatch(S,lo):
                suffix='°' if '°' in raw or '°' in r.get('description','') else ''
                unsigned=u.lstrip('+')
                if any(t==v+'°±'+unsigned+'′' and overlap(z,q)>.35 for z,t,c,k in local):suffix='′'
                elif any(t==v+'°±'+unsigned and overlap(z,q)>.35 for z,t,c,k in local) and any(a_==unsigned and abs(z[0]-q[0])<h and val+'°±'+a_+'′' in notes for z,val,a_ in minutes):
                    suffix='′'
                if suffix and (suffix=='′' or max(abs(Decimal(u)),abs(Decimal(lo)))<30):
                    desc=r.get('description','')
                    if suffix=='′':desc=f'角度为{v}°，公差为±{unsigned}′。'
                    edit(r,'角度偏差单位复核',desc,upper_deviation=u+suffix,lower_deviation=lo+suffix,basic=bool(p.get('basic')))
        if not r.get('source_number') and typ=='圆跳动' and any(t=='DIAMETERS' and 0<x-z[2]<14*h and abs(center(z)[1]-y)<.6*h for z,t,c,k in obs) and any('TOLERANCES' in t and 0<y-z[1]<5*h and abs(x-z[0])<18*h for z,t,c,k in obs):
            discard(r,'标题栏通用直径公差');continue
        # Conservative vote on the same signed tolerance at the same location.
        if typ in ('距离','长度') and re.fullmatch(N+r'±'+N,raw):
            votes=defaultdict(set)
            for z,t,c,k in obs:
                if c>.93 and overlap(q,z)>.78 and re.fullmatch(N+r'±'+N,t) and t.split('±')[1]==raw.split('±')[1]:
                    votes[t].add(k)
            winners=[t for t,ks in votes.items() if len(ks)>=4]
            if len(winners)==1 and winners[0]!=raw and len(votes.get(raw,()))<=1 and not r.get('source_number'):
                new,tol=winners[0].split('±')
                if len(new)==len(v) and sum(a!=b for a,b in zip(new,v))==1:
                    edit(r,'同区域同偏差四路以上OCR一致',f'{typ}为{new} mm，公差为±{tol} mm。',value=new,display_value=None)
        if not inside(q) or r.get('source_number'):continue
        if typ=='距离' and re.fullmatch(r'\d+\.\d+',raw) and p.get('upper_deviation') is None and 'geometry_evidence' in ev and len(ev.get('source_fragments',[]))==1:
            matches=[c for z,t,c,k in local if t==v and overlap(q,z)>.6]
            if len(matches)==1 and matches[0]<.88 and h<.006*data['image_size_px'][1] and any(t!=v and '±' in t and z[0]<x<z[2] and overlap(q,z)>.8 and z[2]-z[0]>1.8*(q[2]-q[0]) for z,t,c,k in local):
                discard(r,'孤立弱读数紧贴已有完整尺寸');continue
        if typ=='距离' and v.startswith('.'):
            hits={t for z,t,c,k in local if overlap(q,z)>.55 and c>.90 and re.fullmatch('中心线[上下]:\\d+'+re.escape(v)+'±'+N,t)}
            if len(hits)==1:
                t=hits.pop();val,tol=t.split(':')[1].split('±')
                edit(r,'中心线完整标注补回整数位',f'{t[:4]}的定位距离为{val} mm，公差为±{tol} mm。',value=val,display_value=None,upper_deviation='+'+tol,lower_deviation='-'+tol)
        if typ=='直径' and p.get('upper_deviation') is None and any('打磨焊缝直径' in t and overlap(z,q)>.35 for z,t,c,k in local):
            peers={(i['parsed']['upper_deviation'],i['parsed']['lower_deviation']) for i in rows if i is not r and i['parsed'].get('value')==v and i['parsed'].get('type')=='直径' and '打磨焊缝直径' in i.get('description','') and i['parsed'].get('lower_deviation')}
            if len(peers)==1:
                up,lo=peers.pop()
                if any(t.endswith(v+lo) and overlap(q,z)>.3 for z,t,c,k in local):
                    edit(r,'同名直径、下偏差与完整标注互证',f'打磨焊缝直径为{v} mm，上偏差{up} mm，下偏差{lo} mm。',upper_deviation=up,lower_deviation=lo)
        if typ=='距离' and p.get('limit_mode')=='range':
            val=v.replace('–','-')
            m=re.search('上下各焊接上?(\\d+)处',notes)
            if m and '焊缝宽度:'+val in notes.replace('--','-'):
                qty=2*int(m[1]);edit(r,'内部焊缝宽度及上下处数',f'上下共{qty}处焊缝，宽度为{v} mm。',quantity=qty,type='焊缝宽度')
            for leg in set(re.findall('焊趾高:('+N+')',notes)):
                if val in notes and any(t==leg+val and overlap(q,z)>.5 for z,t,c,k in local) and any(i['parsed'].get('weld_leg') and str(i['parsed']['weld_leg'])==leg for i in rows):
                    edit(r,'焊脚与范围连写，同页焊接标注互证',f'焊脚尺寸为{leg} mm，焊缝长度为{v} mm。',type='焊接标注',value=leg+'；'+v,display_value=leg+'；'+v,weld_leg=leg,weld_length=v,limit_mode=None,upper_limit=None,lower_limit=None)
    for q,t,c,k in local:
        m=re.fullmatch('('+N+')±('+N+')\\(此夹片在加强环面\\)',t)
        if m and c>=.90 and t.split('(')[0] in notes:
            add(q,t,'距离',m[1],f'加强环面夹片的定位距离为{m[1]} mm，公差为±{m[2]} mm。','图中夹片说明与检验栏互证',upper_deviation='+'+m[2],lower_deviation='-'+m[2])
        m=re.fullmatch('('+N+')°±('+N+')%',t)
        if m and c>.95 and any(s==t[:-2] and overlap(q,z)>.6 for z,s,_,_ in local):
            v,u=m.groups()
            if any(abs(q[0]-z[0])<8 and abs(q[1]-z[1])>2*(q[3]-q[1]) and re.fullmatch(N+'°±'+re.escape(u)+'%',s) and re.search(re.escape(s.split('°')[0])+'°±'+re.escape(u)+r'(?:\.0+)?°',notes) for z,s,_,_ in local ) or re.search(re.escape(v)+'°±'+re.escape(u)+r'(?:\.0+)?°',notes):
                add(q,t,'角度',v,f'角度为{v}°，公差为±{u}°。','角度末尾百分号由同列视图及检验角度校正',upper_deviation='+'+u+'°',lower_deviation='-'+u+'°')
        m=re.fullmatch(r'\(('+N+r')°\)',t)
        if m and c>.90 and any(i['parsed'].get('type')=='角度' and i['parsed'].get('reference') and i.get('bbox_px') and abs(i['bbox_px'][0]-q[0])<10 and abs(i['bbox_px'][1]-q[1])>2*(q[3]-q[1]) for i in rows):
            add(q,t,'角度',m[1],f'参考角度为{m[1]}°。','同列重复视图的带括号参考角度',reference=True,display_value=t)
    # Split vertical clamp dimension. Never default the tolerance from the table.
    for q,t,c,k in local:
        if t!='夹片:':continue
        for z,v,score,_ in local:
            if not re.fullmatch(N,v) or score<.95 or not (0<q[1]-z[3]<q[3]-q[1] and abs(center(q)[0]-center(z)[0])<8):continue
            for a_,s_,_,_ in local:
                m=re.fullmatch(r'[±+]('+N+r')\(加强环面\)',s_)
                if m and abs(a_[3]-z[1])<8 and abs(center(a_)[0]-center(z)[0])<8 and v+'±'+m[1] in notes:
                    u=m[1]
                    add(cover(q,a_),t+v+s_,'距离',v,f'夹片距加强环面的距离为{v} mm，公差为±{u} mm。','纵排夹片尺寸及同名工艺表互证',upper_deviation='+'+u,lower_deviation='-'+u)
    # Measurement frames and revision triangles are verified on original pixels.
    if image is not None:
        import numpy as np
        def patch(box):
            return np.asarray(image.crop(tuple(round(x) for x in box)).convert('L'))<168
        def runs(bits):
            return int(np.count_nonzero(np.diff(np.r_[0,np.asarray(bits,dtype=int),0])==1))
        for r in list(rows):
            q=r.get('bbox_px');p=r['parsed'];v=str(p.get('value',''))
            if not q or r.get('human_confirmed') or r.get('inspection_confirmed'):continue
            x,y=center(q);h=q[3]-q[1];w=q[2]-q[0]
            if min(h,w)<4:continue
            if p.get('type')=='基本尺寸' and not r.get('source_number') and re.fullmatch(r'0\.\d+',v) and q[0]>2*h:
                # A framed tolerance with one/two concentric rings has a different
                # topology from a standalone boxed basic dimension.
                roi=patch([q[0]-1.8*h,y-.28*h,q[0]+.2*h,y+.28*h])
                if roi.size==0:continue
                
                # Locate actual left border of number cell before reading rings.
                borders=np.where(roi.mean(axis=0)>.93)[0]
                if len(borders)<2 or borders[-1]-borders[0]<.85*h:continue
                left,right=borders[0]+2,borders[-1]-1
                inner=roi[:,left:right]
                if inner.shape[1]<.7*h:continue
                count=int(np.median([runs(line) for line in inner]))
                tags={s for z,s,c,k in obs if re.fullmatch('[A-Z]',s) and 0<center(z)[0]-q[2]<h and abs(center(z)[1]-y)<.32*h}
                if count==4 and len(tags)==1:
                    ref=tags.pop()
                    edit(r,'公差框双环及右侧基准',f'相对于基准{ref}的同心度公差为{v} mm。',type='同心度',datums=[ref],basic=False)
                elif count==2 and not tags and any(i['parsed'].get('type')=='同心度' and i.get('bbox_px') and abs(center(i['bbox_px'])[0]-x)<.25*h and .7*h<y-center(i['bbox_px'])[1]<1.4*h for i in rows):
                    edit(r,'叠置公差框单环',f'圆度公差为{v} mm。',type='圆度',basic=False)
            num=(r.get('evidence') or {}).get('numbering') or {}
            if num.get('shape')=='circle' and p.get('type')=='距离' and v.isdigit() and p.get('upper_deviation') is None and h>15 and w<2*h:
                box=patch([x-1.55*h,y-1.55*h,x+1.55*h,y+1.55*h])
                H,W=box.shape
                def line_score(a,b,c,d):
                    xx=np.linspace(a,c,44);yy=np.linspace(b,d,44)
                    return sum(box[max(0,int(H/2+j*h)-2):int(H/2+j*h)+3,max(0,int(W/2+i*h)-2):int(W/2+i*h)+3].any() for i,j in zip(xx,yy))/44
                if any(min(line_score(-w0,b,w0,b),line_score(-w0,b,0,b-1.732*w0),line_score(w0,b,0,b-1.732*w0))>.86 for w0 in (1,1.1,1.2,1.3) for b in (.6,.7,.8,.9)):
                    discard(r,'数字位于完整三角形修订标记内，解除邻近圆号误关联')
            # Compare the actual glyphs following two aligned press-fit lengths.
            if inside(q) and p.get('type')=='长度' and not p.get('upper_deviation') and not r.get('source_number'):
                for i in rows:
                    z=i.get('bbox_px');other=i['parsed'];lo=other.get('lower_deviation');up=other.get('upper_deviation')
                    if not z or not up or not lo or other.get('type')!='长度' or not 1.5*h<abs(q[1]-z[1])<4*h or abs(w-(z[2]-z[0]))>2:continue
                    if not all(any(t.endswith('压装长度:'+str(o['parsed']['value'])+str(lo)) and overlap(k_,o['bbox_px'])>.45 for k_,t,c,k in local) for o in (i,r)):continue
                    def tail(b):
                        return np.asarray(image.crop(tuple(round(x) for x in [b[2],b[1]-.65*h,b[2]+1.65*h,b[3]+.4*h])).convert('L'))<225
                    A,B=tail(q),tail(z)
                    if A.shape!=B.shape or min(A.sum(),B.sum())<12:continue
                    if max(2*(A & np.roll(B,(dy,dx),(0,1))).sum()/(A.sum()+B.sum()) for dy in (-1,0,1) for dx in (-1,0,1))>.72:
                        edit(r,'两处压装长度尾部上下偏差字形相同且下偏差复读一致',f'压装长度为{v} mm，上偏差{up} mm，下偏差{lo} mm。',upper_deviation=up,lower_deviation=lo)
            if inside(q) and p.get('type')=='焊脚尺寸' and p.get('quantity')==1 and not r.get('source_number') and v.isdigit():
                geom=(r.get('evidence') or {}).get('vector_weld') or {}
                g=geom.get('glyph_bbox_px')
                if g and geom.get('symbol_bbox_px') and any(i is not r and i['parsed'].get('type')=='焊脚尺寸' and str(i['parsed'].get('value'))==v and str(i['parsed'].get('quantity'))==v for i in rows):
                    # Compare the weld-tail count to the leg glyph, requiring
                    # a matching peer and identical ink pattern on the left.
                    hh=round(g[3]-g[1]);a_,b_=round(g[0]),round(g[1])
                    mask=np.asarray(image.crop((a_-2,b_-1,round(g[2])+2,b_+hh-1)).convert('L'))<222
                    if 9<=hh<=64 and mask.sum()>9:
                        best=0
                        for dx in range(round(1.1*hh),round(2*hh)):
                            for dy in range(round(.25*hh),round(.85*hh)):
                                other=np.asarray(image.crop((a_-2-dx,b_-1+dy,round(g[2])+2-dx,b_+hh-1+dy)).convert('L'))<222
                                best=max(best,2*(mask&other).sum()/(mask.sum()+other.sum()))
                        if best>.69:
                            edit(r,'尾部数量与焊脚字形重合且同页有相同标注',f'共{v}处角焊缝，焊脚尺寸为{v} mm。',quantity=int(v))
            if not r.get('source_number') and p.get('type')=='距离' and re.fullmatch(r'0\.\d+',v) and not p.get('upper_deviation') and .9*h<w<2*h and x>2*h:
                # Negative edge indication: vertical stem, horizontal minus,
                # baseline below the text. All three strokes are required.
                M=patch([q[0]-.9*h,y-.7*h,q[2],y+1.2*h])
                if h>=12 and M.shape[1]>h:
                    for j in range(round(.3*h),round(.9*h)):
                        if M[round(.36*h):round(1.32*h),j].mean()<.86:continue
                        if not any(vv.mean()>.85 for vv in M[round(.5*h):round(.92*h),j:round(1.2*h)]):continue
                        if not any(vv.mean()>.86 for vv in M[round(1.12*h):round(1.62*h),j:j+round(h)]):continue
                        edit(r,'边缘符号竖线、负号及基线联合验证',f'图示边缘要求为−{v} mm。',type='边缘要求',value='-'+v,display_value='-'+v);break
            if not r.get('source_number') and p.get('type')=='距离' and h>3*w and p.get('upper_deviation') and re.fullmatch(N,v):
                # Vertical diameter prefix. Test a closed ring with a diagonal
                # crossing in the first character, excluding box boundaries.
                z=np.rot90(np.asarray(image.crop(tuple(round(t) for t in q)).convert('L')),3)<155
                if 16<=w<=70 and z.shape[1]>w:
                    glyph=z[:, :int(w)]
                    found=False
                    for cy in range(round(.38*w),round(.65*w)):
                        found=False
                        for cx in range(round(.18*w),round(.63*w)):
                            for rad in range(max(4,round(.15*w)),min(round(.26*w),cx,cy,len(glyph)-cy-1,glyph.shape[1]-cx-1)):
                                if not glyph[cy-1:cy+2,cx-1:cx+2].any():continue
                                ring=sum(glyph[cy+round(rad*dy)-1:cy+round(rad*dy)+2,cx+round(rad*dx)-1:cx+round(rad*dx)+2].any() for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(.7,.7),(-.7,-.7),(.7,-.7),(-.7,.7)))
                                if ring<8:continue
                                sub=glyph[cy-rad+1:cy+rad,cx-rad+1:cx+rad]
                                crossing=any(np.mean([sub[j, max(0,int(rad-1+(j-rad+1)*slope)-1):int(rad-1+(j-rad+1)*slope)+2].any() for j in range(1,len(sub)-1)])>.88 for slope in (-.5,.5))
                                if .18<sub.mean()<.64 and (crossing or max(np.diag(sub).mean(),np.diag(sub[:,::-1]).mean())>.75) and min(np.diag(sub).mean(),np.diag(sub[:,::-1]).mean())<.55:
                                    found=True;break
                            if found:break
                        if found:break
                    if found:
                        edit(r,'首字符圆环与斜划交叉复核',r['description'].replace('距离','直径'),type='直径')
        # A single-source circle may have snapped to the angle on its left.
        # Transfer only to a directly adjacent vertical label in its own candidate list.
        for r in rows:
            num=(r.get('evidence') or {}).get('numbering') or {}
            if r.get('human_confirmed') or r.get('inspection_confirmed') or not r.get('source_number') or num.get('shape')!='circle' or num.get('number_status')!='single_source' or r['parsed'].get('type')!='角度':continue
            box=num.get('bbox_px')
            if not box:continue
            h=box[3]-box[1];x,y=center(box)
            cand=[]
            for i in rows:
                q=i.get('bbox_px')
                if not q or i.get('source_number') or i.get('human_confirmed') or i.get('inspection_confirmed') or i['parsed'].get('type') not in ('距离','长度'):continue
                if i['id'] not in [a.get('id') for a in num.get('candidates',[])]:continue
                if q[3]-q[1]>2*(q[2]-q[0]) and 0<box[1]-q[3]<h and abs(center(q)[0]-x)<.85*h and (i.get('evidence') or {}).get('s5'):cand.append(i)
            if len(cand)==1:
                i=cand[0];n=r['source_number']
                i['source_number']=i['number']=n
                i['evidence']['numbering']=dict(num,dimension_id=i['id'],dimension_text=[i['parsed']['value']],needs_review=True)
                r['source_number']=r['number']=None
                r['evidence']['prior_numbering_s5']=r['evidence'].pop('numbering')
                r['evidence']['numbering']=dict(status='proposed_new',needs_review=True)
                log.append([r['id'],'圆号转至紧邻且多路一致的竖向标注',i['id'],n])
    data.setdefault('counts',{})['total']=len(rows)
    return log


def finish_dimension_types(data, lines=()):
    """Preserve the physical meaning separately from reference/basic attributes."""
    import math, copy
    rows=data['items']; changes=[]
    def change(r,typ,desc,reason):
        p=r['parsed'];before=copy.deepcopy(p)
        p.update(type=typ,description=desc);r['description']=desc
        if before!=p:
            r.setdefault('evidence',{})['semantic_finish_1222']={'reason':reason,'before':before}
            changes.append([r['id'],reason])
    def safe(r):
        return not any(r.get(k) for k in ('human_confirmed','inspection_confirmed','manual_override'))
    for r in rows:
        p=r['parsed']; feature=str(p.get('feature') or ''); desc=r.get('description') or p.get('description') or ''
        if not safe(r) or p.get('type')!='基本尺寸' or not p.get('basic'):continue
        hits={t for t,terms in {'长度':r'伸出长度|轴向长度|总长','宽度':r'槽宽|宽度','高度':r'高度','厚度':r'厚度','深度':r'深度','距离':r'中心距|定位距离'}.items() if re.search(terms,feature)}
        if len(hits)==1:
            change(r,hits.pop(),desc,'已有明确几何特征，理论正确属性独立保留')
    return changes
