# -*- coding: utf-8 -*-
"""Read observed filled PDF dimension arrow shapes; no stroke OCR guesses."""
import numpy as np
import weakref
import threading
import copy as _evidence_copy
from functools import wraps as _evidence_wraps
from collections import OrderedDict as _EvidenceDict
from PIL import ImageChops

# Per-page read-only evidence caches. Every returned threshold mask is new;
# no candidate, numeric value or classification is cached.
_draw_cache = {}
_evidence_runtime = threading.local()
_collect_runtime = threading.local()
_pixel_ref = None
_pixel_plane = None
def clear_runtime_cache():
    global _pixel_ref, _pixel_plane
    _draw_cache.clear(); _collect_runtime.entry=None; _pixel_ref=None; _pixel_plane=None
    _evidence_runtime.cache=_EvidenceDict(); _evidence_runtime.stats={}
def _page_key(page):
    name=getattr(page.parent,'name',None)
    if not name:return None
    from pathlib import Path
    try:
        p=Path(name);st=p.stat()
        return (str(p.resolve()),st.st_size,st.st_mtime_ns,page.number,page.rotation,tuple(page.rect))
    except (OSError,TypeError,ValueError):return None

def _page_drawings(page):
    key=_page_key(page)
    if key is None:return page.get_drawings()
    if key not in _draw_cache:
        _draw_cache.clear();_draw_cache[key]=page.get_drawings()
    return _draw_cache[key]

def _memo_evidence(name,key,compute):
    # Cache only the physical geometry, never the parsed dimensions/results.
    cache=getattr(_evidence_runtime,'cache',None)
    if cache is None:
        cache=_evidence_runtime.cache=_EvidenceDict();_evidence_runtime.stats={}
    stat=_evidence_runtime.stats.setdefault(name,{'hits':0,'misses':0})
    if key is not None and (name,key) in cache:
        stat['hits']+=1;cache.move_to_end((name,key))
        return _evidence_copy.deepcopy(cache[(name,key)])
    stat['misses']+=1
    out=compute()
    if key is not None:
        cache[(name,key)]=_evidence_copy.deepcopy(out)
        while len(cache)>6:cache.popitem(last=False)
    return out

def evidence_cache_stats():
    return _evidence_copy.deepcopy(getattr(_evidence_runtime,'stats',{}))

def _memo_page_zone(fn):
    @_evidence_wraps(fn)
    def wrapper(page,zone):
        key=_page_key(page)
        return _memo_evidence(fn.__name__,(key,tuple(map(float,zone))) if key else None,lambda:fn(page,zone))
    return wrapper

def _quantile90(a):
    # NumPy's default linear quantile for finite one-dimensional samples.
    # Only the two order statistics are necessary, not generic quantile setup.
    a=np.asarray(a)
    if a.ndim!=1 or a.size==0 or not np.isfinite(a).all():return np.quantile(a,.9)
    j=(a.size-1)*.9;lo=int(j);hi=min(lo+1,a.size-1);g=j-lo
    q=np.partition(a,(lo,hi));l,r=q[lo],q[hi];delta=r-l
    return r-delta*(1-g) if g>=.5 else l+delta*g

def _stroke_distances(a,b):
    # Same Euclidean metric, avoiding an extra N x M x 2 temporary and
    # generic axis reduction for two-dimensional points.
    x=a[:,None,0]-b[None,:,0];y=a[:,None,1]-b[None,:,1]
    return np.sqrt(x*x+y*y)

def _rgb_max(image):
    global _pixel_ref,_pixel_plane
    if _pixel_ref is None or _pixel_ref() is not image:
        r,g,b=image.convert('RGB').split()
        _pixel_plane=np.asarray(ImageChops.lighter(ImageChops.lighter(r,g),b))
        _pixel_ref=weakref.ref(image)
    return _pixel_plane


@_memo_page_zone
def arrow_paths(page,zone):
    seg=[];arrows=[]
    for d in _page_drawings(page):
        b=d['rect']
        if b.x1<zone[0] or b.x0>zone[2] or b.y1<zone[1] or b.y0>zone[3]:continue
        pts=[[*i[1],*i[2]] for i in d['items'] if i[0]=='l']
        if d.get('type')=='s' and d.get('color') is not None and max(d['color'])<.8:seg.extend(pts)
        if len(pts)!=3 or d.get('type') not in ('f','fs') or d.get('fill') is None or max(d['fill'])>.4:continue
        v=np.unique(np.array(pts).reshape(-1,2),axis=0)
        if len(v)!=3:continue
        edges=sorted((np.linalg.norm(v[i]-v[j]),i,j) for i,j in [(0,1),(0,2),(1,2)])
        length,i,j=edges[0];k=3-i-j;tip=v[k];base=(v[i]+v[j])/2;delta=tip-base;h=np.linalg.norm(delta)
        if not .8<h<11 or not 2.0<h/max(length,.001)<4.2:continue
        if abs(np.dot(delta,v[i]-v[j]))>h*length*.12:continue
        # Engineering arrows must be acute isosceles triangles, not fill fragments.
        if not .9<edges[1][0]/edges[2][0]<=1:continue
        arrows.append((tip,delta/h,h))
    return np.asarray(seg,float).reshape(-1,2,2),arrows



# 同一功能文件中的独立分区：只初始化一次，避免同名函数和常量相互覆盖。
from functools import lru_cache as _merged_cache
from types import SimpleNamespace as _MergedNamespace


# ===== 原 vector_weld.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_vector_weld():
    """Geometry-first reading of stroke-font weld callouts in vector PDF work sheets.
The font templates are normalized single-character stroke shapes, not drawing answers.
A read requires a triangle, shared baseline, leader, and a locally matching glyph.
"""
    import json, math, re
    from pathlib import Path
    from copy import deepcopy
    import numpy as np
    from region_classifier import _section_table_regions; bbox = _section_table_regions().bbox; in_table = _section_table_regions().in_table
    from recover import _section_industrial; read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone; ov = _section_industrial().ov; union = _section_industrial().union; mid = _section_industrial().mid
    VERSION='C12.21'

    # Embedded scale-independent numeric glyph templates; no source coordinates or drawing IDs.
    TEMPLATES={'3': [{'ratio': 0.4394, 'segments': [[0.0, 0.0, 0.2213, 0.0], [0.2213, 1.0, 0.0, 1.0], [0.2213, 0.4456, 0.1092, 0.4456], [0.2213, 0.4456, 0.3737, 0.38], [0.3737, 0.0656, 0.2213, 0.0], [0.3737, 0.5108, 0.2213, 0.4456], [0.2213, 1.0, 0.3737, 0.9344], [0.3737, 0.38, 0.4394, 0.2243], [0.4394, 0.2243, 0.3737, 0.0656], [0.4394, 0.6698, 0.3737, 0.5108], [0.3737, 0.9344, 0.4394, 0.7786], [0.4394, 0.6698, 0.4394, 0.7786]]}, {'ratio': 0.44, 'segments': [[0.0, 0.0, 0.22, 0.0], [0.22, 1.0, 0.0, 1.0], [0.22, 0.445, 0.1127, 0.445], [0.22, 0.445, 0.3077, 0.4273], [0.3077, 0.015, 0.22, 0.0], [0.3077, 0.465, 0.22, 0.445], [0.22, 1.0, 0.3077, 0.985], [0.3077, 0.4273, 0.38, 0.3823], [0.38, 0.0673, 0.3077, 0.015], [0.38, 0.51, 0.3077, 0.465], [0.3077, 0.985, 0.38, 0.94], [0.38, 0.3823, 0.425, 0.31], [0.425, 0.14, 0.38, 0.0673], [0.425, 0.5823, 0.38, 0.51], [0.38, 0.94, 0.425, 0.8673], [0.425, 0.31, 0.44, 0.2223], [0.44, 0.2223, 0.425, 0.14], [0.44, 0.67, 0.425, 0.5823], [0.425, 0.8673, 0.44, 0.78], [0.44, 0.67, 0.44, 0.78]]}], '8': [{'ratio': 0.4365, 'segments': [[0.0656, 0.0656, 0.0, 0.2243], [0.0, 0.2243, 0.0656, 0.38], [0.0656, 0.5108, 0.0, 0.6698], [0.0, 0.7786, 0.0656, 0.9344], [0.0, 0.7786, 0.0, 0.6698], [0.2214, 0.0, 0.0656, 0.0656], [0.0656, 0.38, 0.2214, 0.4456], [0.2214, 0.4456, 0.0656, 0.5108], [0.0656, 0.9344, 0.2214, 1.0], [0.3771, 0.0656, 0.2214, 0.0], [0.2214, 0.4456, 0.3771, 0.38], [0.3771, 0.5108, 0.2214, 0.4456], [0.2214, 1.0, 0.3771, 0.9344], [0.4365, 0.2243, 0.3771, 0.0656], [0.3771, 0.38, 0.4365, 0.2243], [0.4365, 0.6698, 0.3771, 0.5108], [0.3771, 0.9344, 0.4365, 0.7786], [0.4365, 0.6698, 0.4365, 0.7786]]}, {'ratio': 0.4454, 'segments': [[0.0199, 0.1393, 0.0, 0.2212], [0.0, 0.2212, 0.0199, 0.3085], [0.0199, 0.5794, 0.0, 0.6667], [0.0, 0.7761, 0.0199, 0.863], [0.0, 0.7761, 0.0, 0.6667], [0.0673, 0.067, 0.0199, 0.1393], [0.0199, 0.3085, 0.0673, 0.3804], [0.0673, 0.5075, 0.0199, 0.5794], [0.0199, 0.863, 0.0673, 0.9353], [0.1393, 0.0149, 0.0673, 0.067], [0.0673, 0.3804, 0.1393, 0.4252], [0.1393, 0.4627, 0.0673, 0.5075], [0.0673, 0.9353, 0.1393, 0.9801], [0.2239, 0.0, 0.1393, 0.0149], [0.1393, 0.4252, 0.2239, 0.4428], [0.2239, 0.4428, 0.1393, 0.4627], [0.1393, 0.9801, 0.2239, 1.0], [0.3061, 0.0149, 0.2239, 0.0], [0.2239, 0.4428, 0.3061, 0.4252], [0.3061, 0.4627, 0.2239, 0.4428], [0.2239, 1.0, 0.3061, 0.9801], [0.3781, 0.067, 0.3061, 0.0149], [0.3061, 0.4252, 0.3781, 0.3804], [0.3781, 0.5075, 0.3061, 0.4627], [0.3061, 0.9801, 0.3781, 0.9353], [0.4279, 0.1393, 0.3781, 0.067], [0.3781, 0.3804, 0.4279, 0.3085], [0.4279, 0.5794, 0.3781, 0.5075], [0.3781, 0.9353, 0.4279, 0.863], [0.4454, 0.2212, 0.4279, 0.1393], [0.4279, 0.3085, 0.4454, 0.2212], [0.4454, 0.6667, 0.4279, 0.5794], [0.4279, 0.863, 0.4454, 0.7761], [0.4454, 0.6667, 0.4454, 0.7761]]}], '7': [{'ratio': 0.436, 'segments': [[0.436, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.1092], [0.218, 1.0, 0.436, 0.0]]}, {'ratio': 0.4403, 'segments': [[0.4403, 0.0, 0.0, 0.0], [0.1659, 1.0, 0.4403, 0.0]]}], '5': [{'ratio': 0.4423, 'segments': [[0.0, 1.0, 0.2209, 1.0], [0.2209, 0.4456, 0.0, 0.4456], [0.0, 0.4456, 0.0, 0.0], [0.0, 0.0, 0.3862, 0.0], [0.2209, 1.0, 0.3767, 0.9344], [0.3767, 0.5108, 0.2209, 0.4456], [0.3767, 0.9344, 0.4423, 0.7786], [0.4423, 0.6698, 0.3767, 0.5108], [0.4423, 0.7786, 0.4423, 0.6698]]}, {'ratio': 0.3543, 'segments': [[0.0, 1.0, 0.176, 1.0], [0.176, 0.4442, 0.0, 0.4442], [0.0, 0.4442, 0.0, 0.0], [0.0, 0.0, 0.3109, 0.0], [0.176, 1.0, 0.2003, 0.9974], [0.2003, 0.4454, 0.176, 0.4442], [0.2003, 0.9974, 0.2222, 0.9937], [0.2222, 0.4519, 0.2003, 0.4454], [0.2222, 0.9937, 0.2441, 0.9834], [0.2441, 0.4622, 0.2222, 0.4519], [0.2441, 0.9834, 0.2658, 0.9692], [0.2658, 0.4736, 0.2441, 0.4622], [0.2658, 0.9692, 0.285, 0.9538], [0.285, 0.4904, 0.2658, 0.4736], [0.285, 0.9538, 0.3031, 0.9346], [0.3031, 0.5096, 0.285, 0.4904], [0.3031, 0.9346, 0.3184, 0.9127], [0.3184, 0.5315, 0.3031, 0.5096], [0.3184, 0.9127, 0.33, 0.8896], [0.33, 0.5558, 0.3184, 0.5315], [0.33, 0.8896, 0.3403, 0.8627], [0.3403, 0.5815, 0.33, 0.5558], [0.3403, 0.8627, 0.348, 0.8345], [0.348, 0.6085, 0.3403, 0.5815], [0.348, 0.8345, 0.3531, 0.8062], [0.3531, 0.638, 0.348, 0.6085], [0.3531, 0.8062, 0.3543, 0.7792], [0.3543, 0.6662, 0.3531, 0.638], [0.3543, 0.7792, 0.3543, 0.6662]]}, {'ratio': 0.4403, 'segments': [[0.0, 1.0, 0.2744, 1.0], [0.2744, 0.4458, 0.0, 0.4458], [0.0, 0.4458, 0.0, 0.0], [0.0, 0.0, 0.4403, 0.0], [0.2744, 1.0, 0.3396, 0.9664], [0.3396, 0.4776, 0.2744, 0.4458], [0.3396, 0.9664, 0.3938, 0.9159], [0.3938, 0.5316, 0.3396, 0.4776], [0.3938, 0.9159, 0.4294, 0.8507], [0.4294, 0.597, 0.3938, 0.5316], [0.4294, 0.8507, 0.4403, 0.7779], [0.4403, 0.6659, 0.4294, 0.597], [0.4403, 0.7779, 0.4403, 0.6659]]}], '2': [{'ratio': 0.4423, 'segments': [[0.0839, 0.0436, 0.0, 0.1653], [0.4078, 0.3397, 0.0, 1.0], [0.0, 1.0, 0.4423, 1.0], [0.2213, 0.0, 0.0839, 0.0436], [0.3646, 0.0532, 0.2213, 0.0], [0.439, 0.1869, 0.3646, 0.0532], [0.4078, 0.3397, 0.439, 0.1869]]}, {'ratio': 0.442, 'segments': [[0.442, 1.0, 0.0, 1.0], [0.0, 1.0, 0.3875, 0.3858], [0.03, 0.0974, 0.0, 0.1665], [0.0806, 0.0467, 0.03, 0.0974], [0.1461, 0.0112, 0.0806, 0.0467], [0.219, 0.0, 0.1461, 0.0112], [0.2921, 0.0112, 0.219, 0.0], [0.3576, 0.0467, 0.2921, 0.0112], [0.412, 0.0974, 0.3576, 0.0467], [0.3875, 0.3858, 0.4382, 0.2827], [0.442, 0.1665, 0.412, 0.0974], [0.4382, 0.2827, 0.442, 0.1665]]}], '6': [{'ratio': 0.4423, 'segments': [[0.3306, 0.0, 0.0, 0.4456], [0.0, 0.4456, 0.0, 0.7787], [0.0, 0.7787, 0.0656, 0.9344], [0.2213, 0.4456, 0.0, 0.4456], [0.0656, 0.9344, 0.2213, 1.0], [0.2213, 1.0, 0.3771, 0.9344], [0.3862, 0.5017, 0.2213, 0.4456], [0.3771, 0.9344, 0.4423, 0.7787], [0.4423, 0.6699, 0.3862, 0.5017], [0.4423, 0.7787, 0.4423, 0.6699]]}], '0': [{'ratio': 0.4425, 'segments': [[0.1122, 0.0561, 0.0, 0.5015], [0.0, 0.5015, 0.1122, 0.941], [0.221, 0.0, 0.1122, 0.0561], [0.1122, 0.941, 0.221, 1.0], [0.3303, 0.0561, 0.221, 0.0], [0.221, 1.0, 0.3303, 0.941], [0.3303, 0.941, 0.4425, 0.5015], [0.4425, 0.5015, 0.3303, 0.0561]]}, {'ratio': 0.4414, 'segments': [[0.015, 0.3046, 0.0, 0.501], [0.0, 0.501, 0.015, 0.6992], [0.0543, 0.1122, 0.015, 0.3046], [0.015, 0.6992, 0.0543, 0.8916], [0.0543, 0.8916, 0.0955, 0.9497], [0.0917, 0.0541, 0.0543, 0.1122], [0.1535, 0.0167, 0.0917, 0.0541], [0.0955, 0.9497, 0.1535, 0.987], [0.1535, 0.987, 0.2226, 1.0], [0.2226, 0.0, 0.1535, 0.0167], [0.2226, 1.0, 0.2879, 0.987], [0.2879, 0.0167, 0.2226, 0.0], [0.2879, 0.987, 0.3497, 0.9497], [0.3497, 0.0541, 0.2879, 0.0167], [0.3497, 0.9497, 0.3871, 0.8916], [0.3871, 0.1122, 0.3497, 0.0541], [0.3871, 0.8916, 0.4265, 0.6992], [0.4265, 0.3046, 0.3871, 0.1122], [0.4265, 0.6992, 0.4414, 0.501], [0.4414, 0.501, 0.4265, 0.3046]]}, {'ratio': 0.4224, 'segments': [[0.1009, 0.0544, 0.0, 0.3456], [0.0, 0.3456, 0.0, 0.6544], [0.0, 0.6544, 0.1009, 0.9456], [0.2097, 0.0, 0.1009, 0.0544], [0.1009, 0.9456, 0.2097, 1.0], [0.3217, 0.0544, 0.2097, 0.0], [0.2097, 1.0, 0.3217, 0.9456], [0.3217, 0.9456, 0.4224, 0.6544], [0.4224, 0.3456, 0.3217, 0.0544], [0.4224, 0.6544, 0.4224, 0.3456]]}], '9': [{'ratio': 0.446, 'segments': [[0.0652, 0.0652, 0.0, 0.2212], [0.0, 0.2212, 0.0, 0.3328], [0.0, 0.3328, 0.0652, 0.4906], [0.2214, 0.0, 0.0652, 0.0652], [0.0652, 0.4906, 0.2214, 0.554], [0.1048, 1.0, 0.35, 0.8182], [0.3792, 0.0652, 0.2214, 0.0], [0.2214, 0.554, 0.446, 0.554], [0.35, 0.8182, 0.446, 0.5284], [0.446, 0.2212, 0.3792, 0.0652], [0.446, 0.5284, 0.446, 0.2212]]}, {'ratio': 0.4376, 'segments': [[0.0109, 0.1545, 0.0, 0.2235], [0.0, 0.2235, 0.0, 0.3352], [0.0, 0.3352, 0.0109, 0.404], [0.0407, 0.0931, 0.0109, 0.1545], [0.0109, 0.404, 0.0407, 0.4656], [0.0911, 0.0427, 0.0407, 0.0931], [0.0407, 0.4656, 0.0911, 0.512], [0.1525, 0.0129, 0.0911, 0.0427], [0.0911, 0.512, 0.1525, 0.5456], [0.2215, 0.0, 0.1525, 0.0129], [0.1525, 0.5456, 0.2215, 0.553], [0.1639, 1.0, 0.2699, 0.8808], [0.2886, 0.0129, 0.2215, 0.0], [0.2215, 0.553, 0.3854, 0.553], [0.2699, 0.8808, 0.3536, 0.7467], [0.3501, 0.0427, 0.2886, 0.0129], [0.3966, 0.0931, 0.3501, 0.0427], [0.3536, 0.7467, 0.4115, 0.5997], [0.4301, 0.1545, 0.3966, 0.0931], [0.4115, 0.5997, 0.4376, 0.447], [0.4376, 0.2235, 0.4301, 0.1545], [0.4376, 0.447, 0.4376, 0.2235]]}, {'ratio': 0.4451, 'segments': [[0.0199, 0.1393, 0.0, 0.2212], [0.0, 0.2212, 0.0, 0.3333], [0.0, 0.3333, 0.0199, 0.4153], [0.067, 0.067, 0.0199, 0.1393], [0.0199, 0.4153, 0.067, 0.4876], [0.1366, 0.0149, 0.067, 0.067], [0.067, 0.4876, 0.1366, 0.5396], [0.1068, 1.0, 0.2186, 0.9453], [0.2235, 0.0, 0.1366, 0.0149], [0.1366, 0.5396, 0.2235, 0.5546], [0.2186, 0.9453, 0.3108, 0.863], [0.3058, 0.0149, 0.2235, 0.0], [0.2235, 0.5546, 0.4451, 0.5546], [0.3781, 0.067, 0.3058, 0.0149], [0.3108, 0.863, 0.3831, 0.7662], [0.4275, 0.1393, 0.3781, 0.067], [0.3831, 0.7662, 0.4275, 0.6468], [0.4275, 0.6468, 0.4451, 0.5297], [0.4451, 0.2212, 0.4275, 0.1393], [0.4451, 0.5297, 0.4451, 0.2212]]}], '4': [{'ratio': 0.5558, 'segments': [[0.2214, 0.0, 0.0, 0.7788], [0.0, 0.7788, 0.5558, 0.7788], [0.3911, 0.5592, 0.3911, 1.0]]}, {'ratio': 0.4444, 'segments': [[0.1785, 0.0, 0.0, 0.7792], [0.0, 0.7792, 0.4444, 0.7792], [0.3107, 0.5558, 0.3107, 1.0]]}], '1': [{'ratio': 0.2221, 'segments': [[0.2221, 0.0, 0.0, 0.2221], [0.2221, 1.0, 0.2221, 0.0]]}]}

    def sample(ss):
        a=np.array(ss,dtype=float).reshape(-1,2,2);lo=a.min(axis=(0,1));hi=a.max(axis=(0,1));w,h=hi-lo
        if h<.01:return None
        a=(a-lo)/h;points=[]
        for s,e in a:
            n=max(2,round(np.linalg.norm(e-s)*38));points.extend(s+(e-s)*k for k in np.linspace(0,1,n))
        return np.array(points),w/h
    # Alternate angular single-stroke forms used in engineering lettering.
    def _poly(points):
        return {'segments':[[*a,*b] for a,b in zip(points,points[1:])]}
    TEMPLATES['4'].append(_poly([(4/9,2/3),(0,2/3),(1/3,0),(1/3,1)]))
    TEMPLATES['5'].append(_poly([(0,5/6),(1/9,1),(1/3,1),(4/9,5/6),(4/9,1/2),(1/3,1/3),(0,1/3),(0,0),(4/9,0)]))
    _TM=[(k,*sample(s['segments'])) for k,ls in TEMPLATES.items() for s in ls]

    def classify(ss):
        q=sample(ss)
        if q is None:return None
        a,ratio=q
        if not .13<=ratio<=.85:return None
        scores={}
        for k,b,r in _TM:
            if abs(r-ratio)>.16:continue
            d=_stroke_distances(a,b);ab=d.min(axis=1);ba=d.min(axis=0)
            v=(ab.mean()+ba.mean())/2+.25*max(_quantile90(ab),_quantile90(ba))+.10*abs(r-ratio)
            scores[k]=min(scores.get(k,9.),float(v))
        z=sorted((v,k) for k,v in scores.items())
        if not z or z[0][0]>.052 or len(z)>1 and z[1][0]-z[0][0]<.018:return None
        return z[0][1],round(z[0][0],4)


    @_memo_page_zone
    def extract(page,zone):
        out=[]
        for d in _page_drawings(page):
            if d.get('type') not in ('s','fs') or not d.get('color') or max(d['color'])>.65:continue
            for it in d['items']:
                if it[0]!='l':continue
                x,y=it[1];X,Y=it[2]
                if zone[0]<=min(x,X)<=max(x,X)<=zone[2] and zone[1]<=min(y,Y)<=max(y,Y)<=zone[3] and math.hypot(X-x,Y-y)>.015:out.append([float(x),float(y),float(X),float(Y)])
        return np.asarray(out,float).reshape(-1,4)

    def bounds(ss):
        a=np.asarray(ss).reshape(-1,2);lo=a.min(axis=0);hi=a.max(axis=0);return [*lo.tolist(),*hi.tolist()]

    def local(ss,box):
        return ss[(np.minimum(ss[:,0],ss[:,2])>=box[0])&(np.maximum(ss[:,0],ss[:,2])<=box[2])&(np.minimum(ss[:,1],ss[:,3])>=box[1])&(np.maximum(ss[:,1],ss[:,3])<=box[3])]

    def groups(ss,gap):
        out=[];hi=-1e9
        for s in sorted(ss.tolist(),key=lambda a:min(a[0],a[2])):
            lo,X=sorted((s[0],s[2]))
            if lo>hi+gap:out.append([]);hi=X
            out[-1].append(s);hi=max(hi,X)
        return out

    def read_digits(ss,x,top,bottom,side='left',extent=4.2):
        h=bottom-top
        B=(x-extent*h,top-.70*h,x-.06*h,bottom-.025*h) if side=='left' else (x+.04*h,top-.70*h,x+extent*h,bottom-.025*h)
        a=local(ss,B);gs=groups(a,.035*h);candidates=[]
        for g in gs:
            b=bounds(g);w,hh=b[2]-b[0],b[3]-b[1]
            if .48*h<=hh<=1.4*h and .1*hh<=w<=.9*hh:
                q=classify(g)
                if q:candidates.append((q[0],b,q[1],g));continue
            # Decimal point and short minus are actual isolated strokes.
            if hh<.13*h and w<.17*h and len(g)<=5 and b[3]>top+.37*h:candidates.append(('.',b,0,g))
            elif hh<.09*h and .17*h<=w<=.65*h and top-.02*h<=b[1]<=top+.65*h and len(g)<=3:candidates.append(('-',b,0,g))
        if not candidates:return None
        # Read the contiguous glyph cluster nearest the symbol; stop at an actual gap.
        candidates.sort(key=lambda q:q[1][0]);cl=[]
        iterable=reversed(candidates) if side=='left' else iter(candidates)
        for c in iterable:
            b=c[1];dist=(x-b[2]) if side=='left' else (b[0]-x)
            if not cl:
                if not 0<=dist<=1.4*h:break
            else:
                old=cl[-1][1];gap=old[0]-b[2] if side=='left' else b[0]-old[2]
                if gap>.72*h:break
                if c[0].isdigit() and cl[-1][0].isdigit() and abs(b[3]-old[3])>.24*h:break
            cl.append(c)
        if not cl:return None
        if side=='left':cl.reverse()
        text=''.join(c[0] for c in cl)
        if not re.fullmatch(r'\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?',text):return None
        # All classified digits have the same nominal height and baseline.
        digits=[c for c in cl if c[0].isdigit()]; heights=[c[1][3]-c[1][1] for c in digits]
        if not heights or max(heights)>1.32*min(heights):return None
        b=union(*(c[1] for c in cl));return {'text':text,'bbox':b,'glyph_errors':[c[2] for c in cl]}

    def triangles(ss):
        # Symbol: vertical leg, descending diagonal, shared horizontal baseline.
        dx=ss[:,2]-ss[:,0];dy=ss[:,3]-ss[:,1]
        vs=ss[(abs(dx)<.035*np.maximum(1,abs(dy)))&(abs(dy)>1.6)&(abs(dy)<18)]
        ds=ss[(dx*dy>0)&(abs(dx)>.50*abs(dy))&(abs(dx)<1.40*abs(dy))&(abs(dx)>1.6)&(abs(dx)<20)]
        hs=ss[(abs(dy)<.04*np.maximum(1,abs(dx)))&(abs(dx)>1.6)]
        ls=ss[abs(dy)>.15]
        out=[]
        for v in vs:
            x=(v[0]+v[2])/2;top=min(v[1],v[3]);bot=max(v[1],v[3]);h=bot-top;t=max(.05,.07*h)
            for d in ds:
                a,b,c,e=d if d[0]<d[2] else d[[2,3,0,1]]
                if abs(a-x)>t or abs(b-top)>t or abs(e-bot)>t or not .50*h<c-x<1.4*h:continue
                intervals=[sorted((q[0],q[2])) for q in hs if abs((q[1]+q[3])/2-bot)<=t]
                if not intervals:continue
                # Merge connected horizontal pieces into a complete symbol baseline.
                intervals.sort(); merged=[]
                for L,R in intervals:
                    if merged and L<=merged[-1][1]+t:merged[-1][1]=max(merged[-1][1],R)
                    else:merged.append([L,R])
                base=next((r for r in merged if r[0]<=x+t and r[1]>=c-t and r[1]-r[0]>=1.5*h),None)
                if not base:continue
                L,R=base
                # A drawing corner can form a triangle accidentally; an actual welding
                # reference line has a distinct sloped leader leaving one baseline end.
                lead=[]
                for q in ls:
                    for aa,bb,cc,dd in (q,q[[2,3,0,1]]):
                        if abs(bb-bot)<=t and min(abs(aa-L),abs(aa-R))<=max(t,.16*h) and math.hypot(cc-aa,dd-bb)>1.55*h and abs(dd-bb)>.9*h:
                            lead.append((aa,bb,cc,dd))
                if not lead:continue
                if any(abs(x-z['triangle'][0])<t and abs(top-z['triangle'][1])<t for z in out):continue
                out.append({'triangle':[float(x),float(top),float(c),float(bot)],'baseline':[float(L),float(bot),float(R),float(bot)],'leaders':[list(map(float,q)) for q in lead]})
        return out

    def read_callouts(page,zone,regions,size):
        sx=size[0]/page.rect.width;sy=size[1]/page.rect.height
        if page.rotation or abs(sx/sy-1)>.012:return []
        zz=[zone[0]/sx,zone[1]/sy,zone[2]/sx,zone[3]/sy];ss=extract(page,zz)
        if len(ss)<10:return []
        out=[]
        def px(b):return [float(b[0]*sx),float(b[1]*sy),float(b[2]*sx),float(b[3]*sy)]
        for tri in triangles(ss):
            x,y,X,Y=tri['triangle'];h=Y-y;v=read_digits(ss,x,y,Y)
            if not v or '-' in v['text'] or not 0<float(v['text'])<=100:continue
            # Is there an actual dimension on the right of the weld triangle?
            right=read_digits(ss,X,y,Y,side='right',extent=5.0)
            if right and float(right['text'].split('-')[0])<=0:right=None
            b=union(v['bbox'],tri['triangle'],right['bbox'] if right else tri['triangle']);bb=px(b)
            if in_table({'bbox_px':bb,'text':v['text']},regions):continue
            q={'value':v['text'],'bbox_px':bb,'symbol_bbox_px':px(tri['triangle']),'glyph_bbox_px':px(v['bbox']),'geometry':tri,'glyph_errors':v['glyph_errors']}
            if right:q['length']=right['text'];q['length_bbox_px']=px(right['bbox'])
            # Explicit count at a genuine fork tail, not adjacent arbitrary labels.
            L,_,R,_=tri['baseline'];ends=[]
            for ex in (L,R):
                arms=[]
                for seg in ss:
                    for aa,bb,cc,dd in (seg,seg[[2,3,0,1]]):
                        if math.hypot(aa-ex,bb-Y)<.10*h and .45*h<abs(dd-bb)<1.45*h and .4*h<abs(cc-aa)<1.65*h:arms.append((cc,dd))
                if any((a[1]-Y)*(b[1]-Y)<0 and (a[0]-ex)*(b[0]-ex)>0 for a in arms for b in arms):
                    side='right' if np.mean([a[0] for a in arms])>ex else 'left';end=max(a[0] for a in arms) if side=='right' else min(a[0] for a in arms)
                    count=read_digits(ss,end,Y-.52*h,Y+.55*h,side=side,extent=2.)
                    if count and re.fullmatch(r'[1-9]\d?',count['text']):ends.append(count)
            if len(ends)==1:q['quantity']=int(ends[0]['text']);q['bbox_px']=union(q['bbox_px'],px(ends[0]['bbox']))
            out.append(q)
        # C12.23 compact vector glyph fallback
        import sys
        supplemental = _section_weld_read().supplemental
        out.extend(supplemental(ss,zone,regions,sx,sy,out,_section_vector_weld()))
        return out

    def refine(data,image,root,regions,source=None):
        if source is None:return {'skipped':'original PDF not provided','added':0,'changes':[]}
        source=Path(source)
        if source.suffix.lower()!='.pdf' or not source.is_file():return {'skipped':'not a source PDF','added':0,'changes':[]}
        if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('bbox_scope')=='unresolved_original_number' for r in data.get('items',[])):return {'skipped':'numbered/confirmed','added':0,'changes':[]}
        rows=read_sources(root,data.get('image_size_px',[]));zone=worksheet_zone(rows)
        if not zone:return {'skipped':'no worksheet evidence','added':0,'changes':[]}
        try:
            import fitz
            meta=json.loads((Path(root)/'pdf'/'text_layer.json').read_text(encoding='utf-8-sig'));page_no=int(meta.get('page_number',1))
            with fitz.open(str(source)) as doc:q=read_callouts(doc[page_no-1],zone,regions,data['image_size_px'])
        except (OSError,ValueError,IndexError,ImportError,RuntimeError) as exc:return {'skipped':str(exc),'added':0,'changes':[]}
        changes=[];added=0
        for i,z in enumerate(q,1):
            b=z['bbox_px'];v=z['value'];length=z.get('length');qty=z.get('quantity');typ='焊脚尺寸' if not length else '焊接尺寸';value=v if not length else v+'；'+length.replace('-','–')
            desc=(f'图示{qty}处角焊缝的焊脚尺寸均为{v} mm' if qty else f'图示角焊缝的焊脚尺寸为{v} mm')+(f'，焊缝长度为{length.replace("-","～")} mm' if length else '')+'。'
            matches=[r for r in data['items'] if bbox(r) and ov(b,bbox(r))>.45]
            if len(matches)>1:continue
            row=matches[0] if matches else None
            if row:
                p=row['parsed'];old=str(p.get('value'))
                if row.get('errors') or row.get('review_suggestion') or p.get('datums') or p.get('modifiers') or p.get('reference') or p.get('basic') or p.get('fit'):continue
                if old!=v and old!=value:continue
                if p.get('type') in ('焊缝长度','焊接尺寸','焊脚尺寸') and not length and not qty:continue
                oldp=deepcopy(p)
            else:
                oldp={};row=dict(id=f'C1221-vector-weld-{i}',number=None,source_number=None,suggested_new_number=None,evidence={},original_parsed={},review_suggestion=None,errors=[],reasons=[],preview_warnings=[]);data['items'].append(row);added+=1
            p=deepcopy(oldp) if oldp else dict(quantity=1,upper_deviation=None,lower_deviation=None,lower_limit=None,upper_limit=None,limit_mode=None,reference=False,basic=False,fit=None,datums=[],modifiers=[],through=False)
            p.update(type=typ,value=value,unit='mm',quantity=qty or p.get('quantity') or 1,context='dimension',feature='角焊缝',status='parsed',description=desc,display_value=None)
            if length:p['weld_length']=length;p['weld_leg']=v
            row.setdefault('c1221_before',oldp);row.setdefault('evidence',{})['vector_weld']=z;row.update(parsed=p,bbox_px=b,bbox_scope='whole_annotation',raw_texts=[v]+([length] if length else []),description=desc,status='review',inspection_role='candidate',preview_rule_status='review',review_state='局部证据恢复待复核',needs_human_review=True,inspection_confirmed=False)
            row['preview_warnings']=list(dict.fromkeys((row.get('preview_warnings') or [])+['PDF矢量笔画、焊接符号和引线恢复；需核对焊接属性及数量']))
            changes.append({'id':row['id'],'value':value,'description':desc,'new':not bool(oldp),'vector_evidence':z})
        return {'added':added,'changes':changes,'detected':len(q)}
    return _MergedNamespace(**locals())


# ===== 原 weld_read.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_weld_read():
    """Read compact stroke lettering around a confirmed weld triangle.
No image names, page coordinates or ground-truth strings are used.
"""
    import re, numpy as np

    def narrow_digit(g, vw):
        q=vw.sample(g)
        if q is None:return None
        a,ratio=q
        if not .13<=ratio<=.8:return None
        scores={}
        for k,b,r in vw._TM:
            scale=ratio/r
            if not .60<=scale<=1.30:continue
            bb=b.copy();bb[:,0]*=scale
            d=_stroke_distances(a,bb);ab=d.min(axis=1);ba=d.min(axis=0)
            v=(ab.mean()+ba.mean())/2+.25*max(_quantile90(ab),_quantile90(ba))+.025*abs(scale-1)
            scores[k]=min(scores.get(k,9.),float(v))
        z=sorted((v,k) for k,v in scores.items())
        if not z or z[0][0]>.042 or len(z)>1 and z[1][0]-z[0][0]<.020:return None
        return z[0][1],round(z[0][0],4)

    def read_compact(ss,tri,vw):
        x,y,X,Y=tri['triangle'];h=Y-y;L,_,R,_=tri['baseline']
        # The size and length are inside the baseline's own span. Some lettering
        # overlaps the diagonal's horizontal extent; exclude the diagonal itself
        # by requiring a stroke to lie entirely inside the glyph-height window.
        gl=vw.groups(vw.local(ss,(max(L-.1*h,x-4.2*h),y-.35*h,x-.06*h,Y-.025*h)),.028*h)
        left=[]
        for g in gl:
            b=vw.bounds(g);w,hh=b[2]-b[0],b[3]-b[1]
            if .55*h<=hh<=1.15*h and x-b[2]<=.65*h and b[3]>y+.65*h:
                q=vw.classify(g) or narrow_digit(g,vw)
                if q:left.append((b,q))
        # This supplemental rule is deliberately limited to one unambiguous size glyph.
        if len(left)!=1:return None
        b,q=left[0];v=q[0]
        if not v.isdigit() or int(v)==0:return None
        right=[];bad=False
        for g in vw.groups(vw.local(ss,(x+.06*h,y-.3*h,R+.03*h,Y-.025*h)),.028*h):
            B=vw.bounds(g);w,hh=B[2]-B[0],B[3]-B[1]
            if .48*h<=hh<=.95*h:
                c=vw.classify(g)
                if not c:bad=True;continue
                right.append((B,c[0],c[1]))
            elif hh<.075*h and .16*h<=w<=.52*h and y+.20*h<B[1]<y+.72*h and len(g)<=3:right.append((B,'-',0))
            elif hh<.12*h and w<.13*h and B[3]>y+.48*h:right.append((B,'.',0))
            else:bad=True
        if bad:return None
        length=''.join(g[1] for g in right)
        if length:
            if not re.fullmatch(r'[1-9]\d*(?:\.\d+)?(?:-[1-9]\d*(?:\.\d+)?)?',length):return None
            if '-' in length and float(length.split('-')[0])>=float(length.split('-')[1]):return None
            ds=[g[0] for g in right if g[1].isdigit()]
            if max(B[3] for B in ds)-min(B[3] for B in ds)>.12*h:return None
            if any(b2[0]-a[2]>.55*h for a,b2 in zip([g[0] for g in right],[g[0] for g in right][1:])):return None
        return {'value':v,'length':length or None,'glyph_bbox':b,'length_bbox':vw.union(*(g[0] for g in right)) if right else None,'errors':[q[1]]+[g[2] for g in right]}

    def supplemental(ss,zone,regions,sx,sy,existing,vw):
        out=[]
        def px(b):return [float(b[0]*sx),float(b[1]*sy),float(b[2]*sx),float(b[3]*sy)]
        for tri in vw.triangles(ss):
            t=px(tri['triangle'])
            if any(vw.ov(t,q['symbol_bbox_px'])>.65 for q in existing+out):continue
            r=read_compact(ss,tri,vw)
            if not r:continue
            b=vw.union(r['glyph_bbox'],tri['triangle'],r['length_bbox'] or tri['triangle']);bb=px(b)
            if vw.in_table({'bbox_px':bb,'text':r['value']},regions):continue
            q={'value':r['value'],'bbox_px':bb,'symbol_bbox_px':t,'glyph_bbox_px':px(r['glyph_bbox']),'geometry':tri,'glyph_errors':r['errors'],'compact_stroke':True}
            if r['length']:q.update(length=r['length'],length_bbox_px=px(r['length_bbox']))
            # A quantity is accepted only after a true two-arm tail at the end
            # of the reference line; its digit is centered on the line.
            x,y,X,Y=tri['triangle'];h=Y-y;L,_,R,_=tri['baseline'];tails=[]
            for ex in (L,R):
                arms=[]
                for seg in ss:
                    for aa,bb,cc,dd in (seg,seg[[2,3,0,1]]):
                        if np.hypot(aa-ex,bb-Y)<.1*h and .45*h<abs(dd-bb)<1.45*h and .4*h<abs(cc-aa)<1.65*h:arms.append((cc,dd))
                if not any((a[1]-Y)*(b[1]-Y)<0 and (a[0]-ex)*(b[0]-ex)>0 for a in arms for b in arms):continue
                sign=1 if np.mean([a[0] for a in arms])>ex else -1
                end=max(a[0] for a in arms) if sign==1 else min(a[0] for a in arms)
                lim=(end-.01*h,Y-.65*h,end+1.6*h,Y+.65*h) if sign==1 else (end-1.6*h,Y-.65*h,end+.01*h,Y+.65*h)
                gs=vw.groups(vw.local(ss,lim),.028*h)
                for g in gs:
                    B=vw.bounds(g);hh=B[3]-B[1]
                    if not .48*h< hh <1.2*h or abs((B[1]+B[3])/2-Y)>.22*h:continue
                    v=vw.classify(g) or narrow_digit(g,vw)
                    if v and v[0].isdigit() and int(v[0])>0:tails.append((int(v[0]),B))
            if len(tails)==1:q.update(quantity=tails[0][0],bbox_px=vw.union(q['bbox_px'],px(tails[0][1])))
            out.append(q)
        return out
    return _MergedNamespace(**locals())


# ===== 原 vector_check.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_vector_check():
    """Validate OCR candidates against independent PDF vector glyphs and shapes.
No source names, coordinates or reference tables are used by these rules.
"""
    from copy import deepcopy
    from pathlib import Path
    from decimal import Decimal
    import math,re,json
    import numpy as np
    from recover import _section_industrial; read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone; axis_dimension = _section_industrial().axis_dimension; bbox = _section_industrial().bbox; mid = _section_industrial().mid
    from region_classifier import _section_table_regions; in_table = _section_table_regions().in_table
    bounds = _section_vector_weld().bounds; groups = _section_vector_weld().groups; classify = _section_vector_weld().classify

    def _paths(page):
        rows=[];fills=[]
        for dr in _page_drawings(page):
            if dr.get('type') in ('f','fs') and dr.get('fill') is not None and max(dr['fill'])<.35:
                seg=[[*it[1],*it[2]] for it in dr['items'] if it[0]=='l']
                if len(seg)==3:fills.append(np.array(seg,float))
            if dr.get('type')!='s' or not dr.get('color') or max(dr['color'])>.65:continue
            a=np.array([[*it[1],*it[2]] for it in dr['items'] if it[0]=='l'],float).reshape(-1,4)
            if len(a):rows.append((bounds(a),a))
        return rows,fills

    def _glyphs(paths,box,vertical=False):
        x,y,X,Y=box
        if vertical:
            x,y,X,Y=-Y,x,-y,X
        h=Y-y;ss=[]
        if not 1.4<h<20:return [],(x,y,X,Y)
        for b,a in paths:
            b=[-b[3],b[0],-b[1],b[2]] if vertical else b
            if b[0]<x-.6*h or b[2]>X+2.5*h or b[1]<y-.2*h or b[3]>Y+.15*h or b[2]-b[0]>1.2*h or b[3]-b[1]>1.2*h:continue
            ss.extend(np.stack([-a[:,1],a[:,0],-a[:,3],a[:,2]],axis=1) if vertical else a)
        if not ss:return [],(x,y,X,Y)
        gs=groups(np.array(ss).reshape(-1,4),.035*h)
        glyphs=[]
        for g in gs:
            b=bounds(g);c=classify(g);glyphs.append((b,c,np.asarray(g)))
        return glyphs,(x,y,X,Y)

    def _plusminus(g,H):
        b=bounds(g);w,h=b[2]-b[0],b[3]-b[1]
        if not .27*H<=w<=.7*H or not .40*H<=h<=.95*H:return False
        hs=[];vs=[]
        for a,c,d,e in g:
            if abs(e-c)<.055*H and abs(d-a)>.75*w:hs.append((min(a,d),max(a,d),(c+e)/2))
            if abs(a-d)<.055*H and abs(e-c)>.20*H:vs.append(((a+d)/2,min(c,e),max(c,e)))
        for l,r,z in hs:
            for L,R,Z in hs:
                if not .18*H<Z-z<.62*H:continue
                if abs(l-L)>.07*H or abs(r-R)>.07*H:continue
                if any(abs(q-(l+r)/2)<.10*H and t<z-.09*H and z+.09*H<u<Z-.03*H for q,t,u in vs):return True
        return False

    def read_toleranced(paths,b,vertical=False):
        gs,box=_glyphs(paths,b,vertical);x,y,X,Y=box
        ds=[q for q in gs if q[1] and q[1][1]<.045 and q[0][0]<X and q[0][2]>x]
        if not ds:return None
        H=float(np.median([q[0][3]-q[0][1] for q in ds]));base=float(np.median([q[0][3] for q in ds]));top=base-H
        chars=[]
        for B,c,g in gs:
            w,h=B[2]-B[0],B[3]-B[1]
            if abs(B[3]-base)>.10*H:continue
            if c and c[1]<.045 and .90*H<=h<=1.10*H and abs(B[1]-top)<.10*H: t=c[0]
            elif .025*H<=w<=.14*H and .025*H<=h<=.14*H and len(g)>=4:t='.'
            elif _plusminus(g,H):t='±'
            else:continue
            chars.append((t,B))
        runs=[]
        for t,B in chars:
            if not runs or B[0]-runs[-1][-1][1][2]>.65*H:runs.append([])
            runs[-1].append((t,B))
        results=[]
        for run in runs:
            raw=''.join(t for t,B in run)
            m=re.fullmatch(r'(\d+(?:\.\d+)?)±(\d+(?:\.\d+)?)',raw)
            if not m:continue
            L,T,R,Z=min(q[1][0] for q in run),min(q[1][1] for q in run),max(q[1][2] for q in run),max(q[1][3] for q in run)
            if abs(L-x)>.55*H or R<X-.35*H:continue
            if max(0,min(R,X)-max(L,x))<.75*(X-x):continue
            results.append(dict(value=m[1],tol=m[2],text=raw,bbox=[T,-R,Z,-L] if vertical else [L,T,R,Z],height=H))
        return results[0] if len(results)==1 else None

    def arrow_only(paths,fills,b):
        x,y,X,Y=b;w=X-x;h=Y-y
        if min(w,h)<=0 or max(w/h,h/w)<1.35:return False
        for a in fills:
            B=bounds(a);ww,hh=B[2]-B[0],B[3]-B[1];area=max(0,min(X,B[2])-max(x,B[0]))*max(0,min(Y,B[3])-max(y,B[1]))
            if area<.48*w*h or area<.80*ww*hh:continue
            if max(ww/max(.01,hh),hh/max(.01,ww))<2:return False
            # A real numeral has independent unfilled strokes within its box.
            other=[q for q,g in paths if q[0]>=x-.2*h and q[1]>=y-.2*h and q[2]<=X+.2*h and q[3]<=Y+.2*h and q[3]-q[1]>.5*h]
            if not other:return True
        return False

    def _enclosed_part(gray,b):
        # Distinguish a small enclosed mechanical feature with multiple interior holes
        # from an angle string. Require a connected outline attached to a longer line.
        import cv2
        x,y,X,Y=map(round,b);h,w=gray.shape
        g=gray[max(0,y-3):min(h,Y+3),max(0,x-3):min(w,X+3)]
        if g.size<30:return False
        for thr in (210,235):
            cs,hi=cv2.findContours((g<thr).astype('uint8'),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
            if hi is None:continue
            for i,c in enumerate(cs):
                a,z,W,H=cv2.boundingRect(c)
                if cv2.contourArea(c)<.45*(X-x)*(Y-y) or W<.55*(X-x) or H<.8*(Y-y) or hi[0,i,3]<0:continue
                children=[k for k in range(len(cs)) if hi[0,k,3]==i and cv2.contourArea(cs[k])>=2]
                if len(children)<3:continue
                parent=cs[hi[0,i,3]];px,py,pw,ph=cv2.boundingRect(parent)
                if pw>=g.shape[1]-1 and ph>=H:return True
        return False

    def refine(data,image,root,regions,source):
        rows=read_sources(root,data.get('image_size_px',[]));zone=worksheet_zone(rows)
        if not zone or not source or Path(source).suffix.lower()!='.pdf':return {'changes':[],'excluded':[]}
        if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('bbox_scope')=='unresolved_original_number' for r in data['items']):return {'changes':[],'excluded':[]}
        import fitz
        gray=np.asarray(image.convert('L'));changes=[];excluded=[];keep=[]
        with fitz.open(str(source)) as doc:
            meta=json.loads((Path(root)/'pdf'/'text_layer.json').read_text(encoding='utf-8-sig'));page=doc[int(meta.get('page_number',1))-1]
            if page.rotation:return {'changes':[],'excluded':[]}
            w,h=data['image_size_px'];sx=w/page.rect.width;sy=h/page.rect.height
            if abs(sx/sy-1)>.012:return {'changes':[],'excluded':[]}
            scale=np.array([sx,sy,sx,sy]);paths,fills=_paths(page)
            for r in data['items']:
                p=r.get('parsed',{});b=bbox(r);typ=p.get('type');v=str(p.get('value',''));ev=r.get('evidence',{});fr=ev.get('source_fragments') or []
                scores=[float(z['confidence']) for z in fr if isinstance(z.get('confidence'),(int,float))]
                if not b or r.get('errors') or r.get('review_suggestion') or not scores or p.get('reference') or p.get('basic') or p.get('datums') or p.get('modifiers') or p.get('fit') or p.get('components') or p.get('quantity',1)!=1 or in_table(r,regions):keep.append(r);continue
                if not (zone[0]<=mid(b)[0]<=zone[2] and zone[1]<=mid(b)[1]<=zone[3]):keep.append(r);continue
                pb=(np.array(b)/scale).tolist();vertical=b[3]-b[1]>1.3*(b[2]-b[0]);why=None
                if max(scores)<.75 and typ in ('长度','距离','宽度','高度') and re.fullmatch(r'\d',v) and p.get('upper_deviation') is None and arrow_only(paths,fills,pb):why='OCR文字框实际为PDF实心尺寸箭头，无独立数字笔画'
                if max(scores)<.75 and typ=='角度':
                    gs,_=_glyphs(paths,pb,vertical)
                    if not any(q[1] for q in gs) and _enclosed_part(gray,b):why='低置信度角度OCR位于带多个内孔的封闭零件轮廓，无独立文字笔画'
                if why:excluded.append({'id':r['id'],'reason':why,'item':deepcopy(r)});continue
                if typ in ('长度','距离','宽度','高度','厚度','深度') and re.fullmatch(r'\d+(?:\.\d+)?',v) and not p.get('limit_mode'):
                    q=read_toleranced(paths,pb,vertical)
                    if q:
                        vv,tol=q['value'],q['tol'];newbox=(np.array(q['bbox'])*scale).tolist()
                        # Permit a full independently read label to repair either missing suffix
                        # or common 6/9 OCR inversion. Do not overwrite unrelated conflicts.
                        compatible=v==vv or len(v)==len(vv) and all(a==z or {a,z}=={'6','9'} for a,z in zip(v,vv))
                        oldtol=p.get('upper_deviation');low=p.get('lower_deviation')
                        old_ok=oldtol is None and low is None or oldtol is not None and low is not None and str(oldtol).startswith('+') and str(low).startswith('-') and str(oldtol)[1:]==str(low)[1:] and tol.startswith(str(oldtol)[1:])
                        if compatible and old_ok and (v!=vv or str(oldtol)!='+'+tol) and not in_table({'bbox_px':newbox,'text':q['text']},regions):
                            # Require real axis dimension geometry near the independently read label.
                            # Original implementation's vertical arrow test can be conservative;
                            # existing recorded dimension geometry is also accepted.
                            evidence=ev.get('worksheet_evidence',{}).get('geometry') or ev.get('industrial_fragment',{}).get('geometry') or axis_dimension(gray,newbox,vertical)
                            if evidence:
                                old=deepcopy(p);sub=re.sub(r'为.*$','',r.get('description','')) if r.get('description','').startswith(('图示位置的定位距离','标注位置至中心线')) else '图示位置的定位距离'
                                desc=f'{sub}为{vv} mm，公差为±{tol} mm。';t=Decimal(tol);a=Decimal(vv)
                                p.update(type='距离',value=vv,unit='mm',upper_deviation='+'+tol,lower_deviation='-'+tol,upper_limit=str(a+t),lower_limit=str(a-t),description=desc,display_value=None)
                                r.update(description=desc,bbox_px=newbox,preview_rule_status='review',needs_human_review=True,status='review')
                                r.setdefault('evidence',{})['vector_dimension']={'read':q,'previous':old,'geometry':evidence};r.setdefault('raw_texts',[]).append(q['text'])
                                r['preview_warnings']=list(dict.fromkeys((r.get('preview_warnings') or [])+['PDF矢量笔画重新核对完整标注；公差与单位仍需复核']))
                                changes.append({'id':r['id'],'before':v,'after':vv,'tolerance':tol})
                keep.append(r)
        data['items']=keep
        if excluded:data.setdefault('vector_check_exclusions',[]).extend(excluded)
        return {'changes':changes,'excluded':excluded}
    return _MergedNamespace(**locals())


# ===== 原 vector_axis.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_vector_axis():
    """Vector dimension labels, independent of drawing ID. Strict arrow + stroke evidence.
All dimensions remain review candidates. No expected answers used.
"""
    import math,re
    from collections import defaultdict
    from functools import lru_cache
    import numpy as np
    from vector_dim import arrow_paths
    extract = _section_vector_weld().extract; classify = _section_vector_weld().classify; bounds = _section_vector_weld().bounds; sample = _section_vector_weld().sample; _TM = _section_vector_weld()._TM


    @_memo_page_zone
    def pairs(page,zone):
        seg,ar=arrow_paths(page,zone);out=[]
        if not len(seg):return out
        for i,(x,d,h) in enumerate(ar):
            for y,e,k in ar[i+1:]:
                if np.dot(d,e)>-.995 or not .82<h/k<1.22:continue
                delta=y-x;D=np.linalg.norm(delta);H=(h+k)/2
                if not .20*H<D<450 or abs(d[0]*delta[1]-d[1]*delta[0])>.10*H:continue
                u=delta/D
                if u[0]<-.01 or abs(u[0])<=.01 and u[1]>0:u=-u;o=y.copy();da=e;db=d
                else:o=x.copy();da=d;db=e
                v=np.array([-u[1],u[0]]);a=0.;b=D
                if any(.12*H<np.dot(z-o,u)<D-.12*H and abs(np.dot(z-o,v))<.11*H and .75<H/l<1.33 for z,_,l in ar):continue
                tr=(seg-o)@np.stack([u,v],axis=1);lo=tr.min(axis=1);hi=tr.max(axis=1)
                mask=(np.abs(tr[:,:,1]).max(axis=1)<.08*H)&((hi-lo)[:,0]>.08*H)
                iv=sorted(zip(lo[mask,0],hi[mask,0]));merged=[]
                for l,r in iv:
                    if merged and l<=merged[-1][1]+.08*H:merged[-1][1]=max(merged[-1][1],r)
                    else:merged.append([float(l),float(r)])
                covered=sum(max(0,min(D,r)-max(0,l)) for l,r in merged)
                if covered/D<.84:continue
                # A dimension with outward-positioned arrowheads can put the text above
                # an extension of the dimension line. Require an actual extension.
                L,R=0.,D
                if np.dot(da,u)>.98 and np.dot(db,u)<-.98:
                    for l,r in merged:
                        if l<=-H+.13*H and r>=-H-.13*H and r<=.10*H:L=max(-7*H,l)
                        if l<=D+H+.13*H and r>=D+H-.13*H and l>=D-.10*H:R=min(D+7*H,r)
                # Extension arrows can sit outside short dimensions; text can be above an extension.
                out.append(dict(o=o,u=u,v=v,D=D,H=H,L=L,R=R,intervals=merged))
        return out

    def comps(ss,tol=.018):
        # Exact endpoint connectivity; skip comparisons already proven
        # connected and reuse identical geometry (same segment order + tolerance).
        import hashlib
        arr=np.asarray(ss)
        key=(arr.shape,arr.dtype.str,float(tol),hashlib.sha256(arr.tobytes()).digest())
        def calculate():
            pts=arr.reshape(-1,2);parent=list(range(len(arr)));bucket=defaultdict(list)
            def find(i):
                while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
                return i
            cells=np.floor(pts/tol).astype(int)
            for i,p in enumerate(pts):
                x,y=cells[i];idx=i//2
                for a in range(x-1,x+2):
                    for b in range(y-1,y+2):
                        for j in bucket.get((a,b),()):
                            # No distance computation can change an existing
                            # connection. Preserve the original norm threshold.
                            u,v=find(idx),find(j//2)
                            if u!=v and np.linalg.norm(p-pts[j])<=tol:parent[u]=v
                bucket[(x,y)].append(i)
            groups=defaultdict(list)
            for i in range(len(arr)):groups[find(i)].append(i)
            return list(groups.values())
        indices=_memo_evidence('connected_components',key,calculate)
        return [[ss[i] for i in g] for g in indices]

    # Analytic stroke shapes supplement the shared normalized font digit templates.
    def _sym_templates():
        out=[]
        def poly(k,pts):
            z=sample([[*a,*b] for a,b in zip(pts,pts[1:])]);out.append((k,*z))
        for w in [.22,.34,.44]:
            poly('(',[(w,0),(w*.35,.18),(0,.5),(w*.35,.82),(w,1)])
            poly(')',[(0,0),(w*.65,.18),(w,.5),(w*.65,.82),(0,1)])
        for w in [.45,.6,.75]:
            poly('L',[(0,0),(0,1),(w,1)])
            poly('M',[(0,1),(0,0),(w/2,.58),(w,0),(w,1)])
            poly('M',[(0,1),(0,0),(w/2,1),(w,0),(w,1)])
        # Diameter symbol: two independently observable crossing elements, one circular.
        for ratio in [.60,.75,.9,1.0]:
            t=np.linspace(0,2*np.pi,21);p=np.stack([ratio*(np.cos(t)+1)/2,(np.sin(t)+1)/2],axis=1)
            z=sample([[*a,*b] for a,b in zip(p,p[1:])]+[[0,1,ratio,0]])
            out.append(('Ø',*z))
        return out
    _SYM=_sym_templates()

    @lru_cache(maxsize=8192)
    def _glyph(k):
        ss=np.asarray(k,dtype=float).reshape(-1,4);q=sample(ss)
        if q is None:return None
        a,r=q; scores={}
        for ch,b,s in _TM+_SYM:
            if abs(r-s)>.13:continue
            d=_stroke_distances(a,b);ab=d.min(axis=1);ba=d.min(axis=0)
            v=(ab.mean()+ba.mean())/2+.25*max(_quantile90(ab),_quantile90(ba))+.1*abs(r-s)
            scores[ch]=min(scores.get(ch,9.),float(v))
        z=sorted((v,k) for k,v in scores.items())
        if not z or z[0][0]>.051 or len(z)>1 and z[1][0]-z[0][0]<.014:return None
        return z[0][1],z[0][0]

    def glyph(ss):
        a=np.array(ss).reshape(-1,2,2);lo=a.min(axis=(0,1));hi=a.max(axis=(0,1));w,h=hi-lo
        if h<.08:return None
        a=(a-lo)/h
        # sort segment endpoints to produce location/scale independent cache keys
        k=tuple(sorted(tuple(round(float(x),3) for x in np.asarray(sorted(map(tuple,s))).ravel()) for s in a))
        return _glyph(k)

    def projected_bbox(b,p):
        a=np.array(b).reshape(2,2);corn=np.array([[a[0,0],a[0,1]],[a[0,0],a[1,1]],[a[1,0],a[0,1]],[a[1,0],a[1,1]]]);xy=p['o']+corn@np.stack([p['u'],p['v']]);return [*xy.min(axis=0).tolist(),*xy.max(axis=0).tolist()]

    def classify_mark(g,h,baseline):
        _plusminus = _section_vector_check()._plusminus
        b=bounds(g);x,y,X,Y=b;w,hh=X-x,Y-y
        if .90*h<=hh<=1.10*h and abs(Y-baseline)<.15*h:
            q=glyph(g)
            if q:return q
        if _plusminus(np.asarray(g),h) and abs(Y-baseline)<.18*h:return '±',0.
        if hh<.16*h and w<.17*h and abs(Y-baseline)<.20*h:return '.',0.
        if hh<.07*h and .20*h<w<.65*h and .30*h<baseline-Y<.80*h:return '-',0.
        # Plus consists of an orthogonal pair of short crossing strokes.
        if .20*h<w<.70*h and .20*h<hh<.70*h and .15*h<baseline-Y<.55*h:
            a=np.asarray(g);dx=a[:,2]-a[:,0];dy=a[:,3]-a[:,1]
            hs=a[(abs(dy)<.045*h)&(abs(dx)>.8*w)];vs=a[(abs(dx)<.045*h)&(abs(dy)>.8*hh)]
            if any(abs((q[0]+q[2])/2-(r[0]+r[2])/2)<.10*h and abs((q[1]+q[3])/2-(r[1]+r[3])/2)<.10*h for q in hs for r in vs):return '+',0.
        # Circle with a separate sloping stroke through its center is a diameter mark.
        if .5*h<w<1.1*h and .90*h<hh<1.1*h and abs(Y-baseline)<.18*h:
            cc=comps(g,tol=max(.01,.006*h))
            for ring in cc:
                c=bounds(ring);rw,rh=c[2]-c[0],c[3]-c[1]
                if len(ring)<6 or not .45*h<rw<.95*h or not .45*h<rh<.95*h or not .85<rw/rh<1.15:continue
                pts=np.asarray(ring).reshape(-1,2);cen=np.array([(c[0]+c[2])/2,(c[1]+c[3])/2]);rr=np.linalg.norm(pts-cen,axis=1)
                if np.std(rr)/max(.01,np.mean(rr))>.12:continue
                for ln in g:
                    a,e=np.asarray(ln).reshape(2,2);d=e-a
                    if abs(d[1])<.84*h or not .12<abs(d[0]/d[1])<1.35:continue
                    if np.linalg.norm((a+e)/2-cen)<.13*h:return 'Ø',0.
        # Degree glyph: small closed circular outline above the numeral baseline.
        if .16*h<w<.55*h and .16*h<hh<.55*h and .8<w/hh<1.25 and .62*h<baseline-Y<1.2*h and len(g)>=5:
            pts=np.asarray(g).reshape(-1,2);cen=np.array([(x+X)/2,(y+Y)/2]);rr=np.linalg.norm(pts-cen,axis=1)
            if np.std(rr)/max(.01,np.mean(rr))<.15:return '°',0.
        return None


    def line_runs(a,h,baseline):
        groups = _section_vector_weld().groups
        a=np.asarray(a).reshape(-1,2,2);lo=a.min(axis=1);hi=a.max(axis=1)
        z=(lo[:,1]>=baseline-1.12*h)&(hi[:,1]<=baseline+.14*h)&(hi[:,0]-lo[:,0]<1.4*h)&(hi[:,1]-lo[:,1]<1.2*h)
        ss=a[z].reshape(-1,4)
        if not len(ss):return []
        seq=[]
        for g in groups(ss,.035*h):
            b=bounds(g);q=classify_mark(g,h,baseline)
            if q:seq.append((q[0],b,q[1]))
            elif b[2]-b[0]>.13*h or b[3]-b[1]>.17*h:seq.append(('?',b,0.))
        runs=[]
        for c in seq:
            if not runs or c[1][0]-runs[-1][-1][1][2]>.76*h:runs.append([])
            runs[-1].append(c)
        out=[]
        for cl in runs:
            txt=''.join(c[0] for c in cl);bb=[min(g[1][0] for g in cl),min(g[1][1] for g in cl),max(g[1][2] for g in cl),max(g[1][3] for g in cl)]
            out.append(dict(text=txt,bbox=bb,height=h,glyphs=[(g[0],round(g[2],4)) for g in cl],baseline=baseline))
        return out

    N=r'\d+(?:\.\d+)?'
    MAIN=re.compile(r'(?:Ø)?'+N+r'(?:°)?(?:±'+N+r'(?:°)?|-'+N+r')?|\((?:Ø)?'+N+r'\)|[LM]\d?|\([LM]\d?\)')
    SIGNED=re.compile(r'[+-]'+N+r'|0(?:\.0+)?')

    def read_pair(ss,p):
        H=p['H'];D=p['D'];L,R=p['L'],p['R'];tr=(ss.reshape(-1,2,2)-p['o'])@np.stack([p['u'],p['v']],axis=1)
        lo=tr.min(axis=1);hi=tr.max(axis=1)
        z=(lo[:,0]>=L-.7*H)&(hi[:,0]<=R+.7*H)&(lo[:,1]>=-3.5*H)&(hi[:,1]<=-.025*H)&(np.linalg.norm(tr[:,0]-tr[:,1],axis=1)<2.2*H)
        a=tr[z].reshape(-1,4)
        if not len(a) or len(a)>2500:return []
        seeds=[]
        for g in comps(a,tol=max(.012,.008*H)):
            b=bounds(g);w,h=b[2]-b[0],b[3]-b[1]
            if .18*H<=h<=1.9*H and .10*h<=w<=1.05*h and len(g)>=2:
                q=glyph(g)
                if q and q[0].isdigit():seeds.append((h,b[3]))
        # Evaluate each observed baseline once (font size + baseline), not every glyph.
        unique=[]
        for h,b in sorted(seeds,key=lambda t:-t[0]):
            if not any(abs(h-q)<.075*h and abs(b-y)<.08*h for q,y in unique):unique.append((h,b))
        runs=[]
        for h,b in unique:
            for r in line_runs(a,h,b):
                if not any(r['text']==o['text'] and max(abs(x-y) for x,y in zip(r['bbox'],o['bbox']))<.12*h for o in runs):runs.append(r)
        out=[]
        for r in runs:
            txt=r['text'];bb=r['bbox'];h=r['height'];base=r['baseline'];x,y,X,Y=bb
            if not MAIN.fullmatch(txt) or not .07*h<=-base<=1.7*h or not L-.3*h<=(x+X)/2<=R+.3*h:continue
            # Disconnected smaller +/- lines to the right are actual stacked deviations.
            if '±' not in txt and '-' not in txt and not txt.startswith('('):
                ts=[s for s in runs if .48*h<s['height']<.84*h and SIGNED.fullmatch(s['text']) and -.10*h<s['bbox'][0]-X<.8*h and abs(s['baseline']-base)<1.65*h]
                tops=[s for s in ts if base-s['baseline']>.36*h];bots=[s for s in ts if -.36*h<base-s['baseline']<.36*h]
                pairs2=[(u,l) for u in tops for l in bots if abs(u['bbox'][0]-l['bbox'][0])<.20*h and abs(u['height']-l['height'])<.15*h]
                if len(pairs2)==1:
                    u,l=pairs2[0];r=dict(r,upper=u['text'],lower=l['text']);bb=[min(x,u['bbox'][0],l['bbox'][0]),min(y,u['bbox'][1],l['bbox'][1]),max(X,u['bbox'][2],l['bbox'][2]),max(Y,u['bbox'][3],l['bbox'][3])]
                elif ts:continue
                # Do not output a nominal when smaller unparsed adjacent glyphs are visible.
                elif any(s['bbox'][0]>=X-.1*h and s['bbox'][0]<X+.60*h and .42*h<s['height']<.84*h and abs(s['baseline']-base)<1.5*h and re.search(r'\d',s['text']) for s in runs):continue
            out.append(dict(r,bbox=bb,projected_bbox=projected_bbox(bb,p),pair=p))
        return out


    def read(page,zone):
        ss=extract(page,zone)
        if len(ss)<10:return []
        out=[]
        for p in pairs(page,zone):out.extend(read_pair(ss,p))
        return out
    return _MergedNamespace(**locals())


# ===== 原 vector_numbered.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_vector_numbered():
    """C12.27: source PDF vector inspection markers and dimension glyphs.
No drawing IDs, expected values or reference tables. Conservative horizontal
association; ambiguous matches remain reviewed, never auto-approved.
"""
    import copy, hashlib, math, re, json
    from pathlib import Path
    from collections import Counter
    VERSION='C12.27'
    NUM=r'\d+(?:\.\d+)?'

    def center(r):return ((r[0]+r[2])/2,(r[1]+r[3])/2)
    def width(r):return r[2]-r[0]
    def height(r):return r[3]-r[1]
    def gap(a,b):return max(0,a[0]-b[2],b[0]-a[2])
    def union(a,b):return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    def overlap(a,b):
        if not a or not b:return 0
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1e-6,min(width(a)*height(a),width(b)*height(b)))
    def norm(s):return re.sub(r'\s+','',s).replace('−','-').replace('×','X').upper()
    def numkey(v):
        try:return float(v)
        except (ValueError,TypeError):return None

    def closed(items):
        if not items or any(x[0]!='l' for x in items):return False
        return all(math.dist(tuple(a[2]),tuple(b[1]))<.15 for a,b in zip(items,items[1:]+items[:1]))

    def vector_diameter(path):
        its=path['items'];r=path['rect'];w,h=r.width,r.height
        if path['type']!='s' or not 0.48<w/max(h,.01)<.88 or len(its)<10 or any(x[0]!='l' for x in its):return False
        # A slash across a closed loop; dimensions are relative, not a font ID.
        for j in (1,2,3):
            if len(its)<=j+7 or not closed(its[j:]):continue
            if any(math.dist(tuple(a[2]),tuple(b[1]))>.15 for a,b in zip(its[:j],its[1:j])):continue
            a,b=its[0][1],its[j-1][2]
            if abs(a.x-b.x)>.55*w and abs(a.y-b.y)>.85*h and (a.x-b.x)*(a.y-b.y)<0:return True
        return False

    def _collect_uncached(page):
        paths=_page_drawings(page);lines=[]
        for b in page.get_text('rawdict')['blocks']:
            for l in b.get('lines',[]):
                if abs(l['dir'][0]-1)>.01 or abs(l['dir'][1])>.01:continue
                chars=[c for x in l['spans'] for c in x.get('chars',[])];s=''.join(c['c'] for c in chars).strip(); ink=[c['bbox'] for c in chars if c['c'].strip()];r=[min(x[0] for x in ink),min(x[1] for x in ink),max(x[2] for x in ink),max(x[3] for x in ink)] if ink else list(l['bbox'])
                if s and height(r)>0:lines.append(dict(text=s,b=r,chars=chars))
        markers=[];rawmarkers=[]
        for l in lines:
            if not re.fullmatch(r'\d{1,3}',l['text']):continue
            r=l['b'];x,y=center(r);h=height(r);shapes=[]
            for p in paths:
                b=list(p['rect']);w,H=width(b),height(b);its=p['items'];cx,cy=center(b)
                if p['type']!='s' or not(1.3*h<H<2.7*h and 1.3*h<w<3.5*h and abs(x-cx)<.18*h and abs(y-cy)<.18*h):continue
                if (len(its)==6 and closed(its)) or (len(its)==1 and its[0][0]=='qu' and .85<w/H<1.15 and abs(its[0][1].ul.x-its[0][1].ll.x)>.4*w):shapes.append((b,'hexagon' if len(its)==6 else 'diamond'))
                elif len(its)>=12 and closed(its) and .90<w/H<1.10:shapes.append((b,'circle'))
            if shapes:
                b,shape=max(shapes,key=lambda t:width(t[0])*height(t[0]));rawmarkers.append(dict(number=l['text'],b=b,shape=shape))
        # Circles alone can be revision or feature markers: only use pages with distinct polygon tags.
        if sum(m['shape'] in ('hexagon','diamond') for m in rawmarkers)<2:return [],[],lines
        markers=rawmarkers
        dia=[list(p['rect']) for p in paths if vector_diameter(p)]
        axis=axis_segments(paths)
        # General row-level numeric extraction. Retain exact printed precision.
        cands=[]
        for l in lines:
            t=norm(l['text']);r=l['b'];h=height(r);x,y=center(r)
            if any(overlap(r,m['b'])>.65 for m in markers):continue
            m=re.fullmatch(r'(?:(\d+)X)?([RØΦ⌀])?('+NUM+r')(?:±('+NUM+r'))?(MAX|MIN)?',t)
            thread=re.fullmatch(r'M('+NUM+r')X('+NUM+r')-([0-9]+[A-Z])(?:THRU|('+NUM+r')MIN)',t)
            if not m and not thread:continue
            b=list(r);p=dict(type='长度',value=None,quantity=1,reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],through=False,feature=None,unit=None,display_value=None,context='dimension',status='review',review_reasons=[])
            raw=[l['text']];evidence=[]
            frame=find_frame(r,axis)
            if frame:
                # A numeric field inside a feature-control frame is not a length.
                # Only the unambiguous flatness symbol is decoded in this release.
                if m and not thread and re.fullmatch(NUM,t) and flatness_symbol(frame,paths):
                    p.update(type='平面度',value=t,display_value=t,feature='flatness');cands.append(dict(b=union(r,frame),raw=raw,parsed=p,evidence=['闭合形位公差框及平面度平行四边形'],h=h))
                continue
            if thread:
                p.update(type='螺纹',value='M'+thread[1]+'×'+thread[2]+'-'+thread[3],through=t.endswith('THRU'),feature='thread');p['display_value']=p['value']+(' THRU' if p['through'] else '');evidence.append('完整螺纹文字')
                if thread[4]:p['minimum_thread_depth']=thread[4];p['display_value']+='；深度≥'+thread[4]
                groups=[a for a in lines if re.fullmatch(r'\d+X',norm(a['text'])) and abs(a['b'][0]-r[0])<.25*h and .7*h<y-center(a['b'])[1]<2.45*h]
                if len(groups)==1:
                    p['quantity']=int(norm(groups[0]['text'])[:-1]);raw.append(groups[0]['text']);evidence.append('同一孔组标注列的数量前缀')
            else:
                q,pre,v,tol,lim=m.groups();p['value']=v;p['quantity']=int(q or 1);p['type']='半径' if pre=='R' else '直径' if pre else '长度'
                if tol:p.update(upper_deviation='+'+tol,lower_deviation='-'+tol)
                def near(s,left=True,limit=1.1):
                    options=[]
                    for a in lines:
                        ar=a['b'];g=(r[0]-ar[2] if left else ar[0]-r[2]);
                        if re.fullmatch(s,norm(a['text'])) and -.1*h<=g<=limit*h and abs(center(ar)[1]-y)<.25*h:options.append((abs(g),a))
                    return min(options,key=lambda q:q[0])[1] if options else None
                # Glyph preceding the actual printed number, matching its baseline and size.
                ds=[a for a in dia if -.05*h<=r[0]-a[2]<=.65*h and abs(center(a)[1]-y)<.18*h and .65*h<height(a)<1.1*h]
                if ds and not pre:
                    a=min(ds,key=lambda a:abs(r[0]-a[2]));p['type']='直径';b=union(b,a);evidence.append('斜线穿过闭合圆环的直径符号')
                rad=near('R',True,.65)
                if rad and p['type']=='长度':p['type']='半径';b=union(b,rad['b']);raw.append(rad['text']);evidence.append('半径前缀')
                if not lim:
                    a=near('MAX|MIN',False,1.0)
                    if a:lim=norm(a['text']);b=union(b,a['b']);raw.append(a['text'])
                if lim:
                    p['limit_mode']='max' if lim=='MAX' else 'min';p['upper_limit' if lim=='MAX' else 'lower_limit']=v;evidence.append('极限标记')
                a=near(r'\(',True,2.4);c=near(r'\)',False,.7)
                if a and c and not tol and not lim:
                    p['reference']=True;b=union(union(b,a['b']),c['b']);raw.extend([a['text'],c['text']]);evidence.append('成对参考尺寸括号')
                # Degree sign: small closed loop at top-right of numeric text.
                if p['type']=='长度':
                    # Look at the nominal number's right edge, not the end of MAX or tolerance text.
                    actual=''.join(x['c'] for x in l['chars']);pos=actual.find(v);nb=r
                    if pos>=0:
                        cb=[x['bbox'] for x in l['chars'][pos:pos+len(v)]]
                        if cb:nb=[min(x[0] for x in cb),min(x[1] for x in cb),max(x[2] for x in cb),max(x[3] for x in cb)]
                    for path in paths:
                        a=list(path['rect']);w,H=width(a),height(a)
                        if .06*h<w<.28*h and .06*h<H<.28*h and .7<w/H<1.4 and 0<=a[0]-nb[2]<.35*h and nb[1]-.12*h<a[1]<nb[1]+.45*h and closed(path['items']):
                            p['type']='角度';p['unit']='°';b=union(b,a);evidence.append('角度上标小圆');break
                if p['type']=='角度' and not tol:
                    tt=near(r'±'+NUM,False,1.4)
                    if tt:
                        val=norm(tt['text'])[1:];p.update(upper_deviation='+'+val,lower_deviation='-'+val);b=union(b,tt['b']);raw.append(tt['text']);evidence.append('同一角度标注的独立公差')
                if p['type']=='长度' and any(re.fullmatch(r'SEALING\s+WIDTH',l2['text'],re.I) and abs(l2['b'][0]-r[0])<.3*h and .65*h<center(l2['b'])[1]-y<1.4*h for l2 in lines):
                    p['type']='宽度';p['feature']='sealing_width';evidence.append('密封宽度文字说明')
                if not q and not p['reference']:
                    # Quantity token is usually separated from the diameter symbol.
                    a=near(r'\d+X',True,3.0)
                    if a and gap(a['b'],b)<1.6*h and not any(overlap(a['b'],m['b'])>.15 for m in markers):
                        p['quantity']=int(norm(a['text'])[:-1]);b=union(b,a['b']);raw.append(a['text']);evidence.append('数量前缀')
                if '.' not in v and p['type'] not in ('角度','直径','半径','平面度') and not tol and not lim:continue
                # A depth second token or a chamfer angle sharing the line must not be silently ignored.
                # For now do not parse an incomplete compound expression as standalone diameter.
                others=[a for a in lines if a is not l and abs(center(a['b'])[1]-y)<.22*h and -.05*h<=a['b'][0]-r[2]<2*h and re.fullmatch(NUM+r'(?:MAX|MIN)?',norm(a['text'])) and not any(overlap(a['b'],m['b'])>.5 for m in markers)]
                if others and not p['reference'] and p['type']!='角度':
                    # Merging the companion depth token is handled from vector glyphs below.
                    evidence.append('adjacent_numeric')
                preout={'半径':'R','直径':'Ø'}.get(p['type'],'');disp=preout+v+('°' if p['type']=='角度' else '')+(' '+lim if lim else '')
                p['display_value']='('+disp+')' if p['reference'] else disp
            if not evidence and p['type']=='长度' and p.get('reference') is False and not p.get('upper_deviation') and not re.fullmatch(NUM,t):continue
            cands.append(dict(b=b,raw=raw,parsed=p,evidence=evidence,h=h))
        cands=combine_compounds(cands,paths,lines)
        return markers,cands,lines

    def collect(page):
        # H021: cache only immutable, source-derived evidence within this job.
        # Consumers may mutate candidates, so each call owns its own copy.
        doc=page.parent
        try:
            path=Path(doc.name);st=path.stat()
            if not path.is_file() or getattr(doc,'is_dirty',False):
                return _collect_uncached(page)
            key=(str(path.resolve()),st.st_size,st.st_mtime_ns,page.number,
                 page.rotation,tuple(page.rect),tuple(page.cropbox),tuple(page.mediabox))
        except (OSError,TypeError,ValueError,AttributeError):
            return _collect_uncached(page)
        entry=getattr(_collect_runtime,'entry',None)
        if entry is not None and entry[0]==key:
            return copy.deepcopy(entry[1])
        result=_collect_uncached(page)
        _collect_runtime.entry=(key,copy.deepcopy(result))
        return result

    def associate(markers,cands):
        proposals=[]
        for m in markers:
            mb=m['b'];mx,my=center(mb);scores=[]
            for i,c in enumerate(cands):
                b=c['b'];cx,cy=center(b);h=c['h'];g=gap(b,mb)
                if c['parsed'].get('reference') or overlap(b,mb)>.10 or g>1.7*h:continue
                dy=abs(cy-my)/h; vertical=-.12*h<=b[1]-mb[3]<=.78*h and b[0]-.1*h<=mx<=b[2]+.1*h
                if dy>.31 and not (vertical and (numkey(c['parsed'].get('value')) or 0)>=1):continue
                if any(o is not m and overlap(b,o['b'])>.15 for o in markers):continue
                scores.append((g/h+2*dy if dy<=.31 else 1.1+(b[1]-mb[3])/h+abs(mx-cx)/max(width(b),h)*.3,i))
            scores.sort()
            if scores and (len(scores)==1 or scores[1][0]-scores[0][0]>.42):proposals.append((scores[0][0],m,scores[0][1]))
        out=[]
        for score,m,i in proposals:
            rivals=[s for s,o,j in proposals if j==i and o is not m]
            if not rivals or min(rivals)-score>.42:out.append((m,cands[i]))
        return out

    def between(a,b,path,h):
        r=list(path['rect']);x,y=center(r)
        return a[2]-.12*h<=r[0] and r[2]<=b[0]+.12*h and abs(y-center(a)[1])<.35*h and .32*h<width(r)<.85*h and .32*h<height(r)<.85*h

    def glyph(path):
        its=path['items'];r=path['rect'];w,h=r.width,r.height
        if any(x[0]!='l' for x in its) or not .75<w/max(h,.01)<1.3:return None
        if len(its)==2:
            slopes=[]
            for _,a,b in its:
                if abs(a.x-b.x)<.8*w or abs(a.y-b.y)<.8*h:return None
                slopes.append((a.x-b.x)*(a.y-b.y))
            if slopes[0]*slopes[1]<0:return 'cross'
        if len(its)==4:
            hor=[(a,b) for _,a,b in its if abs(a.y-b.y)<.05*h and abs(a.x-b.x)>.85*w]
            vert=[(a,b) for _,a,b in its if abs(a.x-b.x)<.05*w and abs(a.y-b.y)>.85*h]
            if len(hor)==len(vert)==1 and abs(hor[0][0].y-r.y0)<.05*h and abs(vert[0][0].x-(r.x0+r.x1)/2)<.1*w:
                diag=[(a,b) for _,a,b in its if abs(a.x-b.x)>.2*w and abs(a.y-b.y)>.35*h]
                if len(diag)==2 and all(any(abs(q.y-r.y1)<.05*h and abs(q.x-(r.x0+r.x1)/2)<.1*w for q in (a,b)) for a,b in diag):return 'depth'
        return None

    def combine_compounds(cands,paths,lines):
        out=[];used=set();glyphs=[(p,glyph(p)) for p in paths if len(p['items']) in (2,4)];glyphs=[(p,g) for p,g in glyphs if g]
        for i,a in enumerate(cands):
            if i in used:continue
            p=a['parsed'];h=a['h'];opts=[]
            for j,b in enumerate(cands):
                if i==j or j in used or b['b'][0]<a['b'][2]-.12*h or gap(a['b'],b['b'])>3*h or abs(center(a['b'])[1]-center(b['b'])[1])>.22*h:continue
                q=b['parsed'];gs=[(path,g) for path,g in glyphs if between(a['b'],b['b'],path,h)]
                if len(gs)!=1:continue
                path,g=gs[0]
                if g=='cross' and p['type']=='长度' and q['type']=='角度':opts.append((j,b,path,g))
                if g=='depth' and p['type']=='直径' and q['type']=='长度' and not q.get('reference') and not q.get('upper_deviation'):opts.append((j,b,path,g))
            if len(opts)==1:
                j,b,path,g=opts[0];used.add(j);a=copy.deepcopy(a);p=a['parsed'];q=b['parsed'];a['b']=union(union(a['b'],b['b']),list(path['rect']));a['raw']+=b['raw'];a['evidence']+=b['evidence']+['矢量'+('乘号连接角度' if g=='cross' else '深度符号连接孔径与孔深')];a['evidence']=[e for e in a['evidence'] if e!='adjacent_numeric']
                if g=='cross':p.update(type='倒角',angle=q['value'],display_value=str(p['value'])+'×'+str(q['value'])+'°')
                else:
                    p.update(type='孔',feature='hole',depth=q['value'],depth_limit=q.get('limit_mode'),display_value=p['display_value']+'×'+q['display_value'])
            if 'adjacent_numeric' not in a['evidence']:out.append(a)
        return out

    def label_for(b,lines):
        tags=[];x,y=center(b)
        for l in lines:
            m=re.fullmatch(r'(DETAIL|VIEW|SECTION)\s+([A-Z](?:\s*-\s*[A-Z])?)',l['text'],re.I)
            if not m:continue
            r=l['b'];cx,cy=center(r)
            if cy<y:continue
            tags.append((math.hypot((cx-x)*.65,cy-y),{'DETAIL':m[2]+'局部放大图','VIEW':m[2]+'向视图','SECTION':m[2]+'剖视图'}[m[1].upper()]+'中'))
        tags.sort();return tags[0][1] if tags and (len(tags)==1 or tags[1][0]>tags[0][0]*1.25) else '图示'

    def description(p,view):
        t=p['type'];v=p['value'];unit=p.get('unit');u=' '+unit if unit and unit!='°' else '';q=p.get('quantity') or 1
        # Avoid generic "the dimension is" when the geometry tells us a real feature.
        prefix=view
        if t=='螺纹':
            body=(f'{q}处' if q>1 else '')+v+('贯通螺纹孔' if p.get('through') else '螺纹孔')
            return prefix+'设有'+body+('，螺纹段深度不得小于'+p['minimum_thread_depth']+u if p.get('minimum_thread_depth') else '')+'。'
        if t=='倒角':body='倒角为'+v+'×'+p['angle']+'°'
        elif t=='孔':
            body=(f'{q}处孔的' if q>1 else '孔的')+'直径'+('不得大于' if p.get('limit_mode')=='max' else '不得小于' if p.get('limit_mode')=='min' else '为')+v+u+'，深度'+('不得大于' if p.get('depth_limit')=='max' else '不得小于' if p.get('depth_limit')=='min' else '为')+p['depth']+u
        elif t=='角度':body='标注角度'+('不得大于' if p.get('limit_mode')=='max' else '不得小于' if p.get('limit_mode')=='min' else '为')+v+'°'
        elif t=='平面度':body='所指表面的平面度公差为'+v+u
        elif t=='宽度' and p.get('feature')=='sealing_width':body='密封面的有效宽度'+('不得小于' if p.get('limit_mode')=='min' else '为')+v+u
        else:
            noun={'半径':'圆角半径','直径':(f'{q}处圆形轮廓的直径' if q>1 else '圆形轮廓的直径'),'长度':(f'{q}处尺寸的距离' if q>1 else '所示距离'),'距离':'所示距离'}.get(t,t)
            if p.get('reference'):noun+='方向参考尺寸' if t=='长度' else '参考值'
            body=noun+('不得大于' if p.get('limit_mode')=='max' else '不得小于' if p.get('limit_mode')=='min' else '为')+v+u
        hi,lo=p.get('upper_deviation'),p.get('lower_deviation')
        if hi is not None and lo is not None:
            if hi.startswith('+') and lo=='-'+hi[1:]:body+='，公差为±'+hi[1:]+('°' if t=='角度' else u)
            else:body+='，上偏差为'+hi+u+'，下偏差为'+lo+u
        return prefix+body+'。'

    def pixbox(b,s):return [round(x*s,3) for x in b]
    def keynum(n):return str(int(n)) if n is not None and str(n).isdigit() else None

    def update_row(old,m,c,scale,lines,unit):
        p=copy.deepcopy(c['parsed']);p['unit']=p.get('unit') or unit
        if p.get('reference') and p['type']=='长度':p['type']='距离'
        p['raw_text']=' '.join(c['raw']);p['normalized_text']=p['raw_text'];p['description']=description(p,label_for(c['b'],lines));p['status']='review'
        b=pixbox(c['b'],scale);n=m['number'] if m else None
        warn='原PDF矢量符号和文字位置一致；结构含义及原编号关联仍需复核' if m else '原PDF参考尺寸括号及文字位置一致；需复核结构含义'
        if not p['unit']:warn+='；图纸单位未确认'
        p['review_reasons']=[warn]
        row=copy.deepcopy(old) if old else {}
        if old:row['c1227_previous']={k:copy.deepcopy(old.get(k)) for k in ('parsed','raw_texts','description','bbox_px','source_number','evidence')}
        ev=copy.deepcopy(row.get('evidence') or {}) if old and overlap(b,old.get('bbox_px'))>.65 and numkey(old.get('parsed',{}).get('value'))==numkey(p.get('value')) else {};ev['vector_numbered']={'version':VERSION,'rules':c['evidence'],'pdf_text':c['raw'],'bbox_px':b}
        if m:
            ev['numbering']={'number':n,'bbox_px':pixbox(m['b'],scale),'shape':m['shape'],'status':'proposed_link','needs_review':True,'source':'PDF闭合检验框及文字位置'}
        else:ev.pop('numbering',None)
        row.update(id=row.get('id') or ('VN-'+(n if n else f'{round(b[0])}-{round(b[1])}')),number=n,source_number=n,suggested_new_number=None,raw_texts=c['raw'],parsed=p,original_parsed=copy.deepcopy(p),bbox_px=b,bbox_scope='whole_annotation' if m else 'unresolved_original_number',reasons=[warn],evidence=ev,status='review',inspection_confirmed=False,draw_new=False,errors=[],inspection_role='reference' if p['reference'] else 'candidate',description=p['description'],preview_rule_status='review',review_state='未复核',preview_warnings=[warn],review_suggestion=None,needs_human_review=True)
        for k in ('display_number','number_kind','bubble','number_reason','human_confirmed','manual_confirmation'):row.pop(k,None)
        return row

    def apply(data,image,root,source):
        report={'version':VERSION,'changed':[],'added':[],'duplicates_removed':[],'marker_conflicts':[],'scope_removed':[]}
        data['c1227_vector']=report
        source=Path(source) if source else None;root=Path(root);pp=root/'pdf'/'text_layer.json';np=root/'number'/'result.json'
        if not source or source.suffix.lower()!='.pdf' or not source.is_file() or not pp.is_file() or not np.is_file():return report
        from numbering import _section_numbered_extra; counts = _section_numbered_extra().counts
        from region_classifier import _section_output_scope; scope = _section_output_scope().apply
        import fitz
        pdf=json.loads(pp.read_text(encoding='utf-8-sig'));nr=json.loads(np.read_text(encoding='utf-8-sig'))
        if pdf.get('image_size_px')!=data.get('image_size_px') or list(image.size)!=data.get('image_size_px') or pdf.get('page_rotation',0)!=0:return report
        # Only pages that have a real original-number branch. A full-page numbered PDF
        # with missed polygon detection is supported if vector inspection tags are abundant.
        if not pdf.get('has_text'):return report
        sha=data.get('original_source_sha256')
        if sha and hashlib.sha256(source.read_bytes()).hexdigest()!=sha:return report
        scale=float(pdf.get('dpi',0))/72
        if not scale:return report
        with fitz.open(source) as doc:
            pg=int(pdf['page_number'])-1
            if not 0<=pg<len(doc):return report
            page=doc[pg]
            if abs(page.rect.width*scale-image.width)>1.1 or abs(page.rect.height*scale-image.height)>1.1:return report
            markers,cands,lines=collect(page)
        if len(markers)<2:return report
        # Require that the earlier geometry recognizer sees at least one of these tags.
        # This guards the existing A-E and unnumbered worksheet pathways.
        prior={keynum(m.get('number')) for m in nr.get('original_links',[])}
        if not any(keynum(m['number']) in prior for m in markers):return report
        pairs=associate(markers,cands)
        rows=data['items'];units={r.get('parsed',{}).get('unit') for r in rows if r.get('parsed',{}).get('unit') in ('mm','in')}
        unit=next(iter(units)) if len(units)==1 else None
        if any(re.search(r'\b(?:DIMENSIONS|DIMENSION)\s+(?:ARE\s+)?IN\s+MILLIMETERS\b',l['text'],re.I) for l in lines):unit='mm'
        # Apply existing exclusion gate on all prospective rows, not just the old result.
        new_specs=[];reserved=set();by_number={}
        for r in rows:
            n=keynum(r.get('source_number'))
            if n:by_number.setdefault(n,[]).append(r)
        planned={keynum(m['number']) for m,c in pairs}
        displaced=[]
        for m,c in pairs:
            n=keynum(m['number']);old=by_number.get(n,[])
            if len(old)>1 or any(r.get('inspection_confirmed') or r.get('human_confirmed') or r.get('review_suggestion') for r in old):continue
            r=old[0] if old else None;b=pixbox(c['b'],scale)
            conflicts=[o for o in rows if o is not r and o.get('source_number') is not None and overlap(b,o.get('bbox_px'))>.55 and keynum(o.get('source_number'))!=n]
            # Other known direct pairings will be corrected in the same transaction.
            # An unresolved marker with a borrowed text line must not block a correct tag.
            if any(o.get('inspection_confirmed') or o.get('human_confirmed') or o.get('review_suggestion') or (keynum(o.get('source_number')) not in planned and o.get('parsed',{}).get('type')!='待确认') for o in conflicts):continue
            displaced.extend((o,n) for o in conflicts if keynum(o.get('source_number')) not in planned)
            # Preserve validated engineering attributes from earlier modules unless there
            # is independent full vector evidence for the replacement.
            if r:
                p=r.get('parsed',{});t=p.get('type');q=c['parsed'];equal=numkey(p.get('value')) is not None and numkey(p.get('value'))==numkey(q.get('value'))
                if p.get('datums') or p.get('modifiers') or p.get('basic') or p.get('fit') or p.get('components') or t in ('表面粗糙度','位置度','平面度','平行度','倾斜度','垂直度','圆跳动','全跳动','圆度','圆柱度','同心度','对称度'):continue
                if not equal and t not in ('长度','距离','待确认','半径','直径','孔','角度','倒角','螺纹'):continue
                if equal and not c['evidence'] and t==q['type'] and p.get('quantity')==q['quantity'] and p.get('upper_deviation')==q.get('upper_deviation') and p.get('lower_deviation')==q.get('lower_deviation') and overlap(b,r.get('bbox_px'))>.65:continue
            if r and numkey(r.get('parsed',{}).get('value')) is not None and numkey(r['parsed']['value'])==numkey(c['parsed']['value']) and overlap(b,r.get('bbox_px'))>.65:
                c=copy.deepcopy(c);q=c['parsed'];prev=r['parsed']
                if not q.get('upper_deviation') and prev.get('upper_deviation') is not None and prev.get('lower_deviation') is not None:q.update(upper_deviation=prev['upper_deviation'],lower_deviation=prev['lower_deviation'])
                if q.get('quantity')==1 and isinstance(prev.get('quantity'),int) and prev['quantity']>1:q['quantity']=prev['quantity']
            new=update_row(r,m,c,scale,lines,unit);new_specs.append((r,new));reserved.add(n)
        # References with independently reconstructed parentheses / diameter glyphs.
        # They must not be in an original marker and are never assigned arbitrary numbers.
        for c in cands:
            if not c['parsed'].get('reference'):continue
            b=pixbox(c['b'],scale);matches=[r for r in rows if overlap(b,r.get('bbox_px'))>.55 and not r.get('inspection_confirmed') and (r.get('source_number') is None or keynum(r.get('source_number')) in reserved)]
            # A displaced bad original link may release its old reference dimension.
            old=next((r for r in matches if r.get('source_number') is None),None)
            if any(r.get('source_number') is not None and keynum(r.get('source_number')) not in reserved and overlap(b,r.get('bbox_px'))>.55 for r in rows):continue
            if old and old.get('parsed',{}).get('reference') and old['parsed'].get('type') in (c['parsed']['type'],'距离' if c['parsed']['type']=='长度' else c['parsed']['type']) and numkey(old['parsed'].get('value'))==numkey(c['parsed']['value']):continue
            new_specs.append((old,update_row(old,None,c,scale,lines,unit)))
        if new_specs:
            scope_data={'image_size_px':data['image_size_px'],'items':[new for _,new in new_specs],'counts':{}}
            removed=scope(scope_data,image,root);good={id(x) for x in scope_data['items']};report['scope_removed']=[x['id'] for x in removed]
            for old,new in new_specs:
                if id(new) not in good:continue
                # Remove only an unnumbered duplicate at the same location, never an
                # independent original inspection number. Keep former wrong links in audit.
                dup=[r for r in rows if r is not old and r.get('source_number') is None and not r.get('inspection_confirmed') and overlap(r.get('bbox_px'),new['bbox_px'])>.66 and numkey(r.get('parsed',{}).get('value')) is not None and numkey(r.get('parsed',{}).get('value'))==numkey(new['parsed'].get('value'))]
                for r in dup:
                    rows.remove(r);report['duplicates_removed'].append(r['id'])
                if old is not None and any(r is old for r in rows):
                    idx=next(i for i,r in enumerate(rows) if r is old);rows[idx]=new;report['changed'].append({'id':new['id'],'number':new.get('source_number'),'before':old.get('parsed',{}).get('value'),'after':new['parsed']['display_value'],'type':new['parsed']['type']})
                elif old is None:
                    if any(r['id']==new['id'] for r in rows):continue
                    rows.append(new);report['added'].append({'id':new['id'],'number':new.get('source_number'),'value':new['parsed']['display_value'],'type':new['parsed']['type']})
        # Never let an original inspection marker be treated as a physical measurement.
        # Keep its association unresolved if the previous numeric candidate was another tag.
        mboxes=[(m['number'],pixbox(m['b'],scale)) for m in markers]
        for row in rows:
            if row.get('inspection_confirmed') or row.get('human_confirmed') or not row.get('source_number') or row.get('evidence',{}).get('vector_numbered'):continue
            v=row.get('parsed',{}).get('value');hits=[n for n,b in mboxes if overlap(b,row.get('bbox_px'))>.8 and str(v).lstrip('0')==n.lstrip('0') and keynum(n)!=keynum(row['source_number'])]
            if not hits:continue
            row['c1227_previous']={'parsed':copy.deepcopy(row['parsed']),'bbox_px':row.get('bbox_px'),'raw_texts':row.get('raw_texts')}
            row['parsed'].update(type='待确认',value=None,display_value=None,quantity=None,status='review',upper_deviation=None,lower_deviation=None);row['description']='原检验编号尚未关联到独立的尺寸标注。';row['parsed']['description']=row['description'];row['preview_warnings']=['原候选位于另一检验编号内部，禁止作为尺寸'];row['preview_rule_status']='review';row['status']='review';row['needs_human_review']=True;report['marker_conflicts'].append({'number':row['source_number'],'rejected_number':hits})
        for row,n in displaced:
            if not any(r is row for r in rows):continue
            if not any(keynum(r.get('source_number'))==n and r.get('evidence',{}).get('vector_numbered') for r in rows):continue
            row['c1227_previous']={'parsed':copy.deepcopy(row['parsed']),'bbox_px':row.get('bbox_px'),'raw_texts':row.get('raw_texts')}
            row['parsed'].update(type='待确认',value=None,display_value=None,quantity=None,status='review');row['description']='原检验编号尚未关联到独立的尺寸标注。';row['parsed']['description']=row['description'];row['preview_warnings']=['同一尺寸已由原始矢量检验框重新关联，当前编号需独立复核'];row['preview_rule_status']='review';row['status']='review';row['needs_human_review']=True
            report['marker_conflicts'].append({'number':row['source_number'],'reassigned_to':n})
        # A wrong old link can hide an independently boxed basic dimension. Reuse the
        # already validated C12.26 proposal gate after moving that association.
        if any(x.get('before')!=x.get('after') for x in report['changed']):
            from numbering import _section_numbered_extra; propose = _section_numbered_extra().propose
            recovered,extra=propose(data,root)
            if recovered:
                trial={'image_size_px':data['image_size_px'],'items':recovered,'counts':{}}
                scope(trial,image,root)
                for row in trial['items']:
                    if any(r['id']==row['id'] for r in rows):continue
                    rows.append(row);report['added'].append({'id':row['id'],'number':None,'value':row['parsed']['value'],'type':row['parsed']['type'],'rule':'解除错误编号关联后恢复理论正确尺寸'})
        counts(data)
        print('C12.27 矢量编号关联：修正',len(report['changed']),'新增',len(report['added']),'重复剔除',len(report['duplicates_removed']),'编号误读',len(report['marker_conflicts']),flush=True)
        return report

    def axis_segments(paths):
        h=[];v=[]
        for p in paths:
            for i in p['items']:
                if i[0]!='l':continue
                a,b=i[1:];dx,dy=abs(a.x-b.x),abs(a.y-b.y)
                if dx>2 and dy<.08:h.append((min(a.x,b.x),max(a.x,b.x),(a.y+b.y)/2))
                elif dy>2 and dx<.08:v.append((min(a.y,b.y),max(a.y,b.y),(a.x+b.x)/2))
        return h,v

    def find_frame(b,axis):
        # Match top/bottom rules and the vertical separator to the left of the
        # tolerance value. Plain single-cell basic-dimension boxes are not frames.
        h=height(b);x,y=center(b);H,V=axis
        tops=[a for a in H if a[0]<b[0]-.6*h and a[1]>b[2]-.08*h and b[1]-.4*h<a[2]<b[1]+.13*h]
        bottoms=[a for a in H if a[0]<b[0]-.6*h and a[1]>b[2]-.08*h and b[3]-.13*h<a[2]<b[3]+.4*h]
        for t in tops:
            for bot in bottoms:
                if abs(t[0]-bot[0])>.08*h or abs(t[1]-bot[1])>.08*h:continue
                verts=[a[2] for a in V if abs(a[0]-t[2])<.12*h and abs(a[1]-bot[2])<.12*h and t[0]-.06*h<=a[2]<=t[1]+.06*h]
                if len(verts)>=3 and any(t[0]+.4*h<x<b[0]+.1*h for x in verts):return [t[0],t[2],t[1],bot[2]]
        return None

    def flatness_symbol(frame,paths):
        h=height(frame);x0,y0,x1,y1=frame
        for p in paths:
            b=list(p['rect']);its=p['items']
            if not (.1*h<b[0]-x0<.5*h and b[2]<x0+1.6*h and y0+.1*h<b[1]<b[3]<y1-.1*h and .85*h<width(b)<1.3*h and .4*h<height(b)<.7*h and closed(its)):continue
            hor=[i for i in its if abs(i[1].y-i[2].y)<.05*h];sl=[i for i in its if abs(i[1].y-i[2].y)>.35*h and abs(i[1].x-i[2].x)>.15*h]
            if len(hor)>=2 and len(sl)==2 and (sl[0][1].x-sl[0][2].x)*(sl[0][1].y-sl[0][2].y)*(sl[1][1].x-sl[1][2].x)*(sl[1][1].y-sl[1][2].y)>0:return True
        return False
    return _MergedNamespace(**locals())


# ===== 原 frame_read.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_frame_read():
    """Read closed vector tolerance frames, independent of OCR misreading symbols."""
    import json,re,math
    from copy import deepcopy
    from pathlib import Path
    import numpy as np
    from recover import _section_industrial; read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone; ov = _section_industrial().ov; bbox = _section_industrial().bbox
    from region_classifier import _section_table_regions; in_table = _section_table_regions().in_table
    vw = _section_vector_weld()
    narrow_digit = _section_weld_read().narrow_digit

    def shape(g):
        if len(g) not in (2,3,4):return None
        b=vw.bounds(g);w,h=b[2]-b[0],b[3]-b[1];s=max(w,h)
        if min(w,h)<.15*s:return None
        def horiz(a):return abs(a[3]-a[1])<.05*s and abs(a[2]-a[0])>.2*s
        def vert(a):return abs(a[2]-a[0])<.05*s and abs(a[3]-a[1])>.2*s
        H=[a for a in g if horiz(a)]; V=[a for a in g if vert(a)]
        if len(g)==2 and len(H)==len(V)==1:
            a,c=H[0],V[0];x=(c[0]+c[2])/2;y=(a[1]+a[3])/2
            if abs(x-(a[0]+a[2])/2)<.18*s and abs(max(c[1],c[3])-y)<.07*s:return '垂直度'
        if len(g)==3 and len(H)==3:
            a,c,d=sorted(H,key=lambda a:a[1]);l=lambda a:abs(a[0]-a[2]);mid=lambda a:(a[0]+a[2])/2
            if .28*l(c)<l(a)<.65*l(c) and .28*l(c)<l(d)<.65*l(c) and abs(l(a)-l(d))<.1*s and max(abs(mid(a)-mid(c)),abs(mid(d)-mid(c)))<.1*s:return '对称度'
        if len(g)==4 and len(H)==2 and not V:
            a,c=sorted(H,key=lambda a:a[1]);diag=[p for p in g if not horiz(p)]
            if abs(abs(a[2]-a[0])-abs(c[2]-c[0]))<.08*s and len(diag)==2 and all((p[2]-p[0])*(p[3]-p[1])<0 for p in diag):
                # Four endpoints must form a closed parallelogram.
                pts=np.asarray(g).reshape(-1,2)
                if all(sum(np.linalg.norm(pts-p,axis=1)<.06*s)==2 for p in pts):return '平面度'
        if len(g)==4 and not H and not V:
            # Circular run-out: one long diagonal stem terminating at a triangular arrowhead.
            seg=sorted(g,key=lambda q:math.dist(q[:2],q[2:]),reverse=True);a=seg[0];tail=seg[1:]
            if (a[2]-a[0])*(a[3]-a[1])>=0:return None
            if math.dist(a[:2],a[2:])<.8*s:return None
            pts=np.asarray(tail).reshape(-1,2)
            if all(sum(np.linalg.norm(pts-p,axis=1)<.06*s)==2 for p in pts) and min(np.linalg.norm(np.asarray([(q[:2]+q[2:])/2 for q in tail])-a[:2],axis=1).min(),np.linalg.norm(np.asarray([(q[:2]+q[2:])/2 for q in tail])-a[2:],axis=1).min())<.09*s:return '圆跳动'
        return None

    def digits(g,h):
        chars=[]
        for p in vw.groups(g,.025*h):
            b=vw.bounds(p);w,hh=b[2]-b[0],b[3]-b[1]
            if .27*h<=hh<=.84*h:
                q=vw.classify(p) or narrow_digit(p,vw)
                if not q:return None
                chars.append(q[0])
            elif w<.15*h and hh<.15*h and len(p)<=6:chars.append('.')
            else:return None
        t=''.join(chars)
        return t if re.fullmatch(r'\d+(?:\.\d+)?',t) else None

    def datum(g,h):
        if len(g)==0:return None
        gs=vw.groups(g,.025*h);chars=[]
        for p in gs:
            b=vw.bounds(p);w,hh=b[2]-b[0],b[3]-b[1]
            if len(p)==1 and hh<.06*h and .12*h<w<.6*h:chars.append('-');continue
            # Y: two upper arms meet at a junction with one vertical stem.
            if len(p)==3 and .27*h< hh < .85*h:
                vv=[a for a in p if abs(a[2]-a[0])<.045*h and abs(a[3]-a[1])>.15*h]
                if len(vv)==1:
                    a=vv[0];j=np.array(a[:2] if a[1]<a[3] else a[2:]);arms=[q for q in p if q!=a]
                    if all(min(np.linalg.norm(np.asarray(q[:2])-j),np.linalg.norm(np.asarray(q[2:])-j))<.06*h for q in arms):
                        tips=[np.array(q[:2] if q[1]<q[3] else q[2:]) for q in arms]
                        if all(t[1]<j[1]-.12*h for t in tips) and (tips[0][0]-j[0])*(tips[1][0]-j[0])<0:chars.append('Y');continue
            return None
        t=''.join(chars);return t if t in ('Y','Y-Y') else None

    def read_frames(ss):
        if not len(ss):return []
        dx=ss[:,2]-ss[:,0];dy=ss[:,3]-ss[:,1]
        V=ss[(abs(dx)<.045)&(abs(dy)>=4)&(abs(dy)<=24)]
        H=ss[(abs(dy)<.045)&(abs(dx)>2)]
        results=[]
        for a in V:
            x=(a[0]+a[2])/2;y,Y=sorted((a[1],a[3]));h=Y-y;t=max(.065,.018*h)
            cols=sorted(set(round((q[0]+q[2])/2,3) for q in V if abs(min(q[1],q[3])-y)<t and abs(max(q[1],q[3])-Y)<t and x-t<q[0]<x+7*h))
            if len(cols)<3:continue
            cols=[c for c in cols if c>=x-t];cols=[c for i,c in enumerate(cols) if not i or c-cols[i-1]>t]
            if len(cols)<3:continue
            def cover(l,r,z):
                ranges=sorted((min(q[0],q[2]),max(q[0],q[2])) for q in H if abs(q[1]-z)<t and max(q[0],q[2])>=l-t and min(q[0],q[2])<=r+t)
                end=l
                for A,B in ranges:
                    if A>end+t:break
                    end=max(end,B)
                return end>=r-t
            c=cols[:3];w1=c[1]-c[0];w2=c[2]-c[1]
            if not (.55*h<w1<2.1*h and .55*h<w2<2.8*h and cover(c[0],c[2],y) and cover(c[0],c[2],Y)):continue
            def interior(l,r):return vw.local(ss,(l+t,y+t,r-t,Y-t))
            sym=vw.local(ss,(c[0]-t,y+t,c[1]+t,Y-t));typ=shape(sym)
            if not typ:continue
            val=digits(interior(c[1],c[2]),h)
            if not val or float(val)<=0:continue
            ds=None;end=c[2]
            if typ!='平面度':
                if len(cols)<4 or not (.55*h<cols[3]-c[2]<2.8*h and cover(c[2],cols[3],y) and cover(c[2],cols[3],Y)):continue
                ds=datum(interior(c[2],cols[3]),h)
                if not ds:continue
                end=cols[3]
            b=[x,y,end,Y]
            if any(vw.ov(b,r['bbox'])>.85 for r in results):continue
            results.append({'bbox':b,'type':typ,'value':val,'datum':ds,'value_bbox':[c[1],y,c[2],Y]})
        return results

    def refine(data,image,root,regions,source):
        if not source or Path(source).suffix.lower()!='.pdf':return []
        if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r.get('bbox_scope')=='unresolved_original_number' for r in data['items']):return []
        rows=read_sources(root,data['image_size_px']);zone=worksheet_zone(rows)
        if not zone:return []
        import fitz
        with fitz.open(str(source)) as doc:
            meta=json.loads((Path(root)/'pdf'/'text_layer.json').read_text(encoding='utf-8-sig'));p=doc[int(meta.get('page_number',1))-1];sx=data['image_size_px'][0]/p.rect.width;sy=data['image_size_px'][1]/p.rect.height
            if p.rotation or abs(sx/sy-1)>.012:return []
            ss=vw.extract(p,[zone[0]/sx,zone[1]/sy,zone[2]/sx,zone[3]/sy]);frames=read_frames(ss)
        changes=[]
        for i,f in enumerate(frames):
            b=[f['bbox'][0]*sx,f['bbox'][1]*sy,f['bbox'][2]*sx,f['bbox'][3]*sy];val=f['value'];typ=f['type'];ds=f['datum']
            if in_table({'bbox_px':b,'text':val},regions):continue
            # Replace only numeric fragments contained in this closed frame. This includes
            # OCR misreads of the actual symbol, but not nearby independent dimensions.
            old=[r for r in data['items'] if bbox(r) and ov(b,bbox(r))>.75 and (bbox(r)[2]-bbox(r)[0])<1.3*(b[2]-b[0]) and (bbox(r)[3]-bbox(r)[1])<1.3*(b[3]-b[1])]
            if any(r.get('source_number') is not None or r.get('inspection_confirmed') or r['parsed'].get('type') not in ('长度','距离','高度','宽度','待确认',typ) for r in old):continue
            if any(r['parsed'].get('type')==typ and str(r['parsed'].get('value'))==val for r in old):continue
            desc=('图示表面' if typ in ('平面度','垂直度') else '图示被测要素')+(f'相对于公共基准{ds}的' if ds and '-' in ds else f'相对于基准{ds}的' if ds else '的')+f'{typ}公差为{val} mm。'
            # Geometry proves frame syntax, but leader target and units remain provisional.
            p=dict(type=typ,value=val,unit='mm',quantity=1,upper_deviation=None,lower_deviation=None,reference=False,basic=False,fit=None,limit_mode=None,upper_limit=None,lower_limit=None,datums=[ds] if ds else [],modifiers=[],status='parsed',context='dimension',description=desc,display_value=None)
            r=dict(id=f'C1223-frame-{i}',number=None,source_number=None,suggested_new_number=None,evidence={'vector_frame':f},original_parsed={},review_suggestion=None,errors=[],reasons=[],preview_warnings=['矢量公差框及符号恢复；需核对引线对象及单位'],parsed=p,bbox_px=b,bbox_scope='whole_frame',raw_texts=[typ,val]+([ds] if ds else []),status='review',inspection_role='candidate',inspection_confirmed=False,draw_new=False,needs_human_review=True,preview_rule_status='review',review_state='局部证据恢复待复核',description=desc)
            for o in old:data['items'].remove(o)
            data['items'].append(r);changes.append({'type':typ,'value':val,'datum':ds,'replaced':[o['id'] for o in old]})
        return changes
    return _MergedNamespace(**locals())


# ===== 原 local_dims.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_local_dims():
    """Supplement worksheet PDF dimensions with independently observed vector glyphs."""
    import math,re,hashlib
    from pathlib import Path
    import numpy as np
    va = _section_vector_axis()
    groups = _section_vector_weld().groups; bounds = _section_vector_weld().bounds

    NUM=r'\d+(?:\.\d+)?'

    def transform(angle):
        t=math.radians(angle)
        return np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])

    def tokens(arr,h,base):
        a=arr.reshape(-1,2,2);lo=a.min(axis=1);hi=a.max(axis=1)
        z=(lo[:,1]>=base-1.12*h)&(hi[:,1]<=base+.14*h)&(hi[:,0]-lo[:,0]<1.4*h)&(hi[:,1]-lo[:,1]<1.2*h)
        if not np.any(z):return []
        out=[]
        for g in groups(a[z].reshape(-1,4),.035*h):
            b=bounds(g);q=va.classify_mark(g,h,base)
            # Plus signs in stacked deviations sit at the small digit midline.
            seg=np.asarray(g);dx=seg[:,2]-seg[:,0];dy=seg[:,3]-seg[:,1]
            cross=any(abs((u[0]+u[2]-v[0]-v[2])/2)<.08*h and abs((u[1]+u[3]-v[1]-v[3])/2)<.08*h
                      for u in seg[(abs(dy)<.035*h)&(abs(dx)>.25*h)]
                      for v in seg[(abs(dx)<.035*h)&(abs(dy)>.25*h)])
            _plusminus = _section_vector_check()._plusminus
            if _plusminus(g,h):out.append(('±',b))
            elif cross and b[2]-b[0]<.75*h and b[3]-b[1]<.75*h:out.append(('+',b))
            elif q:out.append((q[0],b))
            elif b[2]-b[0]>.13*h or b[3]-b[1]>.17*h:out.append(('?',b))
        return out

    def runs(ts,h):
        out=[]
        for c,b in ts:
            if not out or b[0]-out[-1][-1][1][2]>.76*h:out.append([])
            out[-1].append((c,b))
        return out

    def bb(ts):
        return [min(b[0] for _,b in ts),min(b[1] for _,b in ts),max(b[2] for _,b in ts),max(b[3] for _,b in ts)]

    def world(b,M):
        x,y,X,Y=b
        v=np.array([[x,y],[x,Y],[X,y],[X,Y]])@M.T
        return [*v.min(axis=0).tolist(),*v.max(axis=0).tolist()]

    def scan(page,zone):
        raw=va.extract(page,zone)
        if len(raw)<20:return []
        seg,ar=va.arrow_paths(page,zone)
        if not ar:return []
        out=[]
        # Text direction is estimated from actual dimension arrow directions.
        angles={0,90,-90}
        for _,d,_ in ar:
            a=math.degrees(math.atan2(d[1],d[0]))
            for v in (a,a+180):
                v=(v+180)%360-180
                if 2<=abs(v)<=88:angles.add(round(v/5)*5)
        for angle in sorted(angles):
            M=transform(angle);arr=(raw.reshape(-1,2,2)@M).reshape(-1,4)
            seeds=[]
            for g in va.comps(arr,.018):
                b=bounds(g);w,h=b[2]-b[0],b[3]-b[1]
                if .8<h<10 and .10*h<w<1.05*h and len(g)>=2:
                    q=va.glyph(g)
                    if q and q[0].isdigit():seeds.append((h,b[3]))
            bases=[]
            for h,b in sorted(seeds,key=lambda t:-t[0]):
                if not any(abs(h-q)<.075*h and abs(b-y)<.08*h for q,y in bases):bases.append((h,b))
            for h,base in bases:
                ts=tokens(arr,h,base)
                for run in runs(ts,h):
                    s=''.join(c for c,_ in run)
                    # A stacked tolerance can share the nominal baseline. Split
                    # the nominal at the first smaller glyph, retaining its bounds.
                    main=[]
                    for c,b in run:
                        hh=b[3]-b[1]
                        if c in '0123456789' and hh<.88*h:break
                        if main and (c=='?' or c in '+-') and hh<.75*h:break
                        if c=='?' and main:break
                        main.append((c,b))
                    s=''.join(c for c,_ in main)
                    m=re.fullmatch(r'(Ø)?('+NUM+r')(?:°|±('+NUM+r')|-('+NUM+r'))?',s)
                    if not m:continue
                    full=''.join(c for c,_ in run)
                    symtol=None
                    sm=re.fullmatch(r'(Ø)?('+NUM+r')(°)?±('+NUM+r')(°)?',full)
                    if sm and bool(sm[3])==bool(sm[5]):
                        s=(sm[1] or '')+sm[2]+(sm[3] or '')
                        main=run; symtol=sm[4]
                        m=re.fullmatch(r'(Ø)?('+NUM+r')(°)?(?:±('+NUM+r')|-('+NUM+r'))?',s)
                    elif re.fullmatch(r'(?:Ø)?'+NUM+r'-'+NUM,full):
                        s=full;main=run;m=re.fullmatch(r'(Ø)?('+NUM+r')(°)?(?:±('+NUM+r')|-('+NUM+r'))?',s)
                    elif any(c in '±' or c in '0123456789' for c,_ in run[len(main):]):
                        # A partial read of a longer annotation is not a dimension.
                        if len(run)>len(main):continue
                    b=bb(main);upper=lower=None
                    if not m[3] and not m[4] and not s.endswith('°'):
                        X=b[2]
                        small=[]
                        aa=arr.reshape(-1,2,2)
                        lo=aa.min(axis=1);hi=aa.max(axis=1)
                        keep=(lo[:,0]>=X-.12*h)&(hi[:,0]<=X+3*h)&(lo[:,1]>=base-2.3*h)&(hi[:,1]<=base+.25*h)
                        local=aa[keep].reshape(-1,4)
                        # Stacked deviations commonly align the lower baseline
                        # with the nominal and place the upper one 1.5 small
                        # glyph heights above it.
                        for hh in (.70*h,.69*h,.68*h,.72*h):
                            for bs in (base+.02*h,base-1.47*hh,base-1.48*hh,base-1.50*hh):
                                for rr in runs([(c,b) for c,b in tokens(local,hh,bs) if X-.12*h<=b[0]<=X+3*h],hh):
                                    text=''.join(c for c,_ in rr);rb=bb(rr)
                                    if re.fullmatch(r'[+-]'+NUM+r'|0(?:\.0+)?',text) and -.12*h<rb[0]-X<.80*h:
                                        small.append((text,rb,bs))
                        pairs=[]
                        for u in small:
                            for l in small:
                                if .45*h<l[2]-u[2]<1.15*h and abs(l[2]-base)<.18*h and abs(u[1][0]-l[1][0])<.22*h:
                                    if not any(u[0]==a[0] and l[0]==b[0] for a,b in pairs):pairs.append((u,l))
                        if len(pairs)==1:
                            u,l=pairs[0];upper,lower=u[0],l[0];b=bb(main+[('',u[1]),('',l[1])])
                        elif len(pairs)>1:continue
                    wb=world(b,M)
                    # A label must lie beside a real opposing arrow pair, aligned
                    # with its direction. Permit outward arrows for short dimensions.
                    x0,y0,x1,y1=wb;cx,cy=(x0+x1)/2,(y0+y1)/2
                    direction=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))])
                    normal=np.array([-direction[1],direction[0]])
                    evidence=[]
                    for i,(x,d,H) in enumerate(ar):
                        if abs(np.dot(d,direction))<.985:continue
                        for y,e,K in ar[i+1:]:
                            if np.dot(d,e)>-.985 or not .70<H/K<1.43:continue
                            delta=y-x;dist=np.linalg.norm(delta)
                            if not 1.0<dist<450 or abs(np.dot(delta,normal))>.25*min(H,K):continue
                            pos=np.dot(np.array([cx,cy])-x,direction)
                            end=np.dot(delta,direction);off=abs(np.dot(np.array([cx,cy])-x,normal))
                            if min(0,end)-7*h<=pos<=max(0,end)+7*h and .12*h<off<2.6*h:
                                evidence.append([x.tolist(),y.tolist()])
                    if not evidence:continue
                    if any(o['text']==s and np.linalg.norm(np.array(o['bbox'])-wb)<h*.65 for o in out):continue
                    out.append(dict(text=s,bbox=wb,upper=upper,lower=lower,symtol=symtol,arrows=evidence[0],angle=angle))
        return out
    return _MergedNamespace(**locals())


# ===== 原 axis_finish.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_axis_finish():
    """C12.31: independent vector stroke verification of paired-arrow dimensions.
No drawing names, expected answers, fixed positions or reference tables are used.
"""
    import copy,math,re,json
    from pathlib import Path
    from decimal import Decimal
    from collections import Counter
    import numpy as np
    from numbering import _section_numbered_finish; box = _section_numbered_finish().box; overlap = _section_numbered_finish().overlap; center = _section_numbered_finish().center; parsed = _section_numbered_finish().parsed; update = _section_numbered_finish().update; compact = _section_numbered_finish().compact; raw_rows = _section_numbered_finish().raw_rows; get = _section_numbered_finish().get; dec = _section_numbered_finish().dec
    from recover import _section_full_refine; protected_page = _section_full_refine().protected_page
    from validate import _section_finish_review; protected = _section_finish_review().protected; tolerance = _section_finish_review().tolerance
    from region_classifier import _section_table_regions; find_tables = _section_table_regions().find_tables
    from region_classifier import _section_output_scope; table_hit = _section_output_scope().table_hit
    from recover import _section_industrial; read_sources = _section_industrial().read_sources; worksheet_zone = _section_industrial().worksheet_zone
    read = _section_vector_axis().read
    VERSION='C12.31'
    N=r'\d+(?:\.\d+)?'

    def parse(r):
        t=r['text'];ref=t.startswith('(') and t.endswith(')');t=t[1:-1] if ref else t
        if re.fullmatch(r'[LM]\d?',t):return parsed('长度',t,unit=None,reference=ref,display_value=('('+t+')' if ref else t))
        m=re.fullmatch(r'(Ø)?('+N+r')(°)?(?:±('+N+r')(°)?|(?:-('+N+r')))?',t)
        if not m:return None
        dia,val,angle,tol,ta,ran=m.groups();typ='直径' if dia else '角度' if angle else '距离';unit='°' if angle else 'mm'
        if dia and angle or ran and (dia or angle):return None
        p=parsed(typ,val,unit=unit,reference=ref,display_value=None)
        if ran:
            if Decimal(val)>=Decimal(ran):return None
            p.update(value=val+'–'+ran,lower_limit=val,upper_limit=ran,limit_mode='range')
        if tol:
            if bool(ta) and not angle:return None
            p.update(upper_deviation='+'+tol,lower_deviation='-'+tol,upper_limit=str(Decimal(val)+Decimal(tol)),lower_limit=str(Decimal(val)-Decimal(tol)))
        if r.get('upper') is not None and r.get('lower') is not None:
            if tol or ran:return None
            a,b=dec(r['upper']),dec(r['lower']);v=dec(val)
            if a is None or b is None or a<b:return None
            p.update(upper_deviation=r['upper'],lower_deviation=r['lower'],upper_limit=str(v+a),lower_limit=str(v+b))
        if ref:p['display_value']='('+str(p['value'])+')'
        elif dia:p['display_value']='Ø'+str(p['value'])
        return p

    def sem(p,direction,raw):
        val=str(p['value']);typ=p['type'];unit=p['unit'];reference=p.get('reference');head='图中斜向的' if direction=='斜向' else '图中'+direction+'方向的'
        if unit is None:return head+'尺寸以变量'+val+'表示，图中未给出具体数值。'
        if typ=='直径':return '所指圆形轮廓的直径为'+val+' mm'+tolerance(p,' mm')+'。'
        if typ=='角度':return '图中所标注的角度为'+val+'°'+tolerance(p,'°')+'。'
        # Explicit technical wording, with exact range and unique meaning; a table
        # note can explain a drawing callout but cannot itself generate a row.
        if p.get('limit_mode')=='range':
            a,b=val.split('–');expr=re.escape(a)+r'\s*[-～~—至]+\s*'+re.escape(b)+r'(?![\d.])'
            kinds=set()
            for l in raw:
                s=str(l.get('text',''));m=re.search(r'(焊缝宽度|焊缝长度|焊脚尺寸|间隙)\s*[:：为]?\s*'+expr,s)
                if m:kinds.add(m[1])
            if len(kinds)==1:
                typ=next(iter(kinds));p['type']=typ;return '图中标注的'+typ+'为'+a+'～'+b+' mm。'
        return head+('参考距离' if reference else '距离')+'为'+val.replace('–','～')+' mm'+tolerance(p,' mm')+'。'

    def apply(data,image,root,source=None):
        root=Path(root);out={'version':VERSION,'added':[],'verified':[],'rejected':[],'protected_page':False};data['c1231_axis']=out
        if protected_page(data):out['protected_page']=True;return out
        if not source or Path(source).suffix.lower()!='.pdf' or any(r.get('source_number') is not None for r in data['items']):return out
        size=data.get('image_size_px');meta=root/'pdf'/'text_layer.json'
        if not size or list(image.size)!=size or not meta.is_file():return out
        zone=worksheet_zone(read_sources(root,size))
        if not zone:return out
        import fitz
        with fitz.open(source) as doc:
            pg=doc[int(get(meta).get('page_number',1))-1];sx,sy=size[0]/pg.rect.width,size[1]/pg.rect.height
            if pg.rotation or abs(sx/sy-1)>.015:return out
            reads=read(pg,[zone[0]/sx,zone[1]/sy,zone[2]/sx,zone[3]/sy]);scale=np.array([sx,sy,sx,sy])
        if not reads:return out
        raw=raw_rows(root,size);regions=find_tables(image,raw);candidates=[]
        for r in reads:
            b=(np.asarray(r['projected_bbox'])*scale).tolist();p=parse(r)
            if not p or table_hit(b,regions):continue
            u=r['pair']['u'];direction='水平' if abs(u[0])>.98 else '竖直' if abs(u[1])>.98 else '斜向'
            c={'text':r['text'],'bbox':b,'p':p,'direction':direction,'glyphs':r['glyphs'],'arrow_tips':[(r['pair']['o']*scale[:2]).tolist(),((r['pair']['o']+r['pair']['D']*u)*scale[:2]).tolist()]}
            if any(x['text']==c['text'] and x['p'].get('upper_deviation')==p.get('upper_deviation') and x['p'].get('lower_deviation')==p.get('lower_deviation') and overlap(x['bbox'],b)>.65 for x in candidates):continue
            candidates.append(c)
        # Existing items and independently recovered conflicting reads are blockers,
        # even when a shorter stroke read looks confident. Never replace an old row.
        for c in candidates:
            p,b=c['p'],c['bbox'];matches=[r for r in data['items'] if box(r) and overlap(b,box(r))>.36]
            if matches:
                good=next((r for r in matches if str(r['parsed'].get('value')).replace('–','-')==str(p['value']).replace('–','-') and all(r['parsed'].get(k)==p.get(k) for k in ('upper_deviation','lower_deviation'))),None)
                if good:out['verified'].append({'id':good['id'],'text':c['text'],'bbox':b})
                else:out['rejected'].append({'text':c['text'],'bbox':b,'reason':'与已有完整标注重叠，不覆盖','existing':[r['id'] for r in matches]})
                continue
            if any(o is not c and overlap(o['bbox'],b)>.55 and (o['text']!=c['text'] or o['p'].get('upper_deviation')!=p.get('upper_deviation') or o['p'].get('lower_deviation')!=p.get('lower_deviation')) for o in candidates):
                out['rejected'].append({'text':c['text'],'bbox':b,'reason':'矢量读数冲突'});continue
            # A longer OCR token overlapping the candidate can indicate a clipped
            # leading digit, diameter prefix, or unparsed compound. Reject such fragments.
            text=compact(c['text']).replace('–','-');blocked=False
            for l in raw:
                bb=box(l);s=compact(str(l.get('text',''))).replace('Φ','Ø').replace('–','-')
                if not bb or overlap(b,bb)<.70 or float(l.get('confidence') or (1 if l.get('origin')=='pdf' else 0))<.85:continue
                if len(s)>len(text) and re.fullmatch(r'[ØR]?[0-9.±+°\-]+',s) and (s.endswith(text) or s.startswith(text)):
                    blocked=True;break
            if blocked:
                out['rejected'].append({'text':c['text'],'bbox':b,'reason':'邻近更长完整OCR读数，防止截断'});continue
            desc=sem(p,c['direction'],raw);detail={k:c[k] for k in ('glyphs','arrow_tips','direction')}
            row=update(None,None,dict(p=p,b=b,raw=[c['text']],reason='原始PDF矢量笔画＋完整尺寸线＋两端成对箭头',detail=detail))
            row['id']='C1231-V-'+str(round(b[0]))+'-'+str(round(b[1]));row['bbox_scope']='whole_annotation';row['description']=row['parsed']['description']=desc
            data['items'].append(row);out['added'].append({'id':row['id'],'text':c['text'],'value':p['value'],'description':desc,'bbox':b,'glyphs':c['glyphs']})
        rows=data['items'];d=data.setdefault('counts',{});d.update(total=len(rows),reference=sum(r.get('inspection_role')=='reference' for r in rows),source_numbers=sum(r.get('source_number') is not None for r in rows));d.update(Counter(r.get('review_state','未复核') for r in rows))
        return out
    return _MergedNamespace(**locals())


# ===== 原 angle_finish.py：功能分区 =====
@_merged_cache(maxsize=1)
def _section_angle_finish():
    """C12.33: recover an already-associated angle from independent vector/OCR evidence.
No reference answers, document names, fixed nominal values or coordinates.
"""
    import copy,re,math
    from pathlib import Path
    from numbering import _section_numbered_finish; box = _section_numbered_finish().box; overlap = _section_numbered_finish().overlap; dec = _section_numbered_finish().dec; raw_rows = _section_numbered_finish().raw_rows; get = _section_numbered_finish().get; compact = _section_numbered_finish().compact
    from validate import _section_finish_review; protected = _section_finish_review().protected; get_view = _section_finish_review().get_view; view_labels = _section_finish_review().view_labels; tolerance = _section_finish_review().tolerance
    VERSION='C12.33'
    NUM=r'\d+(?:\.\d+)?'

    def apply(data,root,source):
        root=Path(root); report={'version':VERSION,'changed':[],'wording':[]};data['c1233_angles']=report
        rows=data.get('items',[]);size=data.get('image_size_px')
        if not size or not source or Path(source).suffix.lower()!='.pdf':return report
        pending=[r for r in rows if not protected(r) and r.get('source_number') is not None and box(r) and r.get('parsed',{}).get('type')=='待确认' and r.get('parsed',{}).get('value') is None]
        if not pending:return report
        meta=root/'pdf'/'text_layer.json'
        if not meta.is_file():return report
        raw=raw_rows(root,size); labels=view_labels(raw); proposals=[]
        for r in pending:
            b=box(r); pp=[l for l in raw if l.get('origin')=='pdf' and box(l) and overlap(b,box(l))>.85 and re.fullmatch(NUM,compact(l.get('text','')))]; oo=[l for l in raw if l.get('origin')=='ocr' and box(l) and overlap(b,box(l))>.85 and float(l.get('confidence') or 0)>=.70 and re.fullmatch(NUM+'°',compact(l.get('text','')))];
            nums={dec(compact(l['text'])) for l in pp}; angles={dec(compact(l['text'])[:-1]) for l in oo}
            if len(nums)!=1 or len(angles)!=1 or nums!=angles or None in nums:continue
            if any(q is not r and box(q) and overlap(box(q),b)>.50 for q in rows):continue
            # A frame can contain numbers and circular modifier glyphs. Never take its fields as an angle.
            geo=next(iter(root.glob('geometry/*/geometry_result.json')),None)
            if geo and any(box(f) and overlap(b,box(f))>.6 for f in get(geo).get('frames',[])):continue
            proposals.append((r,pp[0],oo[0]))
        if not proposals:return report
        import fitz
        collect = _section_vector_numbered().collect
        with fitz.open(source) as doc:
            pg=doc[int(get(meta).get('page_number',1))-1];sx,sy=size[0]/pg.rect.width,size[1]/pg.rect.height
            if pg.rotation or abs(sx/sy-1)>.015:return report
            markers,cands,_=collect(pg)
        for r,pdf,ocr in proposals:
            b=box(r); value=compact(pdf['text']);hits=[]
            for c in cands:
                p=c['parsed']; bb=[c['b'][0]*sx,c['b'][1]*sy,c['b'][2]*sx,c['b'][3]*sy]
                if p.get('type')=='角度' and dec(p.get('value'))==dec(value) and overlap(b,bb)>.80 and '角度上标小圆' in c.get('evidence',[]):hits.append((c,bb))
            if len(hits)!=1:continue
            c,bb=hits[0]
            # Preserve original association and review state. Do not clear a conflict or add a new number.
            old=r['parsed'];p=copy.deepcopy(old);vp=c['parsed'];p.update(type='角度',value=value,unit='°',display_value=value+'°',status='review')
            for k in ('upper_deviation','lower_deviation','upper_limit','lower_limit','limit_mode','reference','basic'):
                if vp.get(k) is not None:p[k]=vp[k]
            view=get_view(b,labels,size) or '图中';verb={'max':'不得大于','min':'不得小于'}.get(p.get('limit_mode'),'为');ref='参考' if p.get('reference') else '';basic='理论正确' if p.get('basic') else ''
            desc=view+ref+basic+'角度'+verb+value+'°'+tolerance(p,'°')+'。'
            p['description']=desc;r['c1233_before']=copy.deepcopy(old);r['parsed']=p;r['description']=desc
            r.setdefault('evidence',{})['c1233_angle']={'pdf':pdf['text'],'ocr':ocr['text'],'ocr_confidence':ocr['confidence'],'vector_evidence':c['evidence'],'vector_bbox_px':bb};r['needs_human_review']=True;r['preview_rule_status']='review';r['review_state']='未复核'
            report['changed'].append({'id':r['id'],'number':r['source_number'],'value':value,'description':desc})
        return report
    return _MergedNamespace(**locals())


def worksheet_vector_finish(data, lines, source, page=1):
    """Recover compact angular and weld annotations using local PDF strokes.
    Process only the drawing cell of an identified worksheet; never use answer
    files, source names, or fixed page coordinates.
    """
    import re, math, copy
    from pathlib import Path
    import fitz
    rows=data['items']; log=[]
    # Never insert proposed numbers into an unresolved original-number route.
    if any(r.get('source_number') is not None or r.get('bbox_scope')=='unresolved_original_number' for r in rows):return log
    if not source or Path(source).suffix.lower()!='.pdf':return log
    obs=[(str(l.get('text','')),l.get('bbox_px')) for l in lines if l.get('bbox_px')]
    def anchor(s):return [q for t,q in obs if s in t]
    top,foot,side=anchor('总时间'),anchor('主要组成件'),anchor('本工作单元表还适')
    if not (anchor('工作单元表') and top and foot and side):return log
    zone=[0,max(q[3] for q in top),min(q[0] for q in side),min(q[1] for q in foot)]
    if zone[3]<=zone[1]:return log
    notes='\n'.join(t for t,q in obs if q[1]<zone[1] or q[1]>zone[3])
    notes=notes.replace(' ','').replace('º','°').replace('−','-')
    angular=set(re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)°±(\d+(?:\.\d+)?)°',notes))
    weld=bool('环焊' in notes and re.search(r'余高[:：]',notes))
    symbol_only=bool('焊缝' in notes and ('点固' in notes or '焊点' in notes))
    if not angular and not weld and not symbol_only:return log
    vw=_section_vector_weld();va=_section_vector_axis();ld=_section_local_dims()
    narrow=_section_weld_read().narrow_digit
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.015:return log
        raw=va.extract(pg,[zone[0]/sx,zone[1]/sy,zone[2]/sx,zone[3]/sy])
        _,ar=arrow_paths(pg,[zone[0]/sx,zone[1]/sy,zone[2]/sx,zone[3]/sy])
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(.001,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def add(b,typ,v,desc,reason,**kw):
        q=[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]
        if any(r.get('bbox_px') and ov(q,r['bbox_px'])>.32 for r in rows):return
        p=dict(type=typ,value=v,display_value=None,quantity=1,unit='°' if typ=='角度' else 'mm',
               context='dimension',status='review',reference=False,basic=False,fit=None,feature=None,datums=[],modifiers=[],
               through=False,limit_mode=None,upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None,
               description=desc);p.update(kw)
        ident='WV-'+str(round(q[0]))+'-'+str(round(q[1]))
        r=dict(id=ident,parsed=p,original_parsed=copy.deepcopy(p),number=None,source_number=None,suggested_new_number=None,
               bbox_px=q,bbox_scope='whole_annotation',raw_texts=[v],description=desc,evidence={'worksheet_vector':reason},
               status='review',inspection_role='candidate',inspection_confirmed=False,needs_human_review=True,
               preview_rule_status='review',review_state='未复核',preview_warnings=[reason],errors=[],reasons=[reason],draw_new=False,
               review_suggestion=None)
        rows.append(r);log.append([ident,typ,v,reason])
    def ring(g):
        b=vw.bounds(g);w,h=b[2]-b[0],b[3]-b[1]
        if len(g)<6 or h<=0 or not .78<w/h<1.28:return False
        pts=np.array(g).reshape(-1,2);c=np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
        rr=np.linalg.norm(pts-c,axis=1)
        return np.std(rr)/max(.01,np.mean(rr))<.15
    def local(a,b):return vw.local(a,b)
    def union(*bs):return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
    if symbol_only:
        # Three-sided fillet weld: a three-stroke open rectangle immediately
        # preceding a triangular fillet symbol on the same leader baseline.
        for tri in vw.triangles(raw):
            x,y,X,Y=tri['triangle'];h=Y-y;L,_,R,_=tri['baseline']
            if not 2*h<x-L<4*h:continue
            a=local(raw,[L-.1*h,y-.5*h,x-.1*h,Y+.15*h])
            for g in va.comps(a,.025):
                if len(g)!=3:continue
                b=vw.bounds(g);w,hh=b[2]-b[0],b[3]-b[1]
                if not .8*h<hh<1.5*h or not .8*h<w<1.6*h or abs(b[3]-Y)>.15*h or not .5*h<x-b[2]<1.5*h:continue
                dx=np.abs(np.array(g)[:,2]-np.array(g)[:,0]);dy=np.abs(np.array(g)[:,3]-np.array(g)[:,1])
                if sum((dx<.04*h)&(dy>.8*hh))!=1 or sum((dy<.04*h)&(dx>.8*w))!=2:continue
                # The remaining space must contain no readable size glyph.
                if vw.read_digits(raw,x,y,Y) or vw.read_digits(raw,X,y,Y,side='right'):continue
                add(union(b,tri['triangle']),'焊接符号','三面角焊缝','局部放大图中箭头所指部位采用三面角焊缝，未标注焊脚尺寸。','同一焊接引线上三面符号与角焊三角形联合验证',quantity=None,unit=None,feature='三面角焊缝')
                break
    if not angular and not weld:
        data.setdefault('counts',{})['total']=len(rows)
        return log
    for angle in (0,90,-90):
        M=ld.transform(angle);arr=(raw.reshape(-1,2,2)@M).reshape(-1,4)
        comps=va.comps(arr,.018);glyphs=[];circles=[]
        for g in comps:
            b=vw.bounds(g);w,h=b[2]-b[0],b[3]-b[1]
            if .45<h<20 and ring(g):circles.append(b)
            if not .85<h<9 or not .10*h<w<.80*h or len(g)<2:continue
            q=va.glyph(g) or narrow(g,vw)
            if q and q[0].isdigit():glyphs.append((b,q[0]))
        def world(b):return ld.world(b,M)
        def symbols(box,h):
            a=local(arr,box)
            dx=a[:,2]-a[:,0];dy=a[:,3]-a[:,1]
            hs=[q for q in a[(abs(dy)<.07*h)&(abs(dx)>.16*h)&(abs(dx)<.8*h)]]
            vs=[q for q in a[(abs(dx)<.07*h)&(abs(dy)>.15*h)&(abs(dy)<.8*h)]]
            return hs,vs
        def cross(hs,vs,h):
            return any(np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)<.13*h for a in hs for b in vs)
        # Two degree circles and the three strokes of ±, plus a local match
        # to an independently printed process dimension.
        for b,v in glyphs:
            h=b[3]-b[1];x,y,X,Y=b
            deg=[c for c in circles if .18*h<c[3]-c[1]<.5*h and 0<c[0]-X<.7*h and abs(c[1]-y)<.22*h]
            for c in deg:
                for t,tol in glyphs:
                    if (v,tol) not in angular or not .7*h<t[0]-c[2]<2*h or abs(t[3]-Y)>.2*h or abs((t[3]-t[1])/h-1)>.15:continue
                    dc=[k for k in circles if .18*h<k[3]-k[1]<.5*h and 0<k[0]-t[2]<.7*h and abs(k[1]-t[1])<.22*h]
                    hs,vs=symbols([c[2],y-.12*h,t[0],Y+.13*h],h)
                    if len(dc)!=1 or len(hs)<2 or not cross(hs,vs,h):continue
                    q=world(union(b,c,t,dc[0]))
                    # Avoid duplicates with slightly shifted OCR boxes.
                    if any(r['parsed'].get('type')=='角度' and str(r['parsed'].get('value'))==v and r.get('bbox_px') and math.dist([(q[0]+q[2])*sx/2,(q[1]+q[3])*sy/2],[(r['bbox_px'][0]+r['bbox_px'][2])/2,(r['bbox_px'][1]+r['bbox_px'][3])/2])<3*h*sx for r in rows):continue
                    # Angular dimension requires arrows near its glyph, not another table text.
                    cx,cy=(q[0]+q[2])/2,(q[1]+q[3])/2
                    if not any(np.linalg.norm(a-np.array([cx,cy]))<8*h for a,_,_ in ar):continue
                    near=[]
                    for t_,q_ in obs:
                        label=t_.replace(' ','')
                        if abs(q_[0]/sx-cx)>=60 or abs(q_[1]/sy-cy)>=50:continue
                        # Stroke-font F can be read as 干 by OCR. Only restore F
                        # when its full left stem and two right-facing bars exist.
                        if label=='干向':
                            a=local(raw,[q_[0]/sx-.6,q_[1]/sy-.6,q_[2]/sx,q_[3]/sy+.6])
                            for line in a:
                                x0,y0,x1,y1=line;hh=abs(y1-y0);yy=min(y0,y1);xx=(x0+x1)/2
                                if hh<1.7 or abs(x1-x0)>.04*hh:continue
                                bars=[e for e in a if abs(e[1]-e[3])<.05*hh and abs(min(e[0],e[2])-xx)<.08*hh and .3*hh<abs(e[2]-e[0])<.7*hh]
                                if any(abs(e[1]-yy)<.08*hh for e in bars) and any(.3*hh<e[1]-yy<.6*hh for e in bars):
                                    label='F向';break
                        if re.fullmatch('[A-Z]向',label):near.append((label,q_))
                    view=min(near,key=lambda a:math.dist([a[1][0]/sx,a[1][1]/sy],[cx,cy]))[0]+'视图中' if near else '图中'
                    subject='右侧支架' if near and cx>min(a[1][0]/sx for a in near) and '支架' in notes else '标注的'
                    add(q,'角度',v,view+f'{subject}安装倾角为{v}°，公差为±{tol}°。','原图数字、两个度符号及±笔画与工艺尺寸互证',upper_deviation='+'+tol+'°',lower_deviation='-'+tol+'°',display_value=v+'°')
        if not weld:continue
        # Stacked positive/negative deviations. Read the actual three digits,
        # sign strokes and independent process range; no inferencing a nominal
        # solely from the process range.
        stacks=[]
        for b,v in glyphs:
            x,y,X,Y=b;h=Y-y
            near=[(q,k) for q,k in glyphs if 0<q[0]-X<1.15*h and .58*h<q[3]-q[1]<.82*h]
            for u,up in near:
                for l,lo in near:
                    if not .7*h<l[3]-u[3]<1.35*h or abs(u[0]-l[0])>.16*h or abs(l[3]-Y)>.32*h or abs(u[1]-y)>.85*h:continue
                    hs,vs=symbols([X-.03*h,u[1]-.1*h,u[0]-.01*h,u[3]+.1*h],h)
                    ls,lvs=symbols([X-.03*h,l[1]-.1*h,l[0]-.01*h,l[3]+.1*h],h)
                    if not cross(hs,vs,h) or len(ls)!=1 or lvs:continue
                    low,high=int(v)-int(lo),int(v)+int(up)
                    if not re.search(r'余高[:：]'+str(low)+r'[-~～—–]+'+str(high)+r'(?!\d)',notes):continue
                    q=union(b,u,l);stacks.append((q,b,v,up,lo,h))
        for q,b,v,up,lo,h in stacks:
            x,y,X,Y=q
            if angle!=0:
                wb=world(q);cx,cy=(wb[0]+wb[2])/2,(wb[1]+wb[3])/2
                # Vertical detail: local dimension arrows and weld-width label.
                da=[a for a,_,_ in ar if np.linalg.norm(a-np.array([cx,cy]))<12*h]
                if len(da)<2 or not any(r['parsed'].get('type')=='焊缝宽度' and r.get('bbox_px') and math.dist([cx*sx,cy*sy],[(r['bbox_px'][0]+r['bbox_px'][2])/2,(r['bbox_px'][1]+r['bbox_px'][3])/2])<25*h*sx for r in rows):continue
                add(wb,'焊缝余高',v,f'所指焊缝的余高为{v} mm，上偏差为+{up} mm，下偏差为-{lo} mm。','竖向尺寸箭头、上下偏差笔画和熔宽/余高工艺范围互证',upper_deviation='+'+up,lower_deviation='-'+lo)
            else:
                # Convex single-bevel weld: vertical and rising diagonal meeting
                # on a common baseline, convex arc above, circle at leader junction.
                near=local(arr,[X,y-h,X+4*h,Y+2*h])
                vv=[a for a in near if abs(a[2]-a[0])<.06*h and .65*h<abs(a[3]-a[1])<1.4*h]
                for a in vv:
                    vx=(a[0]+a[2])/2;cy=max(a[1],a[3]);top=min(a[1],a[3])
                    if not .2*h<vx-X<1.15*h:continue
                    diag=[e for e in near if any(abs(k-vx)<.10*h and abs(l-cy)<.1*h and .35*h<m-k<1.3*h and .5*h<l-n<1.4*h for k,l,m,n in (e,e[[2,3,0,1]]))]
                    if not diag:continue
                    arc=[g for g in comps if len(g)>=5 and (lambda t: abs(t[0]-vx)<.2*h and .4*h<t[2]-t[0]<1.3*h and 0<top-t[3]<.6*h)(vw.bounds(g))]
                    if not arc:continue
                    rings=[c for c in circles if 1.1*h<c[3]-c[1]<2.5*h and 1*h<c[0]-vx<4*h and abs((c[1]+c[3])/2-(cy+.14*h))<.35*h]
                    if len(rings)!=1:continue
                    c=rings[0]; rc=(c[0]+c[2])/2;ry=(c[1]+c[3])/2
                    # Weld baseline and sloping leader actually meet inside circle.
                    hlines=local(arr,[b[0]-3*h,ry-.22*h,rc+.3*h,ry+.22*h])
                    if not any(abs(e[3]-e[1])<.06*h and abs(e[2]-e[0])>3*h and min(e[0],e[2])<b[0] and abs(max(e[0],e[2])-rc)<.25*h for e in hlines):continue
                    tails=[(t,n) for t,n in glyphs if .9*h<b[0]-t[2]<2*h and abs((t[1]+t[3])/2-ry)<.36*h]
                    if len(tails)!=1:continue
                    t,n=tails[0];qty=int(n)
                    if not 1<=qty<=9:continue
                    add(world(union(q,t,c)),'焊接标注',v,f'所指接头采用凸面单边V形焊缝，{qty}处分别环焊一周；焊缝余高为{v} mm，上偏差为+{up} mm，下偏差为-{lo} mm。','完整余高上下偏差、凸面单边V符号、环焊圆和尾部数量笔画互证',quantity=qty,upper_deviation='+'+up,lower_deviation='-'+lo,feature='凸面单边V形焊缝')
                    break
    data.setdefault('counts',{})['total']=len(rows)
    return log


def _scan_worksheet_strokes(raw, ar, va, vw, ld, narrow):
    """Read small stroke-font labels independent of page identity."""
    import math,re
    comps=va.comps(raw,.018)
    small=[]
    for g in comps:
        b=vw.bounds(g);w,h=b[2]-b[0],b[3]-b[1]
        if .05<max(w,h)<7:
            small.append((np.array(g),np.array(b),np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])))
    centers=np.array([x[2] for x in small])
    if not len(centers):return []
    rings=[]
    for g,b,c in small:
        w,h=b[2]-b[0],b[3]-b[1]
        if not (6<=len(g)<=32 and .4<min(w,h)<2 and .8<w/h<1.25):continue
        pts=g.reshape(-1,2);rr=np.linalg.norm(pts-c,axis=1)
        if np.std(rr)/max(.01,np.mean(rr))<.13:rings.append((c,(w+h)/2))
    out=[]
    def union(bs):return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
    def near(c,r):return np.flatnonzero(np.linalg.norm(centers-c,axis=1)<r)
    def emit(txt,bs,M,h,reason):
        wb=ld.world(union(bs),M);c=np.array([(wb[0]+wb[2])/2,(wb[1]+wb[3])/2])
        if not any(np.linalg.norm(a-c)<8*h for a,_,_ in ar):return
        if any(t==txt and np.linalg.norm(np.asarray(b)-wb)<h for t,b,*_ in out):return
        out.append((txt,wb,reason))
    def glyphs(ids,M,h,base):
        gg=[]
        for i in ids:
            g,b,c=small[i];a=(g.reshape(-1,2,2)@M).reshape(-1,4);b=vw.bounds(a);w,hh=b[2]-b[0],b[3]-b[1]
            if not (.88*h<hh<1.12*h and .09*h<w<.85*h and abs(b[3]-base)<.15*h):continue
            q=va.glyph(a) or narrow(a,vw)
            if q and q[0].isdigit():gg.append((b,q[0]))
        return sorted(gg)
    def sign(M,box,h):
        a=(raw.reshape(-1,2,2)@M).reshape(-1,4)
        a=vw.local(a,box)
        dx=a[:,2]-a[:,0];dy=a[:,3]-a[:,1]
        hs=a[(abs(dy)<.07*h)&(abs(dx)>.16*h)&(abs(dx)<.8*h)]
        vs=a[(abs(dx)<.07*h)&(abs(dy)>.15*h)&(abs(dy)<.8*h)]
        for v in vs:
            for k in hs:
                if np.linalg.norm((v[:2]+v[2:]-k[:2]-k[2:])/2)>.13*h:continue
                if any(.19*h<l[1]-k[1]<.60*h and abs((l[0]+l[2]-k[0]-k[2])/2)<.14*h for l in hs):return True
        return False
    # A pair of equal-sized degree glyphs defines exact label rotation.
    for c,r in rings:
        for d,s in rings:
            dist=np.linalg.norm(d-c)
            if not 5*r<dist<14*r or abs(s-r)>.15*r:continue
            ang=math.degrees(math.atan2(*(d-c)[::-1]));M=ld.transform(ang);q=c@M;z=d@M
            ids=near((c+d)/2,dist+8*r)
            # use the tolerance digit to determine exact glyph height and baseline
            for i in ids:
                g,_,_=small[i];a=(g.reshape(-1,2,2)@M).reshape(-1,4);b=vw.bounds(a);w,h=b[2]-b[0],b[3]-b[1]
                if not 2.3*r<h<4.5*r or not .10*h<w<.8*h or not .1*r<z[0]-b[2]<2*r or abs(b[1]-(z[1]-r/2))>.2*h:continue
                p=va.glyph(a) or narrow(a,vw)
                if not p or not p[0].isdigit():continue
                # Get full nominal run immediately left of first degree symbol.
                digits=glyphs(ids,M,h,b[3])
                nom=[(bb,k) for bb,k in digits if bb[2]<q[0]-.2*r and q[0]-bb[2]<4*h]
                v=[];right=q[0]-r/2
                for bb,k in reversed(nom):
                    gap=right-bb[2]
                    if not -.10*h<gap<.80*h:break
                    v.insert(0,(bb,k));right=bb[0]
                if not v:continue
                txt=''.join(k for bb,k in v);decimal_gaps=set()
                # Decimal point can be a disconnected tiny stroke or loop.
                if len(v)>1:
                    for j in range(len(v)-1):
                        l=v[j][0];rr=v[j+1][0]
                        for k in ids:
                            gg,_,_=small[k];ab=vw.bounds((gg.reshape(-1,2,2)@M).reshape(-1,4))
                            if l[2]<ab[0]<=ab[2]<rr[0] and ab[2]-ab[0]<.18*h and ab[3]-ab[1]<.20*h and abs(ab[3]-b[3])<.20*h:
                                txt=txt[:j+1]+'.'+txt[j+1:];decimal_gaps.add(j);break
                if any(v[j+1][0][0]-v[j][0][2]>.55*h and j not in decimal_gaps for j in range(len(v)-1)):continue
                if not sign(M,[q[0]+r/2,b[1]-.1*h,b[0],b[3]+.1*h],h):continue
                emit(txt+'°±'+p[0]+'°',[bb for bb,_ in v]+[b,[z[0]-r/2,z[1]-r/2,z[0]+r/2,z[1]+r/2]],M,h,'双度符号、数字和±矢量笔画')
    # A larger stacked/inline tolerance font may have a different degree
    # circle size. Use exact horizontal/vertical alignment, not the
    # inter-circle direction, and independently check the crossing sign.
    for ang in (0,90,-90):
        M=ld.transform(ang)
        for c,r in rings:
            q=c@M
            for d,t in rings:
                z=d@M
                if not 5*r<z[0]-q[0]<15*r or abs(z[1]-q[1])>.65*r or not .65<t/r<1.35:continue
                ids=near((c+d)/2,10*r)
                ng=[];tg=[]
                for i in ids:
                    g,_,_=small[i];a=(g.reshape(-1,2,2)@M).reshape(-1,4);b=vw.bounds(a);w,h=b[2]-b[0],b[3]-b[1]
                    if not 2.4*r<h<5.5*r or not .10*h<w<.8*h:continue
                    p=va.glyph(a) or narrow(a,vw)
                    if not p or not p[0].isdigit():continue
                    if .1*r<q[0]-b[2]<2*r and abs(b[1]-(q[1]-r/2))<.22*h:ng.append((b,p[0]))
                    if .1*r<z[0]-b[2]<3*r and abs(b[1]-(z[1]-t/2))<.22*h:tg.append((b,p[0]))
                for b,v in ng:
                    for e,k in tg:
                        h=b[3]-b[1];H=e[3]-e[1]
                        if not 1.18<H/h<1.55 or abs(b[3]-e[3])>.22*h:continue
                        a=(raw.reshape(-1,2,2)@M).reshape(-1,4)
                        a=vw.local(a,[q[0]+r/2,min(b[1],e[1])-.12*h,e[0],max(b[3],e[3])+.15*h])
                        dx=a[:,2]-a[:,0];dy=a[:,3]-a[:,1]
                        hs=a[(abs(dy)<.08*H)&(abs(dx)>.45*H)&(abs(dx)<1.2*H)]
                        vs=a[(abs(dx)<.08*H)&(abs(dy)>.45*H)&(abs(dy)<1.2*H)]
                        if not any(np.linalg.norm((u[:2]+u[2:]-w[:2]-w[2:])/2)<.15*H and any(.25*H<l[1]-u[1]<.75*H for l in hs) for u in hs for w in vs):continue
                        emit(v+'°±'+k+'°',[b,e,[z[0]-t/2,z[1]-t/2,z[0]+t/2,z[1]+t/2]],M,h,'不同字号的度符号及完整±笔画')
    # Parentheses in this CAD stroke font are two near-vertical sloping strokes.
    for ang in (0,90,-90):
        M=ld.transform(ang);paren=[]
        for i,(g,_,_) in enumerate(small):
            if not 2<=len(g)<=8:continue
            a=(g.reshape(-1,2,2)@M).reshape(-1,4);b=vw.bounds(a);w,h=b[2]-b[0],b[3]-b[1]
            if not .9<h<7 or not .055*h<w<.35*h:continue
            pts=a.reshape(-1,2);mid=pts[(pts[:,1]>b[1]+.32*h)&(pts[:,1]<b[1]+.68*h)]
            ends=pts[(pts[:,1]<b[1]+.12*h)|(pts[:,1]>b[3]-.12*h)]
            if not len(mid) or len(ends)<2:continue
            if np.ptp(ends[:,0])>.35*w:continue
            delta=np.mean(mid[:,0])-np.mean(ends[:,0])
            if abs(delta)<.7*w:continue
            paren.append((i,b,'(' if delta<0 else ')'))
        for i,b,k in paren:
            if k!='(':continue
            h=(b[3]-b[1])*.82
            for j,t,m in paren:
                if m!=')' or not 0<t[0]-b[2]<12*h or abs(t[3]-b[3])>.12*h or abs(t[1]-b[1])>.12*h:continue
                ids=near((small[i][2]+small[j][2])/2,12*h)
                base=b[3]-.11*h
                v=[(a,k) for a,k in glyphs(ids,M,h,base) if b[2]<a[0] and a[2]<t[0]]
                if not 1<=len(v)<=12:continue
                a=(raw.reshape(-1,2,2)@M).reshape(-1,4)
                interior=vw.local(a,[b[2]+.03*h,b[1],t[0]-.03*h,t[3]])
                # Read all glyphs between paired parentheses using x-projection.
                # Two disconnected strokes can compose a 4; the colon is two dots.
                seq=[]
                for g in vw.groups(interior,.04*h):
                    bb=vw.bounds(g);w,hh=bb[2]-bb[0],bb[3]-bb[1]
                    q=va.glyph(g) or narrow(g,vw) if .88*h<hh<1.12*h else None
                    if q and q[0].isdigit():seq.append((bb,q[0]));continue
                    if len(g)==1 and .9*h<hh<1.1*h and .2*h<w<.7*h and (g[0][2]-g[0][0])*(g[0][3]-g[0][1])<0:seq.append((bb,'/'));continue
                    if len(g)==2 and .28*h<hh<.65*h and w<.10*h and all(np.linalg.norm(np.array(z[:2])-z[2:])<.12*h for z in g):seq.append((bb,':'));continue
                    # Open 4 with separate vertical stem and crossing diagonal.
                    if len(g)==3 and .9*h<hh<1.1*h and .35*h<w<.85*h:
                        dx=np.array(g)[:,2]-np.array(g)[:,0];dy=np.array(g)[:,3]-np.array(g)[:,1]
                        if sum((abs(dx)<.06*h)&(abs(dy)>.3*h))==1 and sum((abs(dy)<.06*h)&(abs(dx)>.35*h))==1 and sum((dx*dy<0)&(abs(dx)>.2*h)&(abs(dy)>.3*h))==1:seq.append((bb,'4'));continue
                    seq.append((bb,'?'))
                txt=''.join(k for _,k in seq)
                if not re.fullmatch(r'\d{1,5}|\d{2,4}/\d{2,4}:\d{1,5}',txt):continue
                bs=[b]+[a for a,k in seq]+[t]
                if not all(.06*h<q[0]-p[2]<.75*h for p,q in zip(bs,bs[1:])):continue
                emit('('+txt+')',bs,M,h,'成对括号、完整数字笔画和邻近尺寸箭头')

    # Straight-line inline +/- labels, with the same full-size font on both sides.
    for ang in (0,90,-90):
        M=ld.transform(ang);digits=[]
        arr=(raw.reshape(-1,2,2)@M).reshape(-1,4)
        for g,_,_ in small:
            a=(g.reshape(-1,2,2)@M).reshape(-1,4);b=vw.bounds(a);w,h=b[2]-b[0],b[3]-b[1]
            if not 1.6<h<5 or not .10*h<w<.85*h:continue
            q=va.glyph(a) or narrow(a,vw)
            if q and q[0].isdigit():digits.append((b,q[0]))
        digits.sort();xs=np.array([q[0][0] for q in digits])
        for b,v in digits:
            h=b[3]-b[1]
            for t,k in digits[np.searchsorted(xs,b[2]+.55*h):np.searchsorted(xs,b[2]+1.31*h)]:
                if not .55*h<t[0]-b[2]<1.30*h or abs(t[3]-b[3])>.12*h or abs(t[3]-t[1]-h)>.12*h:continue
                if not sign(M,[b[2],b[1]-.1*h,t[0],b[3]+.12*h],h):continue
                nom=[(b,v)]
                left=b[0]
                for q,n in sorted(digits,reverse=True):
                    if .16*h<left-q[2]<.40*h and abs(q[3]-b[3])<.10*h and abs(q[3]-q[1]-h)<.1*h:
                        nom.insert(0,(q,n));left=q[0]
                txt=''.join(k for _,k in nom)
                # Reject partial decimal, angle, or multi-digit tolerance.
                if any(.10*h<q[0]-t[2]<.7*h and abs(q[3]-t[3])<.12*h for q,_ in digits):continue
                if any(t[2]< (c@M)[0]<t[2]+.8*h and abs((c@M)[1]-t[1])<.35*h for c,r in rings):continue
                if any(b[2]< (c@M)[0]<t[0] and abs((c@M)[1]-b[1])<.35*h for c,r in rings):continue
                # Must not be a fragment of a decimal nominal.
                if any(.4*h<left-q[2]<.8*h and abs(q[3]-b[3])<.1*h for q,_ in digits):continue
                emit(txt+'±'+k,[q for q,_ in nom]+[t],M,h,'完整直线尺寸数字及±笔画')

    return out


def worksheet_stroke_finish(data, lines, source, page=1):
    """Second-stage local vector stroke recovery; reference files never consulted."""
    import math,re,copy
    from pathlib import Path
    import fitz
    rows=data['items'];log=[]
    if any(r.get('source_number') is not None or r.get('bbox_scope')=='unresolved_original_number' for r in rows):return log
    if not source or Path(source).suffix.lower()!='.pdf':return log
    obs=[(str(l.get('text','')).replace(' ',''),l['bbox_px']) for l in lines if l.get('bbox_px')]
    def anchor(s):return [q for t,q in obs if s in t]
    top,foot,side=anchor('总时间'),anchor('主要组成件'),anchor('本工作单元表还适')
    if not (anchor('工作单元表') and top and foot and side):return log
    zone=[0,max(q[3] for q in top),min(q[0] for q in side),min(q[1] for q in foot)]
    if zone[3]<=zone[1]:return log
    notes='\n'.join(t for t,q in obs if q[1]<zone[1] or q[1]>zone[3])
    angular=bool(re.search(r'\d°[±土]\d',notes))
    weld='塞焊' in notes and '焊缝' in notes
    weld_locations='环焊' in notes and '焊缝位置' in notes
    if not angular and not weld and not weld_locations:return log
    va=_section_vector_axis();vw=_section_vector_weld();ld=_section_local_dims()
    narrow=_section_weld_read().narrow_digit
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.015:return log
        z=[zone[0]/sx,zone[1]/sy,zone[2]/sx,zone[3]/sy]
        raw=va.extract(pg,z);_,ar=arrow_paths(pg,z)
    def px(b):return [b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(.01,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def local_rows(q):return [r for r in rows if r.get('bbox_px') and ov(q,r['bbox_px'])>.22]
    def add(q,typ,v,desc,reason,**kw):
        if local_rows(q):return
        p=dict(type=typ,value=v,quantity=1,unit='°' if typ=='角度' else 'mm',context='dimension',status='review',
               reference=False,basic=False,fit=None,feature=None,datums=[],modifiers=[],through=False,limit_mode=None,
               upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None,display_value=None,description=desc)
        p.update(kw);ident='WS-'+str(round(q[0]))+'-'+str(round(q[1]))
        r=dict(id=ident,parsed=p,original_parsed=copy.deepcopy(p),number=None,source_number=None,suggested_new_number=None,
               bbox_px=q,bbox_scope='whole_annotation',raw_texts=[v],description=desc,evidence={'worksheet_strokes':reason},
               status='review',inspection_role='reference' if p['reference'] else 'candidate',inspection_confirmed=False,
               needs_human_review=True,preview_rule_status='review',review_state='未复核',preview_warnings=[reason],
               errors=[],reasons=[reason],draw_new=False,review_suggestion=None)
        rows.append(r);log.append([ident,typ,v,reason])
    def val(p):return str(p.get('value','')).strip('()°')
    if angular:
        for t,b,reason in _scan_worksheet_strokes(raw,ar,va,vw,ld,narrow):
            q=px(b);matches=local_rows(q)
            m=re.fullmatch(r'(\d+(?:\.\d+)?)°±(\d+)°',t)
            if m:
                v,k=m.groups();desc=f'图示安装倾角为{v}°，公差为±{k}°。'
                # Correct missing angular tolerance if the nominal and location agree.
                same=[r for r in matches if r['parsed'].get('type')=='角度' and val(r['parsed'])==v]
                if len(same)==1:
                    r=same[0];p=r['parsed']
                    if p.get('upper_deviation') in (None,'','—') and p.get('lower_deviation') in (None,'','—'):
                        p.update(upper_deviation='+'+k+'°',lower_deviation='-'+k+'°',description=desc,display_value=v+'°')
                        r.update(description=desc,bbox_px=q);r.setdefault('evidence',{})['worksheet_strokes']=reason
                        log.append([r['id'],'角度公差',t,reason])
                    continue
                if matches:continue
                # Angular annotation must be in a worksheet that actually states angle
                # requirements. The printed nominal may differ from the process note.
                add(q,'角度',v,desc,reason,upper_deviation='+'+k+'°',lower_deviation='-'+k+'°',display_value=v+'°')
                continue
            m=re.fullmatch(r'\((\d{2,4}/\d{2,4}):(\d+)\)',t)
            if m:
                model,v=m.groups()
                # Skip partial halves of a paired model annotation (including imperfect OCR overlap).
                if matches:continue
                if any(r['parsed'].get('reference') and '/' in val(r['parsed']) and r.get('bbox_px') and
                       abs((r['bbox_px'][1]+r['bbox_px'][3]-q[1]-q[3])/2)<25 and abs((r['bbox_px'][0]+r['bbox_px'][2]-q[0]-q[2])/2)<65 for r in rows):continue
                desc=f'图示尺寸界线之间的参考距离，适用型号{model}时为{v} mm。'
                add(q,'距离',v,desc,reason,reference=True,display_value='('+v+')',model_condition=model)
                continue
            m=re.fullmatch(r'\((\d+)\)',t)
            if m:
                v=m[1]
                direction='竖向' if q[3]-q[1]>q[2]-q[0] else '横向'
                add(q,'距离',v,f'图示尺寸界线之间的{direction}参考距离为{v} mm。',reason,reference=True,display_value=t)
                continue
            m=re.fullmatch(r'(\d+)±(\d+)',t)
            if m and not matches:
                v,k=m.groups()
                local=[a for a,b in obs if ov(q,b)>.2]
                # Require independently printed process value or a nearby
                # feature-specific OCR reading, in addition to actual glyphs.
                note_ok=bool(re.search(r'(?<![\d.])'+v+r'[±土]'+k+r'(?![\d.°])',notes))
                feature=any('加强环面' in a and v in a for a in local)
                if not note_ok and not feature:continue
                desc=(f'图示夹片距加强环面的定位距离为{v} mm' if feature else f'图示尺寸界线间的定位距离为{v} mm')+f'，公差为±{k} mm。'
                add(q,'距离',v,desc,reason,upper_deviation='+'+k,lower_deviation='-'+k)
    if weld:
        # Plug/slot weld: three sides of a rectangle, welding reference
        # line, forked tail, explicit numeric quantity, and sloped leader.
        for g in va.comps(raw,.025):
            if len(g)!=3:continue
            x,y,X,Y=vw.bounds(g);w,h=X-x,Y-y
            if not 2<h<12 or not 1.1*h<w<2*h:continue
            a=np.array(g);dx=a[:,2]-a[:,0];dy=a[:,3]-a[:,1]
            if sum((abs(dx)<.05*h)&(abs(dy)>.9*h))!=2 or sum((abs(dy)<.05*h)&(abs(dx)>.9*w))!=1:continue
            if abs(a[(abs(dy)<.05*h)][0,1]-y)>.08*h:continue
            for l in vw.local(raw,[x-3*h,Y-.2*h,X+5*h,Y+.35*h]):
                L,R=sorted((l[0],l[2]));base=(l[1]+l[3])/2
                if abs(l[1]-l[3])>.04*h or not L<x-.25*h<X<R-.25*h or not .02*h<base-Y<.25*h:continue
                leader=vw.local(raw,[R-.15*h,base-.15*h,R+8*h,base+8*h])
                if not any(abs(e[0]-R)<.12*h and abs(e[1]-base)<.12*h and e[2]-R>h and e[3]-base>h for v in leader for e in (v,v[[2,3,0,1]])):continue
                # Tail consists of two diverging strokes sharing baseline end.
                left=vw.local(raw,[L-1.4*h,base-1.4*h,L+.15*h,base+1.4*h])
                slopes=[]
                for v in left:
                    for e in (v,v[[2,3,0,1]]):
                        if abs(e[0]-L)<.10*h and abs(e[1]-base)<.1*h and .4*h<L-e[2]<1.3*h and .3*h<abs(e[3]-base)<1.3*h:slopes.append(e[3]-base)
                if not any(k>0 for k in slopes) or not any(k<0 for k in slopes):continue
                area=vw.local(raw,[L-2.2*h,base-1.1*h,L-.65*h,base+.9*h])
                gs=vw.groups(area,.04*h)
                for gg in gs:
                    b=vw.bounds(gg);hh=b[3]-b[1]
                    if not .9*h<hh<1.35*h:continue
                    k=va.glyph(gg) or narrow(gg,vw)
                    if not k or not k[0].isdigit() or k[0]=='0':continue
                    add(px([b[0],min(y,b[1]),X,max(Y,b[3])]),'焊接符号','塞焊/槽焊',f'图示引线所指部位采用塞焊/槽焊，共{k[0]}处，未单独标注焊缝尺寸。','矩形焊接符号、焊接引线及尾部数量互证',unit=None,quantity=int(k[0]),feature='塞焊/槽焊')
    if weld_locations:
        targets=[]
        for tri in vw.triangles(raw):
            q=px(tri['triangle'])
            matches=[r for r in local_rows(q) if r['parsed'].get('type') in ('焊接标注','焊脚尺寸')]
            if len(matches)!=1 or len(tri['leaders'])!=1:continue
            r=matches[0];p=r['parsed']
            if r.get('inspection_confirmed') or r.get('human_confirmed'):continue
            if p.get('type')=='焊接标注' and '；' in str(p.get('value')):
                targets.append((r,tri['leaders'][0][2:]))
            elif p.get('type')=='焊脚尺寸' and p.get('quantity') and '环焊一周' in notes:
                desc=f'图示{p["quantity"]}处角焊缝，焊脚尺寸为{p["value"]} mm。'
                r['description']=p['description']=desc
        # Keep actual leader endpoints for the downstream geometry/semantic
        # pass. No fixed count, fixed view name or guessed shared centre.
        for r,(x,y) in targets:
            r.setdefault('evidence',{})['weld_leader_target']=[x*sx,y*sy]
            log.append([r['id'],'焊缝引线端点',[x*sx,y*sy],'实际引出线端点'])
    data.setdefault('counts',{})['total']=len(rows)
    return log

def cad_detail_finish(data, lines, source, page=1):
    """Independent final checks on actual PDF vector geometry and labels.

    No answer file, filename or inspection-number rules. Human overrides
    and ambiguous number associations remain untouched.
    """
    import copy, re, math
    from pathlib import Path
    import fitz
    rows=data.get('items',[]);log=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not rows:return log
    # Worksheet path is already handled by the dedicated vector functions.
    if any('工作单元表' in str(l.get('text','')) for l in lines):return log
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return log
        paths=_page_drawings(pg)
        vn=_section_vector_numbered()
        texts=[]
        for block in pg.get_text('rawdict')['blocks']:
            for l in block.get('lines',[]):
                if abs(l['dir'][0]-1)>.02:continue
                cs=[c for s in l['spans'] for c in s.get('chars',[])]
                t=''.join(c['c'] for c in cs).strip()
                if t:texts.append((t,list(l['bbox']),cs))
        def box(r):return [v/s for v,s in zip(r['bbox_px'],(sx,sy,sx,sy))]
        def change(r,typ,desc,why,**kw):
            p=r['parsed'];old=copy.deepcopy(p)
            p.update(type=typ,description=desc,**kw);r['description']=desc
            if old!=p:
                r.setdefault('evidence',{})['cad_detail_finish']={'reason':why,'previous':old}
                log.append([r['id'],why])
        # A straight horizontal dimension with an aligned solid arrow cannot
        # be converted to an angle merely because a nearby tiny loop exists.
        for r in rows:
            p=r['parsed'];v=str(p.get('value',''))
            if not safe(r) or not r.get('bbox_px') or p.get('type')!='角度' or p.get('reference') or p.get('upper_deviation') is not None:continue
            if not r.get('evidence',{}).get('vector_numbered') or not re.fullmatch(r'\d+(?:\.\d+)?',v):continue
            b=box(r);h=b[3]-b[1];x,y=vn.center(b)
            if h<=0 or not any(t==v and vn.overlap(q,b)>.85 for t,q,_ in texts):continue
            # Exclude even a separate superscript degree glyph touching the number.
            if any(vn.closed(a['items']) and .05*h<a['rect'].width<.35*h and .05*h<a['rect'].height<.35*h and b[2]-.04*h<a['rect'].x0<b[2]+.18*h and b[1]-.1*h<a['rect'].y0<b[1]+.4*h for a in paths):continue
            seg,ar=arrow_paths(pg,[b[0]-5*h,b[1]-h,b[2]+h,b[3]+h])
            if not any(abs(tip[1]-y)<.15*h and .3*h<b[0]-tip[0]<4*h and d[0]>.98 and abs(d[1])<.1 for tip,d,_ in ar):continue
            intervals=sorted((min(a[0],c[0]),max(a[0],c[0])) for a,c in seg if abs(a[1]-c[1])<.03*h and abs(a[1]-y)<.15*h and b[0]-4*h<min(a[0],c[0])<b[0] and max(a[0],c[0])<b[0]+.1*h)
            merged=[]
            for a,c in intervals:
                if merged and a<=merged[-1][1]+.08*h:merged[-1][1]=max(merged[-1][1],c)
                else:merged.append([a,c])
            if not any(c>b[0]-.65*h and c-a>.5*h for a,c in merged):continue
            prefix=re.sub(r'标注角度.*','',p.get('description') or '')
            if not prefix.endswith('中'):prefix='图示'
            change(r,'距离',prefix+'所指轴向距离为'+v+' mm。','纯数字PDF文字与直线尺寸箭头互证，排除伪角度',unit='mm',display_value=v)
        # A named coupling drawing with the main opening, B-B section, A-A
        # section and detail C is a distinct layout family. Derive zones
        # from its view captions and accept only complete geometric clusters.
        alltext=' '.join(t for t,_,_ in texts).upper()
        tags={t.upper():q for t,q,_ in texts if t.upper() in ('SECTION A-A','SECTION B-B','DETAIL C')}
        if 'V BAND, COUPLING' in alltext and len(tags)==3:
            A,B,C=[tags[t] for t in ('SECTION A-A','SECTION B-B','DETAIL C')]
            ax,ay=vn.center(A);bx,by=vn.center(B);cx,cy=vn.center(C);h=B[3]-B[1]
            pool=[]
            for r in rows:
                p=r['parsed']
                if safe(r) and r.get('bbox_px') and p.get('type')=='距离' and not p.get('limit_mode') and re.fullmatch(r'\d+(?:\.\d+)?',str(p.get('value',''))):
                    q=box(r);x,y=vn.center(q);pool.append((r,x,y))
            def select(fn):return sorted([a for a in pool if fn(*a)],key=lambda a:a[2])
            def assign(group,types,prefix,features):
                if len(group)!=len(types):return
                for (r,x,y),typ,feature in zip(group,types,features):
                    p=r['parsed'];v=p['value'];ref=bool(p.get('reference'));u,l=p.get('upper_deviation'),p.get('lower_deviation')
                    tol='' if u is None or l is None else '，公差为±'+str(u).lstrip('+')+' mm' if str(u).lstrip('+')==str(l).lstrip('-') else f'，上偏差为{u} mm，下偏差为{l} mm'
                    change(r,typ,f'{prefix}{feature}的'+('参考' if ref else '')+f'{typ}为{v} mm'+tol+'。','零件名称、剖视图标题与成组尺寸布局互证')
            # Upper and lower dimension clusters of the narrow B-B section.
            upper=select(lambda r,x,y:bx+2.3*h<x<bx+5.5*h and by-16*h<y<by-11*h and not r['parsed'].get('reference'))
            lower=select(lambda r,x,y:bx-1.2*h<x<bx+5.5*h and by-3*h<y<by-.35*h and not r['parsed'].get('reference'))
            assign(upper,['长度','宽度','高度'],'B-B剖视图中',['上端整体','上端局部','上端台阶'])
            assign(lower,['宽度']*3,'B-B剖视图中',['下部局部','下部局部','下部整体'])
            detail=select(lambda r,x,y:cx+1.5*h<x<cx+5.6*h and cy-9*h<y<cy-1.1*h and not r['parsed'].get('reference'))
            assign(detail,['长度','长度'],'C局部放大图中',['右侧端部','下方整体'])
            opening=select(lambda r,x,y:ax-2.0*h<x<ax+1.0*h and (y<by-13*h or by-1.6*h<y<by-.45*h) and not r['parsed'].get('reference'))
            assign(opening,['宽度']*3,'主视图中',['上部开口','上部开口局部','下部开口'])
            section=select(lambda r,x,y:ax-6*h<x<ax+7*h and by-.3*h<y<ay-1*h)
            # Four distinct measurements: sheet wall, top end, envelope
            # reference, and inner section; require the observed reference.
            if len(section)==4 and section[2][0]['parsed'].get('reference'):
                assign(section,['厚度','长度','宽度','宽度'],'A-A局部剖视图中',['板壁','顶端','外侧轮廓','内侧局部'])
        # Recover a vertically printed diameter whose OCR was split at the
        # decimal point. The digit prefix comes from the existing reading,
        # the decimal tail from OCR, and both are checked against the actual
        # connected stroke path (slash + circle + two zero glyphs + dot).
        for r in rows:
            p=r['parsed'];v=str(p.get('value',''))
            if not safe(r) or p.get('type')!='距离' or not r.get('source_number') or not r.get('bbox_px') or not re.fullmatch(r'\d{2,3}',v):continue
            b=box(r);w=b[2]-b[0];h=b[3]-b[1]
            if h<1.2*w:continue
            for path in paths:
                q=list(path['rect']);its=path['items'];W=q[2]-q[0];H=q[3]-q[1]
                if not (.55*w<W<1.5*w and H>3*h and vn.overlap(b,q)>.7):continue
                groups=[];dots=[]
                for it in its:
                    if it[0]=='qu':
                        dots.append(it[1].rect);continue
                    if it[0]!='l':continue
                    _,a,c=it
                    if groups and groups[-1][-1][2].distance_to(a)<.1:groups[-1].append(it)
                    else:groups.append([it])
                if len(groups)!=len(v)+6 or len(dots)!=1:continue
                def bounds(g):
                    ps=[p for a in g for p in a[1:]]
                    return [min(p.x for p in ps),min(p.y for p in ps),max(p.x for p in ps),max(p.y for p in ps)]
                gb=[bounds(g) for g in groups];slash,ring=gb[:2];rh=ring[3]-ring[1];rw=ring[2]-ring[0]
                if not (len(groups[0])<=3 and len(groups[1])>=12 and vn.closed(groups[1]) and .8<rw/rh<1.2 and vn.overlap(slash,ring)>.8):continue
                zeros=groups[2+len(v):4+len(v)]
                if not all(len(g)==8 and vn.closed(g) and .45<(bounds(g)[3]-bounds(g)[1])/(bounds(g)[2]-bounds(g)[0])<.85 for g in zeros):continue
                # Last two glyphs must be the actual double M; independent
                # OCR verifies the suffix, not just a hypothesized precision.
                if not all(len(g)==4 for g in groups[-2:]):continue
                d=dots[0]
                if not (.01*W<d.width<.2*W and .01*W<d.height<.2*W and gb[2+len(v)][3]<d.y0<gb[1+len(v)][1]):continue
                suffix=[l for l in lines if l.get('bbox_px') and re.fullmatch(r'00\s*MM',str(l.get('text','')).strip(),re.I) and vn.overlap([x/y for x,y in zip(l['bbox_px'],(sx,sy,sx,sy))],q)>.65]
                if not suffix:continue
                value=v+'.00';desc=f'图示圆形轮廓的直径为{value} mm。'
                change(r,'直径',desc,'竖排OCR小数尾、直径矢量符号与实际零字形互证',value=value,display_value='Ø'+value,unit='mm')
                r['bbox_px']=[q[0]*sx,q[1]*sy,q[2]*sx,q[3]*sy]
                break
        # Two adjacent vertical metric limits: OCR often reads the diameter
        # sign as a circled digit. Recover only with a separate real diameter
        # glyph and independent inch conversion in the same annotation stack.
        if any('numbered_finish' in r.get('evidence',{}) for r in rows):
            obs=[(str(l.get('text','')).strip(),[v/k for v,k in zip(l['bbox_px'],(sx,sy,sx,sy))]) for l in lines if l.get('bbox_px') and len(l['bbox_px'])==4]
            for t,a in obs:
                m=re.fullmatch(r'[①ØΦ⌀](\d+\.\d+)',t)
                if not m or vn.height(a)<2*vn.width(a):continue
                w=vn.width(a);x,y=vn.center(a);high=m[1]
                for tt,b in obs:
                    z=re.fullmatch(r'(\d+\.\d+)\s*MM',tt,re.I)
                    if not z or not float(high)>float(z[1]) or not .9*w<vn.center(b)[0]-x<2.3*w or vn.height(b)<2*vn.width(b) or abs(b[3]-a[3])>1.6*w:continue
                    low=z[1]
                    glyphs=[]
                    for path in paths:
                        q=list(path['rect']);its=path['items']
                        if not (.7*w<vn.width(q)<1.8*w and .6*w<vn.height(q)<1.5*w and abs(vn.center(q)[0]-x)<.6*w and a[3]-.9*w<q[1]<a[3]+.8*w):continue
                        if len(its)<15 or any(i[0]!='l' for i in its):continue
                        for j in (1,2,3):
                            if vn.closed(its[j:]) and abs(its[0][1].x-its[j-1][2].x)>.65*vn.width(q) and abs(its[0][1].y-its[j-1][2].y)>.65*vn.height(q):glyphs.append(q);break
                    if len(glyphs)!=1:continue
                    inches=[q for txt,q in obs if re.fullmatch(r'\d+\.\d+',txt) and abs(float(txt)*25.4-float(high))<.025 and 2*w<vn.center(q)[0]-x<5*w and abs(q[3]-b[3])<1.2*w]
                    if len(inches)!=1:continue
                    full=vn.union(vn.union(a,b),glyphs[0])
                    if any(r.get('bbox_px') and vn.overlap(box(r),full)>.25 for r in rows):continue
                    v=high+'/'+low;desc=f'图示圆形轮廓直径的上、下极限分别为{high} mm和{low} mm。'
                    p=dict(type='直径',value=v,display_value='Ø'+high+'/Ø'+low,quantity=1,unit='mm',context='dimension',status='review',reference=False,basic=False,fit=None,feature=None,datums=[],modifiers=[],through=False,limit_mode='limits',upper_limit=high,lower_limit=low,upper_deviation=None,lower_deviation=None,description=desc)
                    c=dict(b=full,raw=[t,tt],parsed=p,evidence=['竖排上下限OCR、原图直径符号与英寸换算互证'])
                    row=vn.update_row(None,None,c,sx,[], 'mm');row['bbox_scope']='whole_annotation';row['description']=row['parsed']['description']=desc
                    rows.append(row);log.append([row['id'],'复原竖排直径上下极限'])
                    break
        # Dual-unit stroke-font dimension stacks: distinguish an actual
        # two-limit value from a normal dimension with deviations. In the
        # numbered section route, aligned length pairs share a dimension axis.
        stacks=[]
        for r in rows:
            p=r['parsed'];raw=' '.join(str(t) for t in r.get('raw_texts',[])).upper()
            v=str(p.get('value',''))
            if not safe(r) or not r.get('bbox_px') or not r.get('evidence',{}).get('numbered_finish') or 'MM' not in raw or 'IN' not in raw:continue
            m=re.fullmatch(r'(\d+\.\d+)/(\d+\.\d+)',v)
            if m and float(m[1])>float(m[2]) and p.get('type') in ('长度','距离'):
                stacks.append(r)
        for r in stacks:
            p=r['parsed'];b=box(r);x,y=vn.center(b);h=b[3]-b[1]
            peers=[q for q in stacks if q is not r and q['parsed']['type']=='长度' and abs(vn.center(box(q))[0]-x)<.4*h]
            if p['type']=='长度' or len(peers)>=2:
                change(r,'长度',p.get('description') or r.get('description') or '', '原标注双单位上下极限数值及轴向尺寸列',limit_mode='limits')
        for r in rows:
            p=r['parsed'];raw=' '.join(str(t) for t in r.get('raw_texts',[])).upper()
            if not safe(r) or not r.get('bbox_px') or not r.get('evidence',{}).get('numbered_finish') or p.get('type')!='距离' or 'MM' not in raw or 'IN' not in raw:continue
            if not re.fullmatch(r'\d+\.\d+[–—-]\d+\.\d+',str(p.get('value',''))):continue
            b=box(r);x,y=vn.center(b);h=b[3]-b[1]
            if len(stacks)>=3 and any(abs(vn.center(box(q))[0]-x)<4*h for q in stacks):
                change(r,'长度',(p.get('description') or '').replace('距离','轴向长度'),'双单位范围及相邻轴向长度标注')
        # Read countersink symbols omitted by PDF text extraction. Require
        # actual diameter glyph, two plus/minus glyphs, two superscript rings,
        # a neighboring complete threaded-hole callout and a unique polygon tag.
        pattern=re.compile(r'(\d+\.\d+)\s+(\d+\.\d+)\s+X\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)')
        csks=[(pattern.fullmatch(t),q,cs) for t,q,cs in texts if pattern.fullmatch(t)]
        if csks:
            markers,_,_=vn.collect(pg)
            for m,q,chars in csks:
                h=q[3]-q[1];x,y=vn.center(q)
                if not h:continue
                dia=[a for a in paths if vn.vector_diameter(a) and -.1*h<q[0]-a['rect'].x1<.9*h and abs(vn.center(list(a['rect']))[1]-y)<.25*h]
                if len(dia)!=1:continue
                near=[a for a in paths if q[0]<a['rect'].x0<q[2]+.4*h and q[1]<a['rect'].y0<q[3]]
                def pm(a):
                    b=a['rect'];its=a['items']
                    return len(its)==3 and all(i[0]=='l' for i in its) and .2*h<b.width<.55*h and .25*h<b.height<.6*h and sum(abs(i[1].y-i[2].y)<.04*h for i in its)==2
                rings=[a for a in near if .05*h<a['rect'].width<.2*h and .05*h<a['rect'].height<.2*h and vn.closed(a['items'])]
                signs=[a for a in near if pm(a)]
                if len(rings)!=2 or len(signs)!=2:continue
                threads=[r for r in rows if r.get('bbox_px') and r['parsed'].get('type')=='螺纹' and .65*h<vn.center(box(r))[1]-y<1.45*h and abs(box(r)[0]-q[0])<3.8*h and isinstance(r['parsed'].get('quantity'),int) and r['parsed']['quantity']>0]
                if len(threads)!=1:continue
                full=vn.union(q,list(dia[0]['rect']))
                opts=[a for a in markers if a['shape'] in ('hexagon','diamond') and abs(vn.center(a['b'])[1]-y)<.35*h and vn.gap(a['b'],full)<6*h and vn.overlap(a['b'],full)<.05]
                if len(opts)!=1:continue
                tag=opts[0];n=tag['number'];old=[r for r in rows if str(r.get('source_number','')).lstrip('0')==n.lstrip('0')]
                if len(old)>1 or old and (not safe(old[0]) or old[0]['parsed'].get('type') not in ('待确认','沉头孔')):continue
                if old and old[0]['parsed'].get('type')=='沉头孔':continue
                if any(r not in old and r.get('bbox_px') and vn.overlap(box(r),full)>.4 for r in rows):continue
                v,tol,angle,atol=m.groups();qty=threads[0]['parsed']['quantity']
                p=copy.deepcopy(threads[0]['parsed'])
                p.update(type='沉头孔',value='Ø'+v+'×'+angle+'°',display_value='Ø'+v+'×'+angle+'°',quantity=qty,upper_deviation='+'+tol,lower_deviation='-'+tol,angle=angle,angle_upper_deviation='+'+atol+'°',angle_lower_deviation='-'+atol+'°',reference=False,basic=False,unit='mm',feature='countersink',through=False,fit=None,datums=[],modifiers=[],limit_mode=None,upper_limit=None,lower_limit=None)
                for k in ('minimum_thread_depth','depth','depth_limit'):p.pop(k,None)
                c=dict(b=full,raw=[f'Ø{v}±{tol} X {angle}°±{atol}°'],parsed=p,evidence=['闭合直径符号、两个正负号、两个角度上标环、同组螺纹数量及独立检验框'])
                row=vn.update_row(old[0] if old else None,tag,c,sx,[], 'mm')
                desc=f'图示{qty}处沉头孔直径为{v} mm，公差为±{tol} mm；沉头角为{angle}°，公差为±{atol}°。'
                row['description']=row['parsed']['description']=desc
                if old:rows[rows.index(old[0])]=row
                else:rows.append(row)
                log.append([row['id'],'独立编号沉头孔的文字及矢量符号互证'])
    return log


def numbered_position_finish(data, lines, source, page=1):
    """Decode vector position-tolerance frames, including a shared symbol
    cell across two stacked rows. Recover only a uniquely matched original
    inspection tag, with local geometry and source text; no answer lookup.
    """
    import re,copy,math
    from pathlib import Path
    import fitz
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not rows:return audit
    if not any(r.get('source_number') is not None for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        paths=_page_drawings(pg)
        def pos_symbol(path):
            a=path['items'];q=path['rect'];w,h=q.width,q.height
            if path.get('type')!='s' or not 0.9<w/max(h,.001)<1.4 or len(a)<16 or any(i[0]!='l' for i in a):return False
            # Orthogonal crosshair through a closed circular ring, not an
            # adjacent unrelated circle or a small superscript degree mark.
            for left in (2,4):
                for right in (2,4):
                    ring=a[left:-right];cross=a[:left]+a[-right:]
                    if len(ring)<12 or not v.closed(ring):continue
                    pts=np.array([tuple(p) for i in ring for p in i[1:]])
                    c=(pts.min(axis=0)+pts.max(axis=0))/2
                    rr=np.linalg.norm(pts-c,axis=1)
                    if np.std(rr)/max(.001,np.mean(rr))>.12:continue
                    H=sum(abs(i[1].x-i[2].x) for i in cross if abs(i[1].y-i[2].y)<.04*h and abs(i[1].y-c[1])<.08*h)
                    V=sum(abs(i[1].y-i[2].y) for i in cross if abs(i[1].x-i[2].x)<.04*w and abs(i[1].x-c[0])<.08*w)
                    if H>.8*w and V>.8*h:return True
            return False
        symbols=[list(a['rect']) for a in paths if pos_symbol(a)]
        if not symbols:return audit
        markers,_,texts=v.collect(pg)
        if not markers:return audit
        H,V=v.axis_segments(paths)
        dia=[list(a['rect']) for a in paths if v.vector_diameter(a)]
        def circled_m(path):
            a=path['items'];q=path['rect'];w,h=q.width,q.height
            if not .88<w/max(h,.01)<1.12 or len(a)<18 or any(i[0]!='l' for i in a):return False
            # Outer ring may consist of a separate closed path followed by M
            # strokes. Verify the actual internal glyph, not just circle length.
            # All items are line segments. A discontinuity in a prefix
            # makes every longer prefix non-closed. Test each joint once.
            for n in range(2,len(a)-3):
                if not math.dist(tuple(a[n-2][2]),tuple(a[n-1][1]))<.15:break
                if n<12 or not math.dist(tuple(a[n-1][2]),tuple(a[0][1]))<.15:continue
                rest=a[n:];pts=np.array([tuple(p) for i in rest for p in i[1:]])
                lo,hi=pts.min(axis=0),pts.max(axis=0);W,H=hi-lo
                if not (.35*w<W<.85*w and .35*h<H<.85*h):continue
                vv=[i for i in rest if abs(i[1].x-i[2].x)<.04*w and abs(i[1].y-i[2].y)>.5*H]
                sl=[i for i in rest if abs(i[1].x-i[2].x)>.15*W and abs(i[1].y-i[2].y)>.3*H]
                if len(vv)>=2 and len(sl)>=2 and (sl[0][1].x-sl[0][2].x)*(sl[0][1].y-sl[0][2].y)*(sl[-1][1].x-sl[-1][2].x)*(sl[-1][1].y-sl[-1][2].y)<0:return True
            return False
        mm=[list(a['rect']) for a in paths if circled_m(a)]
        def box(r):return [x/k for x,k in zip(r['bbox_px'],(sx,sy,sx,sy))]
        def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
        specs=[]
        for line in texts:
            t=line['text'];m=re.match(r'^(0\.\d+|[1-9]\d*\.\d+)(?:\s+[A-Z](?:\s+[A-Z])*)?$',t)
            if not m:continue
            val=m[1];cs=[c for c in line['chars'] if c['c'].strip()]
            if ''.join(c['c'] for c in cs[:len(val)])!=val:continue
            b=[min(c['bbox'][0] for c in cs[:len(val)]),min(c['bbox'][1] for c in cs[:len(val)]),max(c['bbox'][2] for c in cs[:len(val)]),max(c['bbox'][3] for c in cs[:len(val)])]
            h=v.height(b);x,y=v.center(b)
            if h<=0:continue
            diam=[q for q in dia if -.1*h<b[0]-q[2]<.45*h and abs(v.center(q)[1]-y)<.2*h]
            if len(diam)!=1:continue
            d=diam[0]
            ss=[q for q in symbols if .3*h<d[0]-q[2]<1.25*h and abs(v.center(q)[1]-y)<.75*h and .45*h<v.height(q)<1.1*h]
            if len(ss)!=1:continue
            s=ss[0]
            top=[a for a in H if a[0]<d[0] and a[1]>b[2]+.15*h and b[1]-.3*h<a[2]<b[1]+.14*h]
            bot=[a for a in H if a[0]<d[0] and a[1]>b[2]+.15*h and b[3]-.14*h<a[2]<b[3]+.3*h]
            options=[]
            for a in top:
                for c in bot:
                    y0,y1=a[2],c[2];R=min(a[1],c[1])
                    if not .95*h<y1-y0<1.4*h:continue
                    verts=sorted(set(round(q[2],2) for q in V if q[0]<y0+.12*h and q[1]>y1-.12*h and s[0]-h<q[2]<R+.08*h))
                    if not any(s[2]<q<d[0] for q in verts) or not any(abs(q-R)<.08*h for q in verts):continue
                    L=min(verts)
                    if L>s[0]-.08*h:continue
                    # A genuine frame contains an independent right boundary
                    # and a separator between tolerance and datum cells.
                    sep=[q for q in verts if b[2]<q<R-.1*h]
                    if not sep:continue
                    options.append((L,y0,R,y1,sep,verts))
            if not options:continue
            L,y0,R,y1,sep,verts=max(options,key=lambda a:a[2]-a[0])
            full=[L,y0,R,y1];datums=[];raw_datums=[]
            for q in texts:
                for c in q['chars']:
                    bb=c['bbox'];cx,cy=v.center(bb)
                    if sep[0]<cx<R and y0<cy<y1 and re.fullmatch('[A-Z]',c['c']):raw_datums.append((cx,c['c']))
            raw_datums=sorted(set(raw_datums))
            if not raw_datums:continue
            for cx,letter in raw_datums:
                right=min((q for q in verts if q>cx),default=R)
                suffix='Ⓜ' if any(cx<v.center(mb)[0]<right and y0<v.center(mb)[1]<y1 for mb in mm) else ''
                datums.append(letter+suffix)
            mods=['Ⓜ'] if any(b[2]<v.center(mb)[0]<sep[0] and y0<v.center(mb)[1]<y1 for mb in mm) else []
            tags=[q for q in markers if q['shape'] in ('hexagon','diamond') and ((abs(v.center(q['b'])[1]-y)<.52*h and v.gap(q['b'],full)<4*h) or (0<y0-q['b'][3]<1.2*h and L-.25*h<v.center(q['b'])[0]<L+2.5*h)) and v.overlap(q['b'],full)<.04]
            if len(tags)!=1:continue
            tag=tags[0]
            # Read the group quantity from an adjacent actual hole or thread
            # row above the frame. Prefer the most recent matching callout.
            related=[]
            for r in rows:
                p=r.get('parsed',{})
                if p.get('type') not in ('孔','螺纹','沉头孔','直径') or not r.get('bbox_px') or not isinstance(p.get('quantity'),int):continue
                q=box(r);cy=v.center(q)[1]
                if .45*h<y-cy<3.2*h and abs(q[0]-L)<2.6*h and q[2]>d[0]:related.append((y-cy,r))
            related.sort(key=lambda q:q[0])
            qty=related[0][1]['parsed']['quantity'] if related else 1
            feature='特征'
            if related:
                kind=related[0][1]['parsed'].get('type')
                if kind=='螺纹':
                    minor=any(q['text']=='MINOR DIA' and 0<v.center(q['b'])[1]-y<3*h and abs(q['b'][0]-L)<.5*h for q in texts)
                    feature='螺纹孔小径' if minor else '螺纹孔'
                elif kind in ('孔','沉头孔'):feature='孔'
            specs.append((tag,full,val,datums,mods,qty,feature))
        for tag,full,val,datums,mods,qty,feature in specs:
            n=tag['number']
            if sum(q[0]['number']==n for q in specs)!=1:continue
            numbered=[r for r in rows if v.keynum(r.get('source_number'))==v.keynum(n)]
            if len(numbered)>1 or any(not safe(r) or r['parsed'].get('type') not in ('待确认','位置度') for r in numbered):continue
            local=[r for r in rows if r.get('bbox_px') and v.overlap(box(r),full)>.6 and r['parsed'].get('type')=='位置度' and v.numkey(str(r['parsed'].get('value','')).lstrip('Ø'))==v.numkey(val)]
            if len(local)>1 or any(not safe(r) or r.get('source_number') is not None and v.keynum(r.get('source_number'))!=v.keynum(n) for r in local):continue
            old=numbered[0] if numbered else local[0] if local else None
            if old and old['parsed'].get('type')=='位置度' and old.get('source_number') is not None and old['parsed'].get('quantity')==qty and old['parsed'].get('datums')==datums and old['parsed'].get('modifiers')==mods:continue
            if any(r is not old and r not in local and r.get('bbox_px') and v.overlap(box(r),full)>.6 and r['parsed'].get('value') is not None for r in rows):continue
            desc=f'图示{qty}处{feature}相对于基准'+ '、'.join(datums)+f'的位置度公差带直径为{val} mm'+('，采用最大实体要求' if mods else '')+'。'
            if any('Ⓜ' in k for k in datums):desc=desc[:-1]+'，带Ⓜ的基准采用最大实体要求。'
            p=dict(type='位置度',value='Ø'+val,display_value='Ø'+val,quantity=qty,unit='mm',context='gdt',status='review',reference=False,basic=False,fit=None,feature='position',datums=datums,modifiers=mods,through=False,limit_mode=None,upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None,description=desc)
            c=dict(b=full,raw=['⌖','Ø'+val+''.join(mods),*datums],parsed=p,evidence=['位置度圆环十字、直径符号、闭合分格公差框、原始基准文字及独立检验框'])
            row=v.update_row(old,tag,c,sx,[], 'mm')
            row['parsed']['description']=row['description']=desc
            if old:rows[rows.index(old)]=row
            else:rows.append(row)
            for q in local:
                if q is not old and q in rows and q.get('source_number') is None:rows.remove(q)
            audit.append([row['id'],'位置度原始公差框矢量恢复'])
    return audit


def dual_unit_section_finish(data, lines, source, page=1):
    """Recover dual-unit stroke-font sheet dimensions with independent OCR,
    open dimension-arrow geometry and explicit detail scale. No answer values.
    """
    import re,math,copy
    from pathlib import Path
    import fitz
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not rows:return audit
    if not any(r.get('evidence',{}).get('numbered_finish') for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        # The thickness inference applies only to thin-wheel-shroud sections,
        # not every small distance. Confirm the actual PDF part title.
        if not re.search(r'\bSHROUD,\s*WHEEL\b',pg.get_text(),re.I):return audit
        paths=_page_drawings(pg);ar=[]
        for a in paths:
            its=a['items']
            if len(its)!=2 or any(i[0]!='l' for i in its):continue
            _,p,t=its[0];_,u,q=its[1]
            if t.distance_to(u)>.05:continue
            P,T,Q=np.array(p),np.array(t),np.array(q)
            A=P-T;B=Q-T;la=np.linalg.norm(A);lb=np.linalg.norm(B)
            if not 2<la<18 or not .9<la/max(lb,.001)<1.1:continue
            c=np.dot(A,B)/(la*lb)
            if not .8<c<.99:continue
            d=T-(P+Q)/2;ar.append((T,d/np.linalg.norm(d),la))
        pairs=[]
        for i,(a,d,h) in enumerate(ar):
            for b,e,k in ar[i+1:]:
                delta=b-a;D=np.linalg.norm(delta)
                if D<.15*h or not .8<h/k<1.25 or np.dot(d,e)>-.99 or abs(np.dot(delta/D,d))<.995:continue
                pairs.append((a,b,D,h))
        def box(r):return [x/k for x,k in zip(r['bbox_px'],(sx,sy,sx,sy))]
        def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
        def add(b,typ,val,desc,reason,raw,**kw):
            q=[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]
            if any(r.get('bbox_px') and v.overlap(r['bbox_px'],q)>.25 for r in rows):return
            p=dict(type=typ,value=val,display_value=val,quantity=1,unit='mm',context='dimension',status='review',reference=False,basic=False,fit=None,feature=None,datums=[],modifiers=[],through=False,limit_mode=None,upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None,description=desc);p.update(kw)
            c=dict(b=b,raw=raw,parsed=p,evidence=[reason]);r=v.update_row(None,None,c,sx,[], 'mm');r['bbox_scope']='whole_annotation';r['description']=r['parsed']['description']=desc
            rows.append(r);audit.append([r['id'],reason])
        obs=[]
        for l in lines:
            for e in [l]+(l.get('ocr_alternatives') or []):
                b=e.get('bbox_px') or l.get('bbox_px');poly=e.get('polygon_px') or l.get('polygon_px');t=re.sub(r'\s+','',str(e.get('text',''))).upper()
                if not b or not t:continue
                b=[x/k for x,k in zip(b,(sx,sy,sx,sy))]
                if any(t==u and v.overlap(b,q)>.7 for u,q,_,_ in obs):continue
                # Polygon gives baseline orientation and individual text height.
                if poly and len(poly)==4:
                    z=np.array(poly)/[sx,sy];a=z[1]-z[0];h=np.linalg.norm(z[3]-z[0]);u=a/max(.001,np.linalg.norm(a))
                else:u=np.array([1.,0.]);h=v.height(b)
                obs.append((t,b,u,h))
        # Only angled dimensions with an explicitly declared detail scale.
        scales=[(float(m[1]),q) for t,q,_,_ in obs if (m:=re.fullmatch(r'SCALE:?(\d+(?:\.\d+)?):1',t))]
        for sc,sb in scales:
            # All caption-local candidates are above the detail caption and
            # within its drawing's horizontal neighborhood, not the title block.
            for t,b,u,h in obs:
                if h<3 or abs(u[0])<.5 or abs(u[1])<.5 or b[3]>sb[1] or abs(v.center(b)[0]-v.center(sb)[0])>25*h:continue
                C=np.array(v.center(b))
                def dim_pair(lo,hi):
                    opts=[]
                    for a,c,D,k in pairs:
                        if not lo*.96<D*25.4/(72*sc)<hi*1.04 or abs(np.dot((c-a)/D,u))<.98:continue
                        # The real dimension line must be close to the text
                        # normal, with the projection on or just outside its span.
                        pr=np.dot(C-a,(c-a)/D);axis=(c-a)/D; off=C-a; normal=abs(axis[0]*off[1]-axis[1]*off[0])
                        if normal<3.7*h and -14*h<pr<D+14*h:opts.append((a,c))
                    return len(opts)==1
                m=re.fullmatch(r'(?:0)?\.(\d{2})MM',t)
                if m:
                    val='0.'+m[1];inches=[(tt,q) for tt,q,uu,H in obs if re.fullmatch(r'\.?\d{3}IN',tt) and abs(float('0.'+tt.lstrip('.')[:-2])*25.4-float(val))<.024 and np.linalg.norm(np.array(v.center(q))-C)<4*h and abs(np.dot(u,uu))>.95]
                    if inches and dim_pair(float(val),float(val)):
                        b2=v.union(b,inches[0][1]);add(b2,'厚度',val,f'B-B局部剖视图中板壁厚度为{val} mm。','斜排公英制尺寸与局部比例、实际相对箭头间距互证',[t,inches[0][0]])
                    continue
                # Missing leading digit is restored only from a separate
                # observed OCR digit on the same baseline, with both inch
                # endpoints independently consistent with the metric range.
                m=re.fullmatch(r'\.(\d{2})[-–](\d+\.\d+)MM',t)
                if m:
                    for tt,q,uu,H in obs:
                        if not re.fullmatch(r'\d',tt):continue
                        off=np.array(v.center(q))-C
                        if np.dot(off,u)>=0 or abs(u[0]*off[1]-u[1]*off[0])>h or np.linalg.norm(off)>9*h:continue
                        lo=tt+'.'+m[1];hi=m[2];f,g=float(lo),float(hi)
                        if not f<g:continue
                        inch=[(s,k) for s,k,_,_ in obs if (mm:=re.fullmatch(r'0?\.(\d{3})-0?\.(\d{3})(?:IN|\.)?',s)) and abs(float('0.'+mm[1])*25.4-f)<.025 and abs(float('0.'+mm[2])*25.4-g)<.025 and np.linalg.norm(np.array(v.center(k))-C)<5*h]
                        if inch and dim_pair(f,g):
                            add(v.union(v.union(b,q),inch[0][1]),'长度',lo+'–'+hi,f'B-B局部剖视图中所指长度为{lo}～{hi} mm。','同一直线的分裂OCR、双单位范围、剖面比例及箭头间距互证',[tt,t,inch[0][0]],limit_mode='range')
                            break
        # Diameter with metric nominal on one line and explicit inch MAX
        # qualifier on the next. A real diameter glyph is required.
        for t,b,u,h in obs:
            m=re.fullmatch(r'[0QØΦ](\d+\.\d+)MM',t)
            if not m or abs(u[1])>.1 or h<=0:continue
            val=m[1];x,y=v.center(b)
            ds=[list(a['rect']) for a in paths if v.vector_diameter(a) and abs(a['rect'].x0-b[0])<h and abs(v.center(list(a['rect']))[1]-y)<.4*h]
            inc=[(tt,q) for tt,q,_,_ in obs if (mm:=re.fullmatch(r'0?\.(\d{3})INMAX',tt)) and .5*h<v.center(q)[1]-y<1.8*h and abs(q[0]-b[0])<2*h and abs(float('0.'+mm[1])*25.4-float(val))<.025]
            if len(ds)==1 and inc:
                add(v.union(v.union(b,ds[0]),inc[0][1]),'直径',val,f'图示压痕轮廓直径不得大于{val} mm。','原图直径符号、公英制换算及MAX极限文字互证',[t,inc[0][0]],limit_mode='max',upper_limit=val,display_value='Ø'+val+' MAX')
        # Existing dual-unit paired limits: on the thin section, two inward
        # opposed arrows closer than the arrowhead length mark wall thickness.
        for r in rows:
            p=r['parsed'];val=str(p.get('value',''));raw=' '.join(r.get('raw_texts') or []).upper()
            if not safe(r) or p.get('type')!='距离' or not r.get('bbox_px') or not re.fullmatch(r'\d+\.\d+/\d+\.\d+',val) or 'MM' not in raw or 'IN' not in raw:continue
            b=box(r);W=v.width(b);h=v.height(b)
            cand=[(a,c,D,k) for a,c,D,k in pairs if D<k and abs(a[1]-c[1])<.1*k and abs(a[1]-b[3])<.2*h and 0<min(a[0],c[0])-b[2]<.45*W]
            if len(cand)!=1:continue
            old=copy.deepcopy(p);hi,lo=val.split('/');desc=f'右侧剖视图中端部板壁厚度的上、下极限分别为{hi} mm和{lo} mm。'
            p.update(type='厚度',limit_mode='limits',description=desc);r['description']=desc;r.setdefault('evidence',{})['dual_unit_section']={'previous':old,'reason':'薄壁截面两条紧邻尺寸界线与相向箭头'}
            audit.append([r['id'],'薄壁极限厚度'])
    return audit


def numbered_profile_finish(data, lines, source, page=1):
    """Decode an open semicircular line-profile symbol or a closed
    semicircle with straight base (surface profile), including stacked rows.
    Preserve true runout/perpendicularity symbols rather than treating all
    reference labels as authoritative.
    """
    import re,copy
    from pathlib import Path
    import fitz
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not any(r.get('source_number') for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        paths=_page_drawings(pg);symbols=[]
        for a in paths:
            its=a['items'];q=a['rect'];w,h=q.width,q.height
            if a.get('type')!='s' or not 1.8<w/max(h,.001)<2.2 or len(its)<15 or any(i[0]!='l' for i in its):continue
            for k in (0,1,2):
                arc=its[k:]
                if k and not all(abs(i[1].y-i[2].y)<.04*h and abs(i[1].y-q.y1)<.06*h for i in its[:k]):continue
                if k and sum(abs(i[1].x-i[2].x) for i in its[:k])<.95*w:continue
                if any(i[2].distance_to(j[1])>.07 for i,j in zip(arc,arc[1:])):continue
                a0,a1=arc[0][1],arc[-1][2]
                if abs(a0.y-q.y1)>.07*h or abs(a1.y-q.y1)>.07*h or abs(a0.x-a1.x)<.95*w:continue
                pts=np.array([tuple(i[1]) for i in arc]+[tuple(a1)])
                center=np.array([(q.x0+q.x1)/2,q.y1])
                radius=np.linalg.norm(pts-center,axis=1)
                if np.std(radius)/max(.001,np.mean(radius))>.07 or not .9*h<np.mean(radius)<1.1*h:continue
                symbols.append((list(q),'面轮廓度' if k else '线轮廓度'));break
        if not symbols:return audit
        markers,_,texts=v.collect(pg)
        if not markers:return audit
        H,V=v.axis_segments(paths)
        def box(r):return [x/k for x,k in zip(r['bbox_px'],(sx,sy,sx,sy))]
        def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
        specs=[]
        for l in texts:
            m=re.fullmatch(r'(\d+\.\d+)(?:\s+([A-Z](?:\s+[A-Z])*))?',l['text'])
            if not m:continue
            val=m[1];b=l['b'];h=v.height(b);x,y=v.center(b)
            if h<=0:continue
            sym=[(q,t) for q,t in symbols if -.05*h<b[0]-q[2]<.6*h and abs(v.center(q)[1]-y)<.9*h and .4*h<v.height(q)<.85*h]
            if len(sym)!=1:continue
            s,typ=sym[0]
            top=[a for a in H if a[0]<b[0] and a[1]>b[2]-.09*h and b[1]-.25*h<a[2]<b[1]+.13*h]
            bot=[a for a in H if a[0]<b[0] and a[1]>b[2]-.09*h and b[3]-.13*h<a[2]<b[3]+.25*h]
            opts=[]
            for a in top:
                for c in bot:
                    y0,y1=a[2],c[2];R=min(a[1],c[1])
                    if not .94*h<y1-y0<1.4*h:continue
                    verts=sorted(set(round(q[2],2) for q in V if q[0]<y0+.12*h and q[1]>y1-.12*h and s[0]-h<q[2]<R+.08*h))
                    if not verts or not any(s[2]<q<b[0] for q in verts) or not any(abs(q-R)<.08*h for q in verts):continue
                    L=min(verts)
                    if L>s[0]-.07*h:continue
                    opts.append([L,y0,R,y1])
            if not opts:continue
            f=max(opts,key=lambda q:q[2]-q[0])
            tags=[q for q in markers if q['shape'] in ('hexagon','diamond') and abs(v.center(q['b'])[1]-y)<.57*h and v.gap(q['b'],f)<3*h and v.overlap(q['b'],f)<.04]
            if len(tags)!=1:continue
            dat=[c['c'] for q in texts for c in q['chars'] if b[0]<v.center(c['bbox'])[0]<f[2] and f[1]<v.center(c['bbox'])[1]<f[3] and re.fullmatch('[A-Z]',c['c'])]
            specs.append((tags[0],f,val,typ,dat))
        # Correct an existing frame's wrongly borrowed number first, using
        # exact source frame and a unique tag on the same line. Only do this
        # for a row whose former number is independently tied to a profile.
        planned={v.keynum(t['number']) for t,f,_,_,_ in specs}
        if not planned:return audit
        for r in rows[:]:
            if not safe(r) or not r.get('bbox_px') or r['parsed'].get('type') not in ('圆跳动','垂直度'):continue
            b=box(r);h=v.height(b);x,y=v.center(b)
            current=v.keynum(r.get('source_number'))
            if current is not None and current not in planned:continue
            matches=[q for q in markers if (q['shape'] in ('hexagon','diamond') or q['shape']=='circle' and current in planned) and abs(v.center(q['b'])[1]-y)<.4*h and v.gap(q['b'],b)<1.9*h and v.overlap(q['b'],b)<.04 and v.keynum(q['number']) not in planned]
            if len(matches)!=1:continue
            tag=matches[0];n=tag['number']
            if any(q is not r and v.keynum(q.get('source_number'))==v.keynum(n) for q in rows):continue
            p=copy.deepcopy(r['parsed']);desc=r.get('description') or p.get('description')
            c=dict(b=b,raw=r.get('raw_texts') or [str(p.get('value'))],parsed=p,evidence=['独立公差框与同一行原检验框纠正编号'])
            row=v.update_row(r,tag,c,sx,[],p.get('unit') or 'mm');row['description']=row['parsed']['description']=desc
            rows[rows.index(r)]=row;audit.append([row['id'],'公差框原编号复核'])
        for tag,f,val,typ,dat in specs:
            n=tag['number']
            if sum(q[0]['number']==n for q in specs)!=1:continue
            old=[r for r in rows if v.keynum(r.get('source_number'))==v.keynum(n)]
            if len(old)>1 or old and (not safe(old[0]) or old[0]['parsed'].get('type') not in ('待确认','线轮廓度','面轮廓度')):continue
            if any(r not in old and r.get('bbox_px') and v.overlap(box(r),f)>.55 and r['parsed'].get('value') is not None for r in rows):continue
            p=dict(type=typ,value=val,display_value=val,quantity=1,unit='mm',context='gdt',status='review',reference=False,basic=False,fit=None,feature='profile',datums=dat,modifiers=[],through=False,limit_mode=None,upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None)
            desc='图示轮廓'+('相对于基准'+'、'.join(dat)+'的' if dat else '的')+f'{typ}公差为{val} mm。'
            c=dict(b=f,raw=[val,*dat],parsed=p,evidence=['半圆弧及底边形状、封闭分格公差框、原始编号'])
            row=v.update_row(old[0] if old else None,tag,c,sx,[], 'mm');row['description']=row['parsed']['description']=desc
            if old:rows[rows.index(old[0])]=row
            else:rows.append(row)
            audit.append([row['id'],'轮廓度弧形符号及原编号'])
    return audit


def raster_symbol_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Scan-only symbol checks. OCR tokens alone are insufficient: require
    raster glyphs / weld reference line and keep unmatched cases for review."""
    import copy, re, math
    from pathlib import Path
    import fitz
    if not source or image is None:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        with fitz.open(str(source)) as doc:
            if _page_drawings(doc[page-1]):return []
    elif ext not in ('.tif','.tiff','.png','.jpg','.jpeg','.bmp'):return []
    rows=data.get('items',[]);audit=[]
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    obs=[]
    for l in lines:
        b=l.get('bbox_px');t=str(l.get('text','')).strip().replace('−','-').replace('（','(').replace('）',')')
        if b and len(b)==4 and float(l.get('confidence') or 0)>.55:
            obs.append((t,list(map(float,b)),float(l['confidence'])))
    alltext=' '.join(t for t,b,c in obs)
    auxiliary=bool(re.search(r'auxiliary\s*dimension|Hilfsmass|参考尺寸',alltext,re.I))
    if not auxiliary and not any(re.fullmatch(r'\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?\s*[xX×]\s*\d+(?:\.\d+)?\s*°',t) for t,b,c in obs):return []
    from scipy import ndimage as ndi
    A=np.asarray(image.convert('L'))<150
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def ov(a,b):
        i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        return i/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def union(*bs):return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
    def crop(b,pad=0):
        x,y,X,Y=b
        return A[max(0,int(y-pad)):min(H,int(Y+pad+.99)),max(0,int(x-pad)):min(W,int(X+pad+.99))]
    def comps(m):
        lab,_=ndi.label(m,np.ones((3,3)))
        for j,sl in enumerate(ndi.find_objects(lab)):
            if sl is None:continue
            a=lab[sl]==j+1;yy,xx=sl
            yield (xx.start,yy.start,xx.stop,yy.stop),a
    def holes(a):
        lab,n=ndi.label(ndi.binary_fill_holes(a)&~a)
        return [(int((lab==i).sum()),*ndi.center_of_mass(lab==i)) for i in range(1,n+1)]
    def glyph(b,fit=False):
        s=min(b[2]-b[0],b[3]-b[1]);p=crop(b,.60*s)
        if s<8 or p.size==0:return False
        if b[3]-b[1]>1.15*(b[2]-b[0]):p=np.rot90(p,3)
        # Diameter slash partitions a ring into two nearly equal diagonal
        # holes. This also works when the glyph touches a dimension line.
        for q,a in comps(p):
            hs=[k for k in holes(a) if .012*s*s<k[0]<.8*s*s]
            for i,(n,y,x) in enumerate(hs):
                for m,Y,X in hs[i+1:]:
                    if not .55<n/m<1.82:continue
                    if not .06*s<abs(x-X)<.58*s or not .06*s<abs(y-Y)<.58*s:continue
                    if not .12*s<math.hypot(x-X,y-Y)<.78*s:continue
                    if q[0]+(x+X)/2>p.shape[1]*.57:continue
                    return True
        return False
    def zero_stack(b):
        s=b[3]-b[1];m=crop(b,.60*s)
        zz=[]
        for q,a in comps(m):
            h,w=a.shape
            if not .16*s<h<.48*s or not .17*h<w<.62*h:continue
            if q[0]<m.shape[1]*.58:continue
            hs=holes(a)
            if len(hs)==1 and .10*w*h<hs[0][0]<.65*w*h:zz.append(q)
        return any(abs(center(a)[0]-center(b)[0])<.045*s and .18*s<center(b)[1]-center(a)[1]<.55*s and abs((a[3]-a[1])-(b[3]-b[1]))<.10*s for a in zz for b in zz)
    def long_line(b):
        x,y,X,Y=b;s=min(X-x,Y-y)
        a=crop([x-.6*s,Y-.12*s,X+1.2*s,Y+.9*s])
        return bool(a.size and np.max(a.sum(axis=1))>.75*(X-x))
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def marker(b,mode):
        s=min(b[2]-b[0],b[3]-b[1]);x,y=center(b)
        cand=[]
        for m in markers:
            q=m.get('bbox_px');n=m.get('number')
            if not q or n is None:continue
            u,v=center(q);h=q[3]-q[1]
            if mode=='left' and 0<b[0]-u<2.4*max(s,h) and abs(v-y)<.8*max(s,h):cand.append(m)
            if mode=='below' and 0<v-b[3]<2.0*max(s,h) and abs(u-x)<1.2*max(s,h):cand.append(m)
        return cand[0] if len(cand)==1 else None
    def put(typ,val,b,raw,why,*,ref=False,upper=None,lower=None,fit=None,angle=None,m=None,datums=(),mods=(),qty=1,desc_override=None):
        matches=[r for r in rows if r.get('bbox_px') and ov(r['bbox_px'],b)>.48]
        if any(not safe(r) for r in matches) or len(matches)>1:return
        old=matches[0] if matches else None
        n=str(m['number']) if m else None
        if n:
            owned=[r for r in rows if str(r.get('source_number'))==n]
            if any(r is not old for r in owned):return
        if old:
            p=old.get('parsed',{})
            if p.get('type')==typ and str(p.get('value'))==val and p.get('reference')==ref and p.get('upper_deviation')==upper and p.get('lower_deviation')==lower and p.get('fit')==fit and p.get('quantity')==qty and p.get('datums',[])==list(datums):return
            if p.get('type') not in ('待确认','距离','长度','宽度','高度','厚度',typ):return
        else:p={}
        disp=('Ø'+val if typ=='直径' else val+'×'+angle+'°' if angle else val)
        desc='图示'+('参考' if ref else '')+typ+'为'+disp+' mm'
        if fit:desc+='，采用'+fit+'公差带'
        if upper is not None and lower is not None:desc+='，上偏差为'+upper+' mm，下偏差为'+lower+' mm'
        desc+='。'
        if desc_override:desc=desc_override
        p=copy.deepcopy(p);p.update(type=typ,value=val,display_value=disp,reference=ref,basic=False,quantity=qty,unit='mm',fit=fit,upper_deviation=upper,lower_deviation=lower,upper_limit=None,lower_limit=None,limit_mode=None,datums=list(datums),modifiers=list(mods),through=False,context='gdt' if datums else 'dimension',description=desc,status='review')
        if angle:p['angle']=angle
        row=copy.deepcopy(old) if old else {}
        n=n or row.get('source_number')
        row.update(id=row.get('id') or 'RS-'+str(round(b[0]))+'-'+str(round(b[1])),parsed=p,original_parsed=copy.deepcopy(p),bbox_px=b,bbox_scope='whole_annotation',raw_texts=[raw],description=desc,source_number=n,number=n,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='reference' if ref else 'candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why])
        row.setdefault('evidence',{})['raster_symbol_finish']={'ocr':raw,'rule':why,'previous':copy.deepcopy(old.get('parsed')) if old else None}
        if m:row['evidence']['numbering']={'number':n,'bbox_px':m['bbox_px'],'shape':m.get('shape'),'status':'proposed_link','needs_review':True}
        if old:rows[rows.index(old)]=row
        else:rows.append(row)
        audit.append([row['id'],why])
    num=r'\d+(?:\.\d+)?'
    for t,b,c in sorted(obs,key=lambda a:a[2],reverse=True):
        x,y=center(b)
        if not .035*W<x<.94*W or not .045*H<y<.87*H:continue
        if auxiliary:
            m=re.fullmatch(r'[(\[]?[Q@Ø⌀Φ]('+num+r')\)',t.replace(' ',''))
            if m and c>=.7 and glyph(b):
                put('直径',m[1],b,t,'参考尺寸说明、括号OCR及斜线分割圆环的像素证据',ref=True)
            m=re.fullmatch(r'(?:[Ø⌀Φ]\s*)?('+num+r')\s+([Hh]\d{1,2})\s*\(\s*[+*]\s*('+num+r')\s*\)?',t)
            if m and c>=.70 and glyph(b,True) and zero_stack(b):
                put('直径',m[1],b,t,'直径像素符号、配合公差带与重叠上下零偏差字形',fit=m[2],upper='+'+m[3],lower='0',m=marker(b,'left'))
        m=re.fullmatch(r'('+num+r')\s*±\s*('+num+r')\s*[xX×]\s*('+num+r')\s*°',t)
        if m and c>=.85 and long_line(b):
            put('倒角',m[1],b,t,'完整倒角及线性公差OCR、邻接尺寸线',upper='+'+m[2],lower='-'+m[2],angle=m[3])
    # Grouped dimensions on a punched or machined feature: leading count,
    # actual slash-ring glyph, nominal and tolerance, and a trailing actual
    # inspection mark. In particular avoid using a split tolerance as nominal.
    for t,b,c in obs:
        if c<.92:continue
        m=re.fullmatch(r'(?:UF\s*)?(\d+)\s*[xX×]\s*(?:[Ø⌀Φ]\s*)?('+num+r')\s*±\s*('+num+r')\s*(?:G[GX]|G[GX]YS)',t)
        if not m or not glyph(b):continue
        qty=int(m[1]);v=m[2];tol=m[3]
        if not 1<qty<=100:continue
        old=[r for r in rows if r.get('bbox_px') and ov(r['bbox_px'],b)>.48]
        if len(old)!=1 or old[0]['parsed'].get('type') not in ('距离','长度','直径'):continue
        put('直径',v,b,t,'完整成组尺寸OCR、实际直径符号与公差文字',qty=qty,upper='+'+tol,lower='-'+tol,desc_override=f'图示{qty}处圆形特征的直径为{v} mm，公差为±{tol} mm。')
    # Quantity next to the UF surface group belongs to its independently
    # recognized roughness annotation as well as its feature control frame.
    for r in rows:
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or not safe(r) or p.get('type')!='表面粗糙度' or p.get('quantity')!=1:continue
        h=b[3]-b[1];x,y=center(b)
        groups=[int(m[1]) for t,q,c in obs if c>.85 and (m:=re.fullmatch(r'(\d+)\s*[xX×]\s*UF',t,re.I)) and
                0<x-center(q)[0]<7*h and .1*h<center(q)[1]-y<1.8*h]
        if len(set(groups))!=1 or groups[0]<=1:continue
        qty=groups[0]
        p['quantity']=qty;desc=f'图示{qty}处UF指定表面的粗糙度为{p["value"]} μm。'
        r['description']=p['description']=desc
        r.setdefault('evidence',{})['raster_symbol_finish']={'rule':'已识别粗糙度与相邻UF数量标注','quantity':qty}
        audit.append([r['id'],'UF表面粗糙度数量'])
    # Two-row profile-of-line frames in raster drawings. Use the actual
    # horizontal/vertical frame strokes, not numeric proximity to a symbol.
    for t,b,c in obs:
        if not re.fullmatch(r'0\.\d+',t) or c<.9:continue
        x,y,X,Y=b;h=Y-y
        if not 12<h<.025*H or X-x>3.0*h:continue
        # Main frame paired with a repeated quantity + UF surface label.
        groups=[(int(m[1]),q) for z,q,k in obs if (m:=re.fullmatch(r'(\d+)\s*[xX×]\s*UF',z,re.I)) and k>.85
                and -2.6*h<q[0]-x<.8*h and .1*h<y-q[3]<3.5*h]
        if len(groups)!=1:continue
        qty,qgroup=groups[0]
        ox=max(0,round(x-3.4*h));oy=max(0,round(y-.65*h));rx=min(W,round(X+7*h));ry=min(H,round(Y+.65*h))
        m=A[oy:ry,ox:rx]
        # Locate continuous horizontal strokes covering value and symbol.
        xa=max(0,round(x-1.45*h)-ox);xb=min(m.shape[1],round(X+.4*h)-ox)
        if xb<=xa:continue
        hs=np.where(m[:,xa:xb].mean(axis=1)>.90)[0]
        ts=[int(k)+oy for k in hs if y-.6*h<k+oy<y+.13*h]
        bs=[int(k)+oy for k in hs if Y-.13*h<k+oy<Y+.65*h]
        if not ts or not bs:continue
        top=max(ts);bottom=min(bs)
        if not .85*h<bottom-top<1.8*h:continue
        slab=A[top:bottom+1,ox:rx]
        vs=np.where(slab.mean(axis=0)>.87)[0]
        edges=[int(np.median(q))+ox for q in np.split(vs,np.where(np.diff(vs)>2)[0]+1) if len(q)]
        left=[k for k in edges if x-3.2*h<k<x-.15*h];right=[k for k in edges if X<k<X+7*h]
        if len(left)<2 or not right:continue
        L,S=left[-2:];R=right[0]
        if not .55*h<S-L<1.9*h or not L<S<x<R:continue
        symbol=A[top+2:bottom-1,L+2:S-1]
        # An unclosed semi-circle has its apex near upper centre and both
        # ends near the lower sides, with a hollow space underneath.
        arc=False
        for q,a in comps(symbol):
            hh,ww=a.shape
            if not .30*h<hh<.95*h or not 1.35<ww/max(hh,1)<2.8 or ww<.65*h:continue
            xs=np.where(a[:max(1,hh//4)].any(axis=0))[0]
            ys=np.where(a[-max(1,hh//4):].any(axis=0))[0]
            if len(xs) and len(ys) and xs.min()>.1*ww and xs.max()<.9*ww and ys.min()<.16*ww and ys.max()>.83*ww and not holes(a):arc=True
        if not arc:continue
        # Collect the individual datum cells until the attached additional
        # requirement begins (a cell without datum text).
        datums=[];last=R
        for edge in right[1:]:
            if edge-last>.1*h:
                a=[(z,bb) for z,bb,k in obs if k>.8 and re.fullmatch(r'[A-Z](?:-[A-Z])?',z) and last<center(bb)[0]<edge and top<center(bb)[1]<bottom]
                letters=list(dict.fromkeys(z for z,bb in a))
                if len(letters)!=1:break
                datums.append(letters[0]);last=edge
        if not datums:continue
        full=[L,top,last,bottom]
        cand=[]
        for mk in markers:
            q=mk.get('bbox_px')
            if not q:continue
            u,v=center(q)
            if ((last<u<last+5.8*h and abs(v-y)<1.2*h) or
                (bottom<v<bottom+2.0*h and L<u<last)):cand.append(mk)
        if len(cand)!=1:continue
        desc=f'图示{qty}处UF轮廓相对于基准'+'、'.join(datums)+f'的线轮廓度公差为{t} mm。'
        extras=[(z,bb) for z,bb,k in obs if k>.8 and z=='A' and last<center(bb)[0]<last+4.5*h and top<center(bb)[1]<bottom]
        if extras:
            a=extras[0][1];pict=A[top+2:bottom-1,last+2:int(a[0])]
            slants=[]
            for qq,cc in comps(pict):
                hh,ww=cc.shape
                if .35*h<hh<1.15*h and .18*h<ww<.85*h:
                    ys,xs=np.where(cc)
                    if len(xs)>5 and abs(np.corrcoef(xs,ys)[0,1])>.88:slants.append(qq)
            if len(slants)>=2:desc=desc[:-1]+'，另有相对于基准A的平行方向要求。'
        put('线轮廓度',t,full,t,'扫描图闭合公差框、真实半圆弧符号、独立UF数量和基准文字',qty=qty,datums=datums,m=cand[0],desc_override=desc)
    # Welding process standards provide independent context. A pair of
    # stacked signed deviations and a nominal value must all be visible.
    for t,b,c in obs:
        if c<.85 or not re.search(r'BWS\s*\d+\s*/\s*ISO\s*4063',t,re.I):continue
        s=b[3]-b[1];x,y=center(b)
        for nom,a,conf in obs:
            if not re.fullmatch(num,nom) or conf<.85 or not .8*s<b[0]-a[2]<7*s or abs(center(a)[1]-y)>1.0*s:continue
            up=[(u,q) for u,q,k in obs if re.fullmatch(r'\+'+num,u) and k>=.8 and abs(q[0]-a[2])<.8*s and -1.0*s<center(q)[1]-center(a)[1]<.1*s]
            lo=[(l,q) for l,q,k in obs if re.fullmatch(r'-'+num,l) and k>=.8 and abs(q[0]-a[2])<.8*s and -.1*s<center(q)[1]-center(a)[1]<1.0*s]
            if len(up)!=1 or len(lo)!=1 or center(up[0][1])[1]>=center(lo[0][1])[1]:continue
            bb=union(a,up[0][1],lo[0][1])
            if not long_line([bb[0],bb[1],bb[2]+s,bb[3]]):continue
            put('焊接尺寸',nom,bb,' '.join([nom,up[0][0],lo[0][0],t]),'焊接工艺尾部标准、独立上下偏差和焊接基准线互证',upper=up[0][0],lower=lo[0][0],m=marker(bb,'below'))
    return audit


def boxed_basic_finish(data, lines, source, page=1):
    """Recover compact, independent theoretical-correct dimension boxes.
    The real PDF rectangle, same baseline, quantity and symbol geometry
    provide evidence, not the filename or reference number."""
    import copy,re
    from pathlib import Path
    import fitz
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not any(r.get('source_number') is not None for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(source) as doc:
        pg=doc[page-1]; paths=_page_drawings(pg)
        if not paths:return audit
        sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        texts=[]
        for bl in pg.get_text('dict')['blocks']:
            for l in bl.get('lines',[]):
                if abs(l['dir'][0]-1)>.01:continue
                t=''.join(s['text'] for s in l['spans']).strip()
                if t:texts.append((t,fitz.Rect(l['bbox'])))
        def bpx(r):return [x/k for x,k in zip(r['bbox_px'],(sx,sy,sx,sy))]
        for f in paths:
            if f['type']!='s' or len(f['items'])!=1 or f['items'][0][0] not in ('re','qu'):continue
            q=f['rect'];h=q.height
            if not 6<h<50 or not 1.4<q.width/h<9:continue
            ts=sorted([(t,b) for t,b in texts if q.contains(b)],key=lambda a:a[1].x0)
            if not 1<=len(ts)<=2:continue
            t,b=ts[-1]
            if not re.fullmatch(r'\d+(?:\.\d+)?',t) or not .7*h<b.height<.9*h or abs((q.y0+q.y1-b.y0-b.y1)/2)>.12*h or not .12*h<q.x1-b.x1<.85*h:continue
            qty=1;radius=False
            if len(ts)==2:
                n,nb=ts[0];m=re.fullmatch(r'(\d+)\s*[Xx]',n)
                if not .1*h<nb.x0-q.x0<.42*h or abs(nb.y0-b.y0)>.08*h:continue
                if n=='R' and '.' in t and .1*h<b.x0-nb.x1<.7*h:radius=True
                elif m:
                    qty=int(m[1])
                    if not 1<qty<=100:continue
                else:continue
            inside=[a for a in paths if a is not f and q.contains(a['rect']) and a['rect'].get_area()>0]
            deg=[a for a in inside if .045*h<a['rect'].height<.16*h and .8<a['rect'].width/a['rect'].height<1.25 and -.02*h<a['rect'].x0-b.x1<.3*h and b.y0-.1*h<a['rect'].y0<b.y0+.35*h and v.closed(a['items'])]
            dia=[a for a in inside if .55*h<a['rect'].height<.9*h and .2*h<b.x0-a['rect'].x1<.5*h and v.vector_diameter(a)]
            if len(deg)==1 and not dia:typ='角度';val=t;disp=t+'°';u='°'
            elif len(dia)==1 and not deg and len(ts)==1:typ='直径';val=t;disp='Ø'+t;u='mm'
            elif radius and not inside:typ='半径';val=t;disp='R'+t;u='mm'
            elif not inside and len(ts)==1 and '.' in t and .12*h<b.x0-q.x0<.42*h:typ='基本尺寸';val=t;disp=t;u='mm'
            else:continue
            full=list(q);old=[r for r in rows if r.get('bbox_px') and v.overlap(bpx(r),full)>.6]
            if len(old)>1:continue
            if old:
                r=old[0];p=r.get('parsed',{})
                if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')) or (p.get('basic') and not (typ=='基本尺寸' and p.get('type')=='距离')) or p.get('reference') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None or p.get('limit_mode') or v.numkey(str(p.get('value','')).strip('Ø°R'))!=v.numkey(val):continue
                if p.get('type') not in ('长度','距离','宽度','高度','角度','直径','半径','基本尺寸'):continue
            else:
                r=None
                if typ=='半径':continue
                if typ=='基本尺寸':
                    # A standalone new decimal needs collinear dimension
                    # strokes above AND below the box (not a table cell).
                    cx=(q.x0+q.x1)/2
                    ax=[a['rect'] for a in paths if len(a['items'])==1 and a['items'][0][0]=='l' and a['rect'].width<.025*h and a['rect'].height>.6*h and abs(a['rect'].x0-cx)<.05*h]
                    above=[a for a in ax if .1*h<q.y0-a.y1<.7*h]
                    below=[a for a in ax if .1*h<a.y0-q.y1<.7*h]
                    if not above or not below:continue
            # An independent nearby dimension/leader stroke must be present
            # outside the box. A large table cell with no technical leader
            # cannot create a candidate.
            if not r:
                near=[a for a in paths if a is not f and not q.contains(a['rect']) and len(a['items'])<=6 and any(i[0]=='l' for i in a['items']) and v.gap(list(a['rect']),full)<1.1*h and max(a['rect'].width,a['rect'].height)>1.15*h]
                if not near:continue
            desc=('图示'+(str(qty)+'处' if qty>1 else '')+('理论正确尺寸' if typ=='基本尺寸' else '理论正确'+typ)+'为'+val+('°' if u=='°' else ' mm')+'。')
            p=copy.deepcopy(r['parsed']) if r else {};p.update(type=typ,value=val,display_value=disp,quantity=qty,unit=u,basic=True,reference=False,fit=None,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,datums=[],modifiers=[],through=False,context='dimension',description=desc,status='review')
            c=dict(b=full,raw=[z for z,_ in ts],parsed=p,evidence=['独立闭合理论正确尺寸框、原始数字和几何符号'])
            # retain existing source number and evidence; don't create one from reference numbering
            if r:
                r['parsed']=p;r['original_parsed']=copy.deepcopy(p);r['description']=desc;r['bbox_px']=v.pixbox(full,sx) if hasattr(v,'pixbox') else [full[0]*sx,full[1]*sy,full[2]*sx,full[3]*sy];r.setdefault('evidence',{})['boxed_basic_finish']=c['evidence'];row=r
            else:
                row=v.update_row(None,None,c,sx,[],'mm');row['parsed']['description']=row['description']=desc;rows.append(row)
            audit.append([row['id'],'闭合理论正确尺寸框复核'])
    return audit


def numbered_symbol_detail_finish(data, lines, source, page=1):
    """Read numbered PDF callouts missed when CAD glyphs are vector strokes.
    Only bounded, unique nearby source tags and explicit symbol geometry
    may add a row. Reference answers are never used."""
    import re,copy,math
    from pathlib import Path
    import fitz
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not any(r.get('source_number') for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        M,_,T=v.collect(pg)
        if not M:return audit
        paths=_page_drawings(pg);diam=[list(a['rect']) for a in paths if v.vector_diameter(a)]
        # Source depth glyph: a horizontal top, vertical shaft, downward
        # symmetrical arrowhead. Strokes may be in one path or separate.
        seg=[(i[1],i[2]) for a in paths for i in a['items'] if i[0]=='l']
        depth=[]
        # Grid the short strokes; no quadratic all-page comparisons.
        from collections import defaultdict
        grid=defaultdict(list)
        for u,t in seg:
            if 1<max(abs(u.x-t.x),abs(u.y-t.y))<30:
                for k in {(int(u.x//24),int(u.y//24)),(int(t.x//24),int(t.y//24))}:grid[k].append((u,t))
        def nearby(x,y):
            i,j=int(x//24),int(y//24)
            return list({(tuple(u),tuple(t)):(u,t) for a in range(i-1,i+2) for b in range(j-1,j+2) for u,t in grid.get((a,b),())}.values())
        for a,b in seg:
            w=abs(a.x-b.x)
            if not 3<w<25 or abs(a.y-b.y)>.04*w:continue
            x=(a.x+b.x)/2;y=(a.y+b.y)/2
            shafts=[(u,t) for u,t in nearby(x,y) if abs(u.x-x)<.05*w and abs(t.x-x)<.05*w and abs(min(u.y,t.y)-y)<.07*w and .8*w<abs(t.y-u.y)<1.3*w]
            if len(shafts)!=1:continue
            bot=max(shafts[0][0].y,shafts[0][1].y)
            arms=[]
            for u,t in nearby(x,bot):
                if t.y<u.y:u,t=t,u
                if abs(t.x-x)<.06*w and abs(t.y-bot)<.06*w and .15*w<abs(u.x-x)<.45*w and .35*w<bot-u.y<.85*w:arms.append(u.x-x)
            if any(q<0 for q in arms) and any(q>0 for q in arms):depth.append([x-w/2,y,x+w/2,bot])
        def box(r):return [x/k for x,k in zip(r['bbox_px'],(sx,sy,sx,sy))]
        def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
        def tag(b,mode):
            h=v.height(b);x,y=v.center(b)
            cand=[]
            for m in M:
                q=m['b'];u,t=v.center(q)
                if m['shape'] not in ('hexagon','diamond'):continue
                if mode=='left' and 0<b[0]-q[2]<4.2*h and abs(t-y)<.52*h:cand.append(m)
                if mode=='right' and 0<q[0]-b[2]<2.8*h and abs(t-y)<.85*h:cand.append(m)
                if mode=='above' and -.12*h<b[1]-q[3]<1.1*h and abs(u-b[0])<2.2*h:cand.append(m)
            return cand[0] if len(cand)==1 else None
        def put(m,b,typ,val,raw,desc,why,**kw):
            if not m:return
            n=v.keynum(m['number']);owned=[r for r in rows if v.keynum(r.get('source_number'))==n]
            local=[r for r in rows if r.get('bbox_px') and v.overlap(box(r),b)>.53]
            if len(owned)>1 or len(local)>1 or any(not safe(r) for r in owned+local):return
            # Local source symbol has priority over a borrowed number. Move a
            # locally matched, wrong-number row only if it is the known linear
            # parser fallback; leave the real other tag free for its own frame.
            old=local[0] if local else owned[0] if owned else None
            if old and local and old.get('source_number') and v.keynum(old['source_number'])!=n and old['parsed'].get('type') not in ('距离','长度','待确认','尺寸','深度'):return
            for r in owned:
                if r is old:continue
                return
            if old and not local:
                # Preserve a valid, separately boxed basic angle that borrowed
                # the tag; it becomes an unnumbered candidate, not a duplicate.
                p=old['parsed']
                if p.get('basic') and p.get('type')=='角度' and v.overlap(box(old),b)<.05:
                    old['source_number']=old['number']=None
                    old.setdefault('evidence',{}).pop('numbering',None)
                    for k in ('display_number','number_kind','bubble','number_reason'):old.pop(k,None)
                    old=None
                elif p.get('type')!='待确认':return
            if old and old['parsed'].get('type')==typ and str(old['parsed'].get('value'))==val and v.keynum(old.get('source_number'))==n and all(old['parsed'].get(k)==z for k,z in kw.items()):return
            p=dict(type=typ,value=val,display_value=val,quantity=1,unit='mm',context='dimension',status='review',reference=False,basic=False,fit=None,feature=None,datums=[],modifiers=[],through=False,limit_mode=None,upper_limit=None,lower_limit=None,upper_deviation=None,lower_deviation=None);p.update(kw)
            c=dict(b=b,raw=raw,parsed=p,evidence=[why]);r=v.update_row(old,m,c,sx,[],'mm');r['description']=r['parsed']['description']=desc
            if old:rows[rows.index(old)]=r
            else:rows.append(r)
            audit.append([r['id'],why])
        # Explicit micrometre text + three connected surface texture strokes.
        for l in T:
            mm=re.fullmatch(r'(\d+(?:\.\d+)?)\s*[µμu]M',l['text'],re.I)
            if not mm:continue
            b=l['b'];h=v.height(b);x,y=v.center(b)
            short=[(a,t) for a,t in seg if .35*h<abs(a.y-t.y)<1.2*h and .25*h<abs(a.x-t.x)<.7*h and (a.x-t.x)*(a.y-t.y)>0 and b[0]<min(a.x,t.x)<b[2]+.25*h and abs(min(a.y,t.y)-b[3])<.2*h]
            glyph=[]
            for a,t in short:
                if t.y<a.y:a,t=t,a
                # long segment slopes up to the right, same bottom vertex
                long=[(u,k) for u,k in seg if min(u.distance_to(t),k.distance_to(t))<.10*h and 1.3*h<abs(u.y-k.y)<2*h and (u.x-k.x)*(u.y-k.y)<0]
                bar=[(u,k) for u,k in seg if abs(u.y-k.y)<.03*h and abs(u.y-a.y)<.1*h and abs(min(u.x,k.x)-a.x)<.1*h and .7*h<abs(u.x-k.x)<1.2*h]
                if long and bar:glyph.append(t)
            if not glyph:continue
            m=tag(b,'right') or tag(b,'above')
            val=mm[1];put(m,b,'表面粗糙度',val,[l['text']],f'引线所指表面的粗糙度标注值为{val} μm（原图未注明Ra或Rz）。','微米单位和三笔表面粗糙度符号',unit='μm',display_value=val+' μm')
        for l in T:
            t=l['text'];b=l['b'];h=v.height(b);x,y=v.center(b)
            # Group diameter MAX and depth MAX on same line, vector symbols.
            m=re.fullmatch(r'(\d+\.\d+)\s+MAX\s+(\d+\.\d+)\s+MAX',t)
            if m:
                dd=[q for q in diam if -.05*h<b[0]-q[2]<.6*h and abs(v.center(q)[1]-y)<.2*h]
                dep=[q for q in depth if b[0]<q[0]<b[2] and abs(v.center(q)[1]-y)<.25*h]
                groups=[g for g in T if re.fullmatch(r'\d+\s*[Xx]',g['text']) and .2*h<b[0]-g['b'][2]<2*h and abs(v.center(g['b'])[1]-y)<.25*h]
                if len(dd)==len(dep)==len(groups)==1:
                    g=groups[0];qty=int(re.match(r'\d+',g['text'])[0]);bb=v.union(g['b'],b);num=tag(g['b'],'above')
                    if 1<qty<=100:
                        val=m[1]+' MAX×'+m[2]+' MAX';put(num,bb,'孔',m[1],[g['text'],'Ø'+m[1]+' MAX','深度'+m[2]+' MAX'],f'{qty}处底孔直径不得大于{m[1]} mm，深度不得大于{m[2]} mm。','孔组数量、直径及深度符号、两个MAX文字',quantity=qty,display_value='Ø'+val,limit_mode='max',depth=m[2],depth_limit='max')
                continue
            m=re.fullmatch(r'(\d+\.\d+)\s+([+-]\d+\.\d+)',t)
            if m:
                val,up=m.groups();cs=[c for c in l['chars'] if c['c'].strip()];base=[min(c['bbox'][0] for c in cs[:len(val)]),min(c['bbox'][1] for c in cs[:len(val)]),max(c['bbox'][2] for c in cs[:len(val)]),max(c['bbox'][3] for c in cs[:len(val)])];hh=v.height(base);_,yy=v.center(base)
                dd=[q for q in diam if -.05*hh<base[0]-q[2]<.6*hh and abs(v.center(q)[1]-yy)<.3*hh]
                below=[q for q in T if re.fullmatch(r'[+-]?\d+\.\d+',q['text']) and abs(q['b'][2]-b[2])<.15*hh and .4*hh<v.center(q['b'])[1]-v.center(b)[1]<1.5*hh]
                if len(dd)==len(below)==1:
                    lo=below[0]['text'];bb=v.union(v.union(dd[0],b),below[0]['b']);num=tag(v.union(dd[0],base),'left')
                    if float(up)>=0 and float(lo)<=0:put(num,bb,'直径',val,['Ø'+val,up,lo],f'所指孔直径为{val} mm，上偏差{up} mm，下偏差{lo} mm。','原图直径符号和上下分栏偏差',display_value='Ø'+val,upper_deviation=up,lower_deviation=lo)
                continue
            if re.fullmatch(r'\d+\.\d+',t):
                dep=[q for q in depth if -.08*h<b[0]-q[2]<.60*h and abs(v.center(q)[1]-y)<.3*h]
                if len(dep)==1:
                    bb=v.union(dep[0],b);num=tag(bb,'left')
                    put(num,bb,'深度',t,['深度'+t],f'所指孔深度为{t} mm。','独立深度箭头和原始尺寸文字')
    return audit


def shared_profile_finish(data, lines, source, page=1):
    """Recheck the lower cell AFTER the upper profile has been decoded."""
    import copy,re,fitz
    from pathlib import Path
    rows=data.get("items",[]);audit=[]
    if not source or Path(source).suffix.lower()!=".pdf" or not any(r.get("source_number") for r in rows):return audit
    if not any(r.get("parsed",{}).get("type") in ("线轮廓度","面轮廓度") for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data["image_size_px"][0]/pg.rect.width;sy=data["image_size_px"][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        M,_,_=v.collect(pg);paths=_page_drawings(pg)
        def box(r):return [x/k for x,k in zip(r["bbox_px"],(sx,sy,sx,sy))]
        def safe(r):return not any(r.get(k) for k in ("inspection_confirmed","human_confirmed","manual_override","manual_confirmation"))
        # A stacked frame can share a profile symbol cell over two tolerance
        # rows. The upper row must already be independently decoded as profile;
        # prove the merged left cell and the lower numerical cell before use.
        H,V=v.axis_segments(paths)
        for r in rows[:]:
            p=r['parsed']
            if p.get('type') not in ('距离','长度','待确认') or not r.get('bbox_px') or not safe(r) or not p.get('basic') or not re.fullmatch(r'\d+\.\d+',str(p.get('value',''))):continue
            b=box(r);h=v.height(b);x,y=v.center(b)
            upper=[q for q in rows if q is not r and q.get('bbox_px') and q['parsed'].get('type') in ('线轮廓度','面轮廓度') and .65*h<y-v.center(box(q))[1]<1.7*h and box(q)[0]<b[0]<box(q)[2] and b[2]<=box(q)[2]+.15*h]
            if len(upper)!=1:continue
            q=upper[0];a=box(q);L=a[0];mid=a[3];top=a[1]
            for bot in [k for k in H if abs(k[0]-L)<.12*h and b[2]-.15*h<k[1]<a[2]+.2*h and b[3]-.12*h<k[2]<b[3]+.25*h]:
                R,Y=bot[1],bot[2]
                cols=[k for k in V if abs(k[0]-top)<.13*h and abs(k[1]-Y)<.13*h]
                if not any(abs(k[2]-L)<.12*h for k in cols):continue
                split=[k[2] for k in cols if L+.8*h<k[2]<b[0] and any(abs(seg[0]-k[2])<.12*h and abs(seg[2]-mid)<.12*h and seg[1]>=R-.15*h for seg in H)]
                if len(split)!=1 or not any(abs(k[2]-R)<.12*h and k[0]<mid+.1*h and k[1]>Y-.1*h for k in V):continue
                # The shared symbol is inside the uninterrupted left cell;
                # lower row has no independent datum cell.
                if any(split[0]+.1*h<k[2]<R-.1*h and k[0]<mid+.1*h and k[1]>Y-.1*h for k in V):continue
                n=v.keynum(r.get('source_number'));m=next((m for m in M if v.keynum(m['number'])==n),None)
                if not m:continue
                typ=q['parsed']['type'];val=p['value']
                desc=f'图示轮廓的{typ}公差为{val} mm。'
                parsed=copy.deepcopy(p);parsed.update(type=typ,context='gdt',feature='profile',basic=False,reference=False,datums=[],modifiers=[],unit='mm',display_value=val)
                c=dict(b=b,raw=[str(val)],parsed=parsed,evidence=['上下公差行共享独立轮廓度符号单元格'])
                row=v.update_row(r,m,c,sx,[],'mm');row['description']=row['parsed']['description']=desc
                rows[rows.index(r)]=row;audit.append([row['id'],'共享轮廓度符号末端复核'])
                break
    return audit


def raster_basic_finish(data, lines, source, page=1, *, image=None):
    """Single-cell theoretical dimensions on scan-only PDF pages.
    Use OCR's measured baseline, exact radius/degree glyph and four physical
    border strokes. Require an original-number inspection sheet."""
    import copy,re,math
    from pathlib import Path
    import fitz
    import numpy as np
    from scipy.ndimage import map_coordinates
    rows=data.get('items',[]);audit=[]
    if not source or image is None or Path(source).suffix.lower()!='.pdf' or not any(r.get('source_number') for r in rows):return audit
    with fitz.open(str(source)) as doc:
        if _page_drawings(doc[page-1]):return audit
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return audit
    v=_section_vector_numbered()
    A=_rgb_max(image)<175
    obs=[]
    for l in lines:
        for q in [l]+list(l.get('ocr_alternatives') or []):
            t=re.sub(r'\s+','',str(q.get('text',''))).upper()
            m=re.fullmatch(r'(R|Ø|⌀|Φ|D)?(\d+(?:\.\d+)?)(°)?',t)
            if not m or (m[1] and m[3]) or float(q.get('confidence') or 0)<(.82 if m[1]=='D' else .92):continue
            b=q.get('bbox_px');poly=q.get('polygon_px')
            if not b or not poly or len(poly)!=4:continue
            x,y=v.center(b)
            if not .03*W<x<.94*W or not .04*H<y<.88*H:continue
            if m[1]=='D':
                # D alone is ambiguous. Require an actual slashed ring in
                # the leading quarter of the measured OCR polygon.
                from scipy import ndimage as ndi
                d=np.array(poly[1],float)-poly[0];e=np.array(poly[3],float)-poly[0];ww=np.linalg.norm(d);hh=np.linalg.norm(e)
                if min(ww,hh)<8 or ww<2*hh:continue
                xx,yy=np.meshgrid(np.arange(-.12*hh,min(.35*ww,1.2*hh)),np.arange(-.14*hh,1.15*hh))
                XY=np.array(poly[0])+xx[:,:,None]*d/ww+yy[:,:,None]*e/hh
                z=map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0,mode='constant')>0
                ll,n=ndi.label(z,np.ones((3,3),bool));ring=False
                for i,sl in enumerate(ndi.find_objects(ll),1):
                    c=ll[sl]==i;holes,nc=ndi.label(ndi.binary_fill_holes(c)&~c)
                    pts=[]
                    for j in range(1,nc+1):
                        q0=holes==j
                        if q0.sum()>.018*hh*hh:pts.append((q0.sum(),*ndi.center_of_mass(q0)))
                    if len(pts)==2 and .4<pts[0][0]/pts[1][0]<2.5 and abs(pts[0][1]-pts[1][1])>.08*hh and abs(pts[0][2]-pts[1][2])>.08*hh:ring=True
                if not ring:continue
                t='Ø'+m[2]
            typ='角度' if m[3] else '半径' if m[1]=='R' else '直径' if m[1] else '距离'
            obs.append((typ,m[2],t,list(b),np.array(poly,float),float(q['confidence'])))
    def border(poly):
        d=poly[1]-poly[0];w=np.linalg.norm(d);e=poly[3]-poly[0];h=np.linalg.norm(e)
        if not 12<h<130 or not .75<w/h<7:return False
        d/=w;e/=h
        if abs(np.dot(d,e))>.12:return False
        pad=int(.9*h);xs=np.arange(-pad,w+pad);ys=np.arange(-pad,h+pad)
        xx,yy=np.meshgrid(xs,ys);XY=poly[0]+xx[:,:,None]*d+yy[:,:,None]*e
        tile=map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0,mode='constant')>0
        s=max(1,round(.045*h));n=int(w);k=int(h)
        def strength(a,axis):return float(a.any(axis=axis).mean()) if a.size else 0
        # Border may sit just inside OCR's padded text polygon. It must
        # surround the scalar on all four sides, not a frame subcell.
        top=[i for i in range(max(s,pad-int(.60*h)),pad+int(.12*h)) if strength(tile[i-s:i+s+1,pad:pad+n],0)>.86]
        bot=[i for i in range(pad+k-int(.12*h),min(tile.shape[0]-s,pad+k+int(.60*h))) if strength(tile[i-s:i+s+1,pad:pad+n],0)>.86]
        left=[i for i in range(max(s,pad-int(.60*h)),pad+int(.12*h)) if strength(tile[pad:pad+k,i-s:i+s+1],1)>.86]
        right=[i for i in range(pad+n-int(.12*h),min(tile.shape[1]-s,pad+n+int(.60*h))) if strength(tile[pad:pad+k,i-s:i+s+1],1)>.86]
        for y in top:
            for Y in bot:
                for x in left:
                    for X in right:
                        if min(strength(tile[y-s:y+s+1,x:X+1],0),strength(tile[Y-s:Y+s+1,x:X+1],0),strength(tile[y:Y+1,x-s:x+s+1],1),strength(tile[y:Y+1,X-s:X+s+1],1))<.85:continue
                        ins=tile[y+2*s:Y-2*s,x+2*s:X-2*s]
                        if not ins.size or not .01<ins.mean()<.5 or (ins.mean(axis=0)>.85).any() or (ins.mean(axis=1)>.85).any():continue
                        return True
        return False
    seen=[]
    for typ,val,t,b,poly,c in sorted(obs,key=lambda q:q[-1],reverse=True):
        if any(typ==T and val==V and v.overlap(b,B)>.65 for T,V,B in seen):continue
        seen.append((typ,val,b))
        # OCR quadrilateral may be slightly skewed relative to a printed
        # box. Small angle correction around the same measured center only.
        center=poly.mean(axis=0)
        def turned(deg):
            t=math.radians(deg);R=np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])
            return (poly-center)@R.T+center
        if not any(border(turned(deg)) for deg in (0,-4,4,-8,8)):continue
        hits=[r for r in rows if r.get('bbox_px') and v.overlap(r['bbox_px'],b)>.58 and v.numkey(str(r['parsed'].get('value','')).strip('ØR°'))==v.numkey(val)]
        if len(hits)>1:continue
        old=hits[0] if hits else None
        if old:
            p=old['parsed']
            if old.get('source_number') or any(old.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')) or p.get('reference') or p.get('fit') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None or p.get('type')!=typ:continue
        elif any(r.get('bbox_px') and v.overlap(r['bbox_px'],b)>.45 for r in rows):continue
        # A separate count immediately to the left of a horizontal box
        # belongs to it only if explicitly printed.
        qty=1
        if old:qty=old['parsed'].get('quantity') or 1
        h=min(b[2]-b[0],b[3]-b[1]);x,y=v.center(b)
        if abs(poly[1,1]-poly[0,1])<.15*h:
            g=[l for l in lines if (m:=re.fullmatch(r'(\d+)\s*[xX×]',str(l.get('text','')).strip())) and l.get('bbox_px') and 0<b[0]-l['bbox_px'][2]<1.1*h and abs(y-v.center(l['bbox_px'])[1])<.4*h and float(l.get('confidence') or 0)>.85]
            if len(g)==1:qty=int(re.match(r'\d+',g[0]['text'])[0])
        if old and old['parsed'].get('basic') and old['parsed'].get('quantity')==qty:continue
        p=copy.deepcopy(old['parsed']) if old else dict(type=typ,value=val,quantity=qty,reference=False,fit=None,upper_deviation=None,lower_deviation=None,lower_limit=None,upper_limit=None,limit_mode=None,datums=[],modifiers=[],through=False,context='dimension',status='review')
        p.update(basic=True,quantity=qty,unit='°' if typ=='角度' else 'mm',display_value=t)
        desc=f'图示'+(f'{qty}处' if qty>1 else '')+f'理论正确{typ}为{val}'+('°' if typ=='角度' else ' mm')+'。'
        if old:
            old['parsed']=p;old['original_parsed']=copy.deepcopy(p);old['description']=p['description']=desc;old.setdefault('evidence',{})['raster_basic_finish']={'ocr':t,'rule':'四边闭合矩形和实际OCR基线'};row=old
        else:
            c=dict(b=b,raw=[t],parsed=p,evidence=['扫描图独立闭合单格框及完整符号读数']);row=v.update_row(None,None,c,1,[],p['unit']);row['description']=row['parsed']['description']=desc;rows.append(row)
        audit.append([row['id'],'扫描理论正确尺寸'])
    return audit


def detail_extent_finish(data, lines, source, page=1):
    """Original-PDF evidence: explicit detail repetitions, closed rectangular
    features, dimension arrows and unclaimed inspection diamonds. No answers."""
    import re, math, copy, fitz
    from pathlib import Path
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not any(r.get('source_number') for r in rows):return audit
    if not any(r.get('parsed',{}).get('type') in ('距离','位置度','表面粗糙度') for r in rows):return audit
    v=_section_vector_numbered()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if pg.rotation or abs(sx/sy-1)>.02:return audit
        M,_,T=v.collect(pg)
        if not M:return audit
        paths=_page_drawings(pg);H,V=v.axis_segments(paths)
        _,ar=arrow_paths(pg,list(pg.rect))
        # Axis-aligned contour strokes (thicker than extension lines).
        strong=[(a['width'],i[1],i[2]) for a in paths if a.get('type')=='s' and a.get('width') and a['width']>.65 for i in a['items'] if i[0]=='l']
        def box(r):return [x/k for x,k in zip(r['bbox_px'],(sx,sy,sx,sy))]
        def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
        def change(r,why,desc,**kw):
            p=r['parsed'];old=copy.deepcopy(p);p.update(**kw,description=desc);r['description']=desc
            if old!=p:
                r.setdefault('evidence',{})['detail_extent_finish']={'reason':why,'previous':old}
                audit.append([r['id'],why])
        detail=[]
        for t in T:
            if not re.fullmatch(r'DETAIL\s+[A-Z]',t['text'],re.I):continue
            b=t['b'];h=v.height(b);x,y=v.center(b)
            qty=[(q,int(m[1])) for q in T if (m:=re.match(r'(\d+)\s+PLACES\s*[;,:]',q['text'],re.I)) and 0<v.center(q['b'])[1]-y<2*h and abs(v.center(q['b'])[0]-x)<1.5*h]
            detail.append((t,qty[0][1] if len(qty)==1 else None))
        # A unique nearby DETAIL label and its explicit PLACES count. Only
        # position frames whose leader ends within that detail's region.
        for r in rows:
            p=r.get('parsed',{})
            if not r.get('bbox_px') or not safe(r):continue
            b=box(r);h=v.height(b);x,y=v.center(b)
            if h<=0:continue
            if p.get('type')=='位置度' and p.get('quantity')==1 and r.get('source_number'):
                candidates=sorted((math.hypot((v.center(t['b'])[0]-x),v.center(t['b'])[1]-y),t['text'],q,t['b']) for t,q in detail if 0<v.center(t['b'])[1]-y<26*h and abs(v.center(t['b'])[0]-x)<20*h)
                if candidates and candidates[0][2] and (len(candidates)==1 or candidates[1][0]>1.30*candidates[0][0]):
                    _,name,q,_=candidates[0]
                    if 1<q<=100:
                        desc=r.get('description') or p.get('description','')
                        desc=re.sub(r'图示1处特征',f'{name[-1]}局部放大图中{q}处所示特征',desc)
                        if str(q)+'处' not in desc:desc=f'{name[-1]}局部放大图中共{q}处适用：'+desc
                        change(r,'局部图标题的明确PLACES数量',desc,quantity=q)
            # Existing, unnumbered roughness annotation: only a unique free
            # diamond on the same text line, and not shared by another row.
            if p.get('type')=='表面粗糙度' and not r.get('source_number') and re.match(r'R[az]\s*\d',str(p.get('value','')),re.I):
                tags=[m for m in M if m['shape']=='diamond' and 0<m['b'][0]-b[2]<1.1*h and abs(v.center(m['b'])[1]-y)<.30*h and not any(v.keynum(a.get('source_number'))==v.keynum(m['number']) for a in rows)]
                if len(tags)==1:
                    m=tags[0]
                    if sum(1 for a in rows if a.get('bbox_px') and v.gap(box(a),m['b'])<1.1*h and abs(v.center(box(a))[1]-v.center(m['b'])[1])<.3*h and a.get('parsed',{}).get('type')=='表面粗糙度')==1:
                        desc=r.get('description') or p.get('description')
                        c=dict(b=b,raw=r.get('raw_texts') or [str(p['value'])],parsed=p,evidence=['同一标注行的闭合原检验菱形框'])
                        new=v.update_row(r,m,c,sx,[],p.get('unit') or 'μm');new['description']=new['parsed']['description']=desc
                        rows[rows.index(r)]=new;audit.append([new['id'],'粗糙度原检验编号'])
            if p.get('type')!='距离' or not r.get('source_number') or p.get('reference') or p.get('basic'):continue
            # Opposite filled arrow tips on the same dimension line, attached
            # to the text by a short continuous line or vertical stem.
            pairs=[]
            for i,(a,d,_) in enumerate(ar):
                for k in (0,1):
                    z=1-k
                    if abs(d[k])<.99:continue
                    if k==0 and (abs(a[1]-y)>.18*h or not b[0]-18*h<a[0]<b[2]+18*h):continue
                    if k==1 and (abs(a[0]-x)>.18*h or not b[3]<a[1]<b[3]+18*h):continue
                    for c,e,_ in ar[i+1:]:
                        if abs(e[k]+d[k])>.02 or abs(a[z]-c[z])>.04*h:continue
                        if not .09*h<abs(a[k]-c[k])<5*h:continue
                        lo,hi=sorted((float(a[k]),float(c[k])));at=float(a[z])
                        ll=H if k==0 else V
                        near=min(abs(lo-b[2 if k==0 else 3]),abs(hi-b[0 if k==0 else 1]))
                        if k==0:
                            if lo>b[2]:connected=any(abs(t-at)<.04*h and b[2]-.1*h<L<b[2]+.55*h and R>lo-.65*h for L,R,t in ll)
                            elif hi<b[0]:connected=any(abs(t-at)<.04*h and b[0]-.55*h<R<b[0]+.1*h and L<hi+.65*h for L,R,t in ll)
                            else:connected=False
                        else:connected=any(abs(t-at)<.04*h and b[3]-.1*h<L<b[3]+.55*h and R>lo-.65*h for L,R,t in ll)
                        if connected:pairs.append((k,lo,hi,at))
            pairs=list(set(pairs))
            if len(pairs)!=1:continue
            k,lo,hi,at=pairs[0]
            # Two extensions carry the dimension to a shared closed rectangle.
            ext=V if k==0 else H;cross=H if k==0 else V
            endpoints=[]
            for L,R,t in ext:
                if abs(t-lo)>.04*h or not L-.45*h<at<R+.45*h:continue
                for l,u,w in ext:
                    if abs(w-hi)>.04*h or not l-.45*h<at<u+.45*h:continue
                    for E,F in ((L,l),(R,u)):
                        if abs(E-F)<.5*h and abs(E-at)>1*h:endpoints.append((E+F)/2)
            rect=[]
            for E in endpoints:
                c=[at2 for L,R,at2 in cross if abs(L-lo)<.07*h and abs(R-hi)<.07*h and abs(at2-E)<4*h and abs(at2-at)>1*h]
                for a in c:
                    for z in c:
                        if not .5*(hi-lo)<abs(a-z)<2*(hi-lo):continue
                        if all(any(abs(float(u[k])-w)<.06*h and abs(float(t[k])-w)<.06*h and min(u[1-k],t[1-k])<=min(a,z)+.06*h and max(u[1-k],t[1-k])>=max(a,z)-.06*h for _,u,t in strong) for w in (lo,hi)):
                            rect.append((a,z))
            val=str(p.get('value'));desc=r.get('description') or p.get('description','')
            if rect:
                typ='宽度' if k==0 else '高度'
                change(r,'尺寸箭头和延伸线对应同一矩形轮廓的两边',desc.replace('所标注的距离','方形区域的横向宽度' if k==0 else '方形区域的竖向高度'),type=typ)
                continue
            if k!=0:continue
            # Explicit MAX axial dimension with a pair of horizontal arrows
            # in a named detail; do not infer a maximum from its magnitude.
            if p.get('limit_mode')=='max' and re.search(r'局部放大图',desc) and hi-lo<.45*h:
                change(r,'局部剖面轴向双箭头及原文MAX',desc.replace('所示距离','所示轴向长度'),type='长度')
                continue
            # Groove-bottom width: both extensions trace to the endpoints of
            # a short thick horizontal contour, with upward sides at both ends.
            if not p.get('upper_deviation') or not re.search(r'局部放大图',desc):continue
            for _,u,t in strong:
                L,R=sorted((u.x,t.x));Y=(u.y+t.y)/2
                if abs(u.y-t.y)>.04*h or abs(L-lo)>.06*h or abs(R-hi)>.06*h or not 1*h<abs(Y-at)<26*h:continue
                if not any(abs(E-Y)<3*h for E in endpoints):continue
                def rising(w):
                    return any(any(abs(a.x-w)<.06*h and abs(a.y-Y)<.06*h and c.y<Y-.3*h for a,c in ((i,j),(j,i))) for _,i,j in strong)
                if rising(lo) and rising(hi):
                    change(r,'双尺寸界线对应槽底短边及两侧轮廓',desc.replace('所标注的距离','槽底宽度'),type='宽度')
                    break
    return audit


def description_context_finish(data, lines, source, page=1):
    """Description-only enrichment from independent PDF text and nearby
    printed callouts. Never read evaluation truth or change structured fields."""
    import re,fitz
    from pathlib import Path
    rows=data.get('items',[]);audit=[]
    if not source or Path(source).suffix.lower()!='.pdf' or not any(r.get('source_number') for r in rows):return audit
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation or not _page_drawings(pg):return audit
        sx=data['image_size_px'][0]/pg.rect.width;sy=data['image_size_px'][1]/pg.rect.height
        if abs(sx/sy-1)>.02:return audit
        def box(r):return [x/k for x,k in zip(r['bbox_px'],[sx,sy,sx,sy])]
        def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
        T=[]
        for block in pg.get_text('dict')['blocks']:
            for l in block.get('lines',[]):
                ss=''.join(s['text'] for s in l['spans']).strip()
                T.append((ss,list(l['bbox'])))
        labels=[]
        for t,b in T:
            m=re.fullmatch(r'(DETAIL|SECTION|VIEW)\s+([A-Z](?:\s*-\s*[A-Z])?)',t,re.I)
            if m:labels.append((m[2].replace(' ','' )+{'DETAIL':'局部放大图','SECTION':'剖视图','VIEW':'向视图'}[m[1].upper()],b))
        vr=re.compile(r'[A-Z](?:-[A-Z])?\s*(?:局部(?:放大)?图|局部(?:放大)?剖视图|剖视图|向视图)中')
        for r in rows:
            p=r.get('parsed',{});old=r.get('description') or p.get('description')
            if not old or not r.get('bbox_px') or not safe(r):continue
            b=box(r);h=b[3]-b[1];x=(b[0]+b[2])/2;y=(b[1]+b[3])/2
            if h<=0:continue
            d=old;why=[];typ=p.get('type');qty=p.get('quantity')
            # An explicit two-line assembly note above its stacked frames.
            note=False
            if typ in ('面轮廓度','线轮廓度'):
                for t,q in T:
                    if t.upper()!='VOLUTE AFTER':continue
                    if any(u.upper()=='INSERT ASSEMBLED' and abs(k[0]-q[0])<.2*h and abs(k[1]-q[3])<.2*h and -.2*h<b[1]-k[3]<1.4*h and abs(b[0]-q[0])<.2*h for u,k in T):
                        note=True;break
                if note:
                    d=re.sub(r'^(图示轮廓|所指轮廓|图中轮廓)', '嵌件装配后的涡壳轮廓',d)
                    why.append('原PDF装配状态文字')
            # A single labelled view on a compact extracted sheet is a
            # stronger context than a nearest-label guess on a full drawing.
            if not note and len(labels)==1 and max(pg.rect.width,pg.rect.height)<1200:
                name,q=labels[0]
                if b[3]<q[1]+h and not re.search(r'装配后|装配状态',d) and not vr.search(d):
                    d=re.sub(r'^(图中|图示|该图中)', '',d)
                    d=name+'中'+d;why.append('独立标注视图标题')
            # Retain explicit group quantity even if the earlier sentence
            # omitted it. Do not duplicate existing numbers in prose.
            if isinstance(qty,int) and qty>1 and typ in ('半径','直径','长度','宽度','高度','厚度','距离','角度') and not re.search(r'(?:\d+|[二两三四五六七八九十]+)\s*处',d):
                if typ=='半径':d=re.sub(r'(圆弧半径|圆角半径)',lambda m:f'{qty}处'+m[0],d,count=1)
                elif typ=='直径':d=re.sub(r'圆形轮廓的直径',f'{qty}处圆形轮廓的直径',d,count=1)
                if not re.search(r'(?:\d+|[二两三四五六七八九十]+)\s*处',d):d=f'共{qty}处，'+d
                why.append('描述补全已识别数量')
            # GDT box directly below a diameter label, or a depth glyph in
            # a stacked diameter/depth callout. Require left alignment and
            # unique close neighbor, not merely a similar number.
            if typ in ('圆跳动','深度') and not re.search(r'Ø\d|直径\s*\d',d):
                opts=[]
                for other in rows:
                    op=other.get('parsed',{})
                    if op.get('type')!='直径' or op.get('basic') or op.get('reference') or not other.get('bbox_px'):continue
                    q=box(other);qh=q[3]-q[1];gap=b[1]-q[3]
                    if not -.40*h<gap<.45*h or not -.55*h<b[0]-q[0]<1.1*h:continue
                    if min(b[2],q[2])-max(b[0],q[0])<.65*min(b[2]-b[0],q[2]-q[0]):continue
                    if not re.fullmatch(r'\d+(?:\.\d+)?',str(op.get('value',''))):continue
                    opts.append(op)
                if len(opts)==1:
                    val=str(opts[0]['value']);before=d
                    if typ=='圆跳动':d=re.sub(r'所指圆形轮廓|图示圆形轮廓',f'直径{val} mm的圆柱面',d,count=1)
                    elif typ=='深度':d=d.replace('所指孔深度',f'直径{val} mm的孔深度')
                    if d!=before:why.append('上下紧邻的直径与公差框/深度标注')
            if typ=='直径' and p.get('basic') and not re.search('检验直径|GAGE',d):
                gs=[t for t,q in T if t.upper()=='GAGE' and abs((q[0]+q[2])/2-x)<.65*h and -.1*h<q[1]-b[3]<3*h]
                if len(gs)==1:
                    d=d.replace('理论正确直径','理论正确检验直径（GAGE）');why.append('原PDF紧邻GAGE文字')
            if d!=old:
                r['description']=d;p['description']=d
                r.setdefault('evidence',{})['description_context_finish']={'reason':why,'previous':old}
                audit.append([r['id'],why])
    return audit


def raster_callout_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Recover complete local OCR callouts with physical scan evidence.
    Restrict to image-based numbered sheets; never consult reference answers."""
    import copy, math, re
    import fitz
    from scipy import ndimage as ndi
    from pathlib import Path
    if image is None or not source or not markers:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images():return []
            if _page_drawings(pg):
                # A raster drawing can carry vector inspection overlays.
                if pg.get_text().strip() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
    elif ext not in ('.tif','.tiff'):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    rows=data.get('items',[]); audit=[]
    A=np.asarray(image.convert('L'))<165
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def overlap(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def union(a,b):return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    def tile(b,pad=0.0):
        x,y,X,Y=b;h=min(X-x,Y-y)
        q=A[max(0,int(y-pad*h)):min(H,int(Y+pad*h+1)),max(0,int(x-pad*h)):min(W,int(X+pad*h+1))]
        if Y-y>X-x:q=np.rot90(q,1)
        return q,h
    def diameter_ring(b):
        # Both orientations of a vertical label are possible. The glyph
        # must be at an end of the actual label, not merely in nearby text.
        q,h=tile(b,.7)
        if h<15 or not q.size:return False
        for tile_ in (q[:,:int(2.1*h)],q[:,-int(2.1*h):]):
            for a in (tile_,ndi.binary_closing(tile_,np.ones((2,2),bool))):
                labels,n=ndi.label(a,np.ones((3,3),bool))
                hs=[]
                for i,sl in enumerate(ndi.find_objects(labels),1):
                    if sl is None:continue
                    comp=labels[sl]==i
                    holes,k=ndi.label(ndi.binary_fill_holes(comp)&~comp)
                    for hidx in range(1,k+1):
                        m=holes==hidx;area=m.sum()
                        if not .012*h*h<area<.4*h*h:continue
                        y,x=ndi.center_of_mass(m);hs.append((i,area,x+sl[1].start,y+sl[0].start))
                for i,(p,n,x,y) in enumerate(hs):
                    for P,m,X,Y in hs[i+1:]:
                        if p==P and .5<n/m<2 and .08*h<abs(x-X)<.55*h and .08*h<abs(y-Y)<.55*h:return True
        return False
    def underline(b):
        q,h=tile(b,.65)
        return q.size and np.max(q.sum(axis=1))>.75*max(b[2]-b[0],b[3]-b[1])
    def marker(b):
        h=min(b[2]-b[0],b[3]-b[1]);x,y=center(b);opts=[]
        for m in markers:
            q=m.get('bbox_px')
            if not q or m.get('number') is None:continue
            s=max(h,min(q[2]-q[0],q[3]-q[1]));g=gap(b,q)
            if g<1.4*s and overlap(b,q)<.15:opts.append((g/s,m))
        opts.sort(key=lambda t:t[0])
        return opts[0][1] if opts and (len(opts)==1 or opts[1][0]-opts[0][0]>.35) else None
    obs=[]
    for l in lines:
        if not l.get('ocr_pass'):continue
        for q in [l]+list(l.get('ocr_alternatives') or []):
            b=q.get('bbox_px');t=re.sub(r'\s+','',str(q.get('text',''))).replace('−','-')
            if not b or len(b)!=4 or float(q.get('confidence') or 0)<.78:continue
            x,y=center(b)
            if .025*W<x<.96*W and .025*H<y<.85*H:obs.append((t,list(b),float(q['confidence']),l))
    def put(b,t,typ,val,why,*,up=None,lo=None,fit=None,angle=None,number=None,allow_new=False,description=None,relocate=False):
        matches=[r for r in rows if r.get('bbox_px') and overlap(b,r['bbox_px'])>.55]
        if len(matches)>1 or any(not safe(r) for r in matches):return
        old=matches[0] if matches else None
        mk=number or marker(b);n=str(mk['number']) if mk else None
        if old and old.get('source_number'):n=str(old['source_number'])
        owners=[r for r in rows if n and str(r.get('source_number'))==n and r is not old]
        if owners:
            # A fully read callout and its adjacent physical inspection tag
            # can displace a distant tentative link, but never a confirmed one.
            if not relocate or old or len(owners)!=1 or not mk or not safe(owners[0]):return
            owner=owners[0];q=mk['bbox_px'];s=max(q[2]-q[0],q[3]-q[1])
            if not owner.get('bbox_px') or gap(owner['bbox_px'],q)<2.5*s or gap(b,q)>.6*s:return
        if not old and not (allow_new and mk):return
        p=copy.deepcopy(old.get('parsed',{})) if old else {}
        if old and old.get('evidence',{}).get('raster_callout_finish'):return
        if old and p.get('type') not in ('距离','长度','宽度','高度','厚度','待确认',typ):return
        if old and p.get('type')==typ and str(p.get('value'))==val and p.get('upper_deviation')==up and p.get('lower_deviation')==lo and p.get('fit')==fit:return
        disp=val+'×'+angle+'°' if angle else 'Ø'+val if typ=='直径' else val
        desc=description or (f'图示倒角为{val} mm×{angle}°' if angle else f'图示{typ}为{disp} mm')+(f'，采用{fit}公差带' if fit else '')+(f'，上偏差为{up} mm，下偏差为{lo} mm' if up is not None and lo is not None else '')+'。'
        p.update(type=typ,value=val,quantity=1,display_value=disp,unit='mm',reference=False,basic=False,upper_deviation=up,lower_deviation=lo,upper_limit=None,lower_limit=None,limit_mode=None,fit=fit,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=t,normalized_text=t)
        if angle:p['angle']=angle
        row=copy.deepcopy(old) if old else {}
        row.update(id=row.get('id') or f'RC-{round(b[0])}-{round(b[1])}',parsed=p,original_parsed=copy.deepcopy(p),bbox_px=b,bbox_scope='whole_annotation',raw_texts=[t],description=desc,source_number=n,number=n,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why])
        row.setdefault('evidence',{})['raster_callout_finish']={'ocr':t,'rule':why,'previous':copy.deepcopy(old.get('parsed')) if old else None}
        if mk and n==str(mk['number']):row['evidence']['numbering']={'number':n,'bbox_px':mk['bbox_px'],'shape':mk.get('shape'),'status':'proposed_link','needs_review':True}
        if owners:
            owner=owners[0]
            owner.setdefault('evidence',{})['released_tentative_number']=n
            owner['evidence'].pop('numbering',None)
            for key in ('number','source_number','suggested_new_number','display_number','number_kind'):
                owner[key]=None
            owner['draw_new']=False
        if old:rows[rows.index(old)]=row
        else:rows.append(row)
        audit.append([row['id'],why])
    num=r'\d+(?:\.\d+)?'
    for t,b,c,l in sorted(obs,key=lambda x:x[2],reverse=True):
        m=re.fullmatch(r'[Ø⌀Φ@QD&①]?('+num+r')±('+num+r')',t)
        if m and c>=.92 and float(m[2])>0 and diameter_ring(b):
            # Do not accept a partial tolerance when the different OCR
            # passes disagree about the final numeric digit.
            reads=[]
            for rr in [l]+list(l.get('ocr_alternatives') or []):
                t0=re.sub(r'\s+','',str(rr.get('text','')))
                mm=re.fullmatch(r'[Ø⌀Φ@QD&①]?('+num+r')±('+num+r')',t0)
                if mm and float(rr.get('confidence') or 0)>=.8:reads.append((mm.groups(),rr.get('ocr_pass')))
            if len(set(g for g,k in reads))>1 and len({k for g,k in reads if g==m.groups()})<2:continue
            put(b,t,'直径',m[1],'扫描圆环斜线符号与完整带公差数值',up='+'+m[2],lo='-'+m[2])
        m=re.fullmatch(r'[Ø⌀Φ@Q&D①]?('+num+r')([fhH]\d{1,2})\(?',t)
        if m and c>=.8 and diameter_ring(b) and b[3]-b[1]>2*(b[2]-b[0]):
            h=b[2]-b[0]
            dev=[]
            for a,q,k,_ in obs:
                if k<.95 or not re.fullmatch(r'[+-]'+num,a) or not -.2*h<b[1]-q[3]<1.2*h or abs(center(q)[0]-center(b)[0])>.8*h:continue
                if not any(a==u and overlap(q,v)>.7 for u,v in dev):dev.append((a,q))
            if len(dev)==2 and dev[0][0]!=dev[1][0]:
                dev.sort(key=lambda x:float(x[0]),reverse=True)
                full=union(union(b,dev[0][1]),dev[1][1])
                put(full,t+' '+dev[0][0]+' '+dev[1][0],'直径',m[1],'直径像素符号、配合公差带和两项独立偏差',up=dev[0][0],lo=dev[1][0],fit=m[2])
        m=re.fullmatch(r'('+num+r')±('+num+r')[xX×]('+num+r')°',t)
        if m and c>=.92 and underline(b):
            put(b,t,'倒角',m[1],'完整倒角OCR复读与标注基准线',up='+'+m[2],lo='-'+m[2],angle=m[3],allow_new=True,relocate=True)
    # A stacked zero above a negative deviation and a small degree
    # glyph must both exist in the original pixels, even when OCR reads
    # the degree as 0 or 9. The nominal and lower deviation are read,
    # never derived from conventional chamfer dimensions.
    for t,b,c,l in obs:
        m=re.fullmatch(r'('+num+r')-('+num+r')[xX×]('+num+r')(?:°|0|9)?',t)
        if not m or c<.82 or not underline(b) or 'ocr_alternatives' not in l:continue
        # Use the independently read complete angle, rather than a stray
        # terminal OCR digit that could otherwise be part of the angle.
        alts=[]
        for q in l.get('ocr_alternatives',[]):
            z=re.sub(r'\s+','',str(q.get('text','')))
            mm=re.fullmatch(r'('+num+r')-('+num+r')[xX×]('+num+r')°?',z)
            if mm and float(q.get('confidence') or 0)>.75:alts.append(mm.groups())
        if not alts or len(set(alts))!=1:continue
        val,dev,ang=alts[0]
        if not (t.startswith(val+'-'+dev) and re.search(r'[xX×]'+re.escape(ang)+r'[°09]?$',t)):continue
        q,h=tile(b);lab,n=ndi.label(q,np.ones((3,3),bool));loops=[]
        for i,sl in enumerate(ndi.find_objects(lab),1):
            if sl is None:continue
            comp=lab[sl]==i;hh,ww=comp.shape
            if ndi.label(ndi.binary_fill_holes(comp)&~comp)[1]!=1:continue
            loops.append((sl[1].start+ww/2,sl[0].start+hh/2,ww,hh))
        zs=[(x,y,w,k) for x,y,w,k in loops if .14*q.shape[1]<x<.48*q.shape[1] and .06*h<w<.26*h and .18*h<k<.40*h and .22<w/k<.8]
        stacked=any(abs(x-X)<.10*h and .20*h<Y-y<.50*h for x,y,w,k in zs for X,Y,W_,K in zs)
        deg=any(x>.80*q.shape[1] and .08*h<w<.30*h and .08*h<k<.30*h and .7<w/k<1.45 for x,y,w,k in loops)
        if stacked and deg:
            put(b,t,'倒角',val,'两次OCR复读、实际上下叠置零字形及角度圆圈',up='0',lo='-'+dev,angle=ang,allow_new=True,relocate=True)
    return audit


def raster_note_finish(data, lines, source, page=1, *, image=None):
    """Read explicitly printed bilingual dimensional notes and ISO edge symbols.
    Restrict to raster pages and use no evaluation data or filename rules."""
    import copy, re, math
    import fitz
    from pathlib import Path
    from scipy import ndimage as ndi
    if image is None or not source:return []
    if Path(source).suffix.lower()=='.pdf':
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images():return []
            if _page_drawings(pg) and (pg.get_text().strip() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info())):return []
    elif Path(source).suffix.lower() not in ('.tif','.tiff'):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    A=np.asarray(image.convert('L'))<165
    rows=data.get('items',[]);audit=[]
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def overlap(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    obs=[]
    for l in lines:
        b=l.get('bbox_px');t=re.sub(r'\s+','',str(l.get('text',''))).replace('−','-').replace('，',',')
        if not l.get('ocr_pass') or not b or float(l.get('confidence') or 0)<.90:continue
        if not .025*W<ctr(b)[0]<.96*W or not .025*H<ctr(b)[1]<.88*H:continue
        obs.append((t,list(b)))
    def add(t,b,typ,val,desc,why,unit='mm'):
        b=list(map(float,b))
        for r in rows:
            p=r.get('parsed',{});q=r.get('bbox_px')
            if not q:continue
            if p.get('type')==typ and str(p.get('value','')).replace(' ','')==val.replace(' ','') and (gap(b,q)<2*min(b[2]-b[0],b[3]-b[1]) or typ=='边缘要求'):return
            if overlap(b,q)>.65:return
        p=dict(type=typ,value=val,display_value=val,quantity=1,unit=unit,reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=t,normalized_text=t)
        rid=f'RN-{round(b[0])}-{round(b[1])}-{typ}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=b,bbox_scope='whole_annotation',raw_texts=[t],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'raster_note_finish':{'ocr':t,'rule':why}}))
        audit.append([rid,why])
    N=r'(\d+(?:\.\d+)?)'
    # An explicit bilingual inscription with height interval, protrusion
    # and recess, all read independently. Keep separate physical text boxes.
    for t,b in obs:
        m=re.fullmatch(r'Schrifthoehe'+N+r'mmbis'+N+r'mm,?',t,re.I)
        if not m:continue
        h=min(b[2]-b[0],b[3]-b[1])
        close=[(u,q) for u,q in obs if gap(b,q)<6*h]
        raised=[(u,q,k[1]) for u,q in close if (k:=re.fullmatch(N+r'mmerhaben',u,re.I))]
        recessed=[(u,q,k[1]) for u,q in close if (k:=re.fullmatch(r'Schriftfeld'+N+r'mmvertieft',u,re.I))]
        if len(raised)!=1 or len(recessed)!=1:continue
        u,q,a=raised[0];v,r,c=recessed[0]
        en=next(((z,k) for z,k in close if re.fullmatch(re.escape(m[1])+r'mmto'+re.escape(m[2])+r'mm,'+re.escape(a)+r'mmraised',z,re.I)),None)
        if en is None or not any(re.fullmatch(r'Letteringzone'+re.escape(c)+r'mmrecessed',z,re.I) for z,k in close) or not any(z.lower()=='characterheight' for z,k in close):continue
        why='德文与英文独立标识说明数值一致'
        add(t,b,'字符高度',m[1]+'–'+m[2],f'标识字符的高度为{m[1]}～{m[2]} mm。',why)
        add(u,q,'凸出高度',a,f'标识字符的凸出高度为{a} mm。',why)
        add(v,r,'凹入深度',c,f'标识区域凹入表面的深度为{c} mm。',why)
    for t,b in obs:
        m=re.fullmatch(r'WahlweiseR'+N+r'max\.?oder'+N+r'max\.?[xX×]'+N+r'°',t,re.I)
        if not m:continue
        h=min(b[2]-b[0],b[3]-b[1])
        if not any(gap(b,q)<2*h and re.fullmatch(r'OptionalR'+re.escape(m[1])+r'max\.?or'+re.escape(m[2])+r'max\.?[xX×]'+re.escape(m[3])+r'°?',u,re.I) for u,q in obs):continue
        val=f'R{m[1]} max / {m[2]} max×{m[3]}°'
        add(t,b,'倒角或圆角',val,f'所指边缘可采用最大{m[1]} mm圆角，或最大{m[2]} mm的{m[3]}°倒角。','英德双语二选一说明一致')
    # General edge note: detect L-shaped symbol, separate below-line,
    # and an actual horizontal minus-stroke. Context must be the general
    # roughness/auxiliary note group, not a local dimension.
    def runs(a):
        idx=np.flatnonzero(np.r_[False,a,False][1:]!=np.r_[False,a,False][:-1])
        return zip(idx[::2],idx[1::2])
    def edge(b):
        x,y,X,Y=b;h=Y-y
        if not 12<h<100 or X-x<h:return None
        ox=max(0,int(x-1.5*h));oy=max(0,int(y-1.2*h));q=A[oy:min(H,int(Y+1.2*h)),ox:min(W,int(X+.5*h))]
        if q.size==0:return None
        hor=[(i+oy,a+ox,z+ox) for i in range(q.shape[0]) for a,z in runs(q[i]) if z-a>.90*h and Y-.10*h<i+oy<Y+.55*h]
        ver=[(i+ox,a+oy,z+oy) for i in range(q.shape[1]) for a,z in runs(q[:,i]) if z-a>.9*h and x-.8*h<i+ox<x+.20*h]
        for vx,vy,vY in ver:
            first=[(hy,hx,hX) for hy,hx,hX in hor if abs(hy-vY)<.14*h and abs(hx-vx)<.13*h]
            for hy,hx,hX in first:
                if not any(.13*h<yy-hy<.35*h and xx<vx-.09*h and abs(XX-hX)<.25*h for yy,xx,XX in hor):continue
                labels,n=ndi.label(q,np.ones((3,3),bool))
                for sl in ndi.find_objects(labels):
                    if sl is None:continue
                    xx,yy=sl[1].start+ox,sl[0].start+oy;ww,hh=sl[1].stop-sl[1].start,sl[0].stop-sl[0].start
                    if .05*h<xx-vx<.65*h and .1*h<yy-y<.65*h and .10*h<ww<.34*h and hh<=.10*h:
                        return [min(x,vx),min(y,vy),max(X,hX),max(Y,hy)]
        return None
    for t,b in obs:
        m=re.fullmatch(r'\[?-?0\.(\d+)',t)
        if not m:continue
        h=b[3]-b[1];x,y=ctr(b)
        rough=[(u,q) for u,q in obs if re.search(r'Rz\d+(?:\.\d+)?',u,re.I) and -.8*h<y-ctr(q)[1]<2*h and 0<x-ctr(q)[0]<30*h]
        aux=any(re.search('AUXILIARYDIMENSION',u,re.I) and gap(b,q)<5*h for u,q in obs)
        if not rough and not aux:continue
        box=edge(b)
        if box is None:continue
        val='-0.'+m[1]
        add(t,box,'边缘要求',val,f'未单独说明的边缘采用图示{val} mm边缘要求。','一般标注组内实际L形边缘符号、下方引线及负号像素')
        # A complete Rz25 in the same general symbol group is the
        # leftmost roughness specification; independent alternatives
        # to its right are not duplicate general roughness.
        candidates=[(u,q) for u,q in rough if re.fullmatch(r'Rz\d+(?:\.\d+)?',u,re.I)]
        if candidates:
            u,q=min(candidates,key=lambda a:a[1][0])
            if len(candidates)>=2 and not any(r.get('parsed',{}).get('type')=='表面粗糙度' and r.get('bbox_px') and overlap(r['bbox_px'],q)>.45 for r in rows):
                z=re.fullmatch(r'Rz'+N,u,re.I)
                if z:add(u,q,'表面粗糙度','Rz '+z[1],f'未单独注明粗糙度的表面，其表面粗糙度Rz为{z[1]} μm。','与一般边缘符号同组的首个完整粗糙度标注','μm')
    return audit


def raster_axis_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Classify linear dimensions using the observed part-name and dimension
    line orientation. Restore plain plate widths with actual two-arrow lines.
    Reference data is never used to classify or to infer a dimension."""
    import copy, re, math
    import fitz
    from pathlib import Path
    if image is None or not source:return []
    if Path(source).suffix.lower()=='.pdf':
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images() or _page_drawings(pg):return []
    elif Path(source).suffix.lower() not in ('.tif','.tiff'):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    A=np.asarray(image.convert('L'))<165
    rows=data.get('items',[]);audit=[]
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def overlap(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def runs(a):
        b=np.r_[False,a,False];ix=np.flatnonzero(b[1:]!=b[:-1]);return zip(ix[::2],ix[1::2])
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    part=None;kind=None
    for l in lines:
        t=str(l.get('text','')).strip();b=l.get('bbox_px')
        if not b or center(b)[1]<.57*H or float(l.get('confidence') or 0)<.87:continue
        if re.fullmatch(r'(?:adjusting\s+shaft|guide\s+pin|bushing|shaft\s*&\s*lever\s+arm\s+asm|调节轴|导向销|衬套)',t,re.I):
            part=t;kind='axis'
        elif re.fullmatch(r'圆盘|disc|disk',t,re.I):
            part=t;kind='disc'
        elif re.fullmatch(r'lever|hebel|摇臂',t,re.I) and kind is None:
            part=t;kind='lever'
    if not kind:return []
    # Locate the physical horizontal dimension baseline, not simply OCR
    # orientation. Require blank space between the label and the line.
    def hline(b):
        x,y,X,Y=b;h=Y-y
        if h<13 or X-x<1.1*h:return None
        opts=[]
        for yy in range(max(0,int(Y-.15*h)),min(H,int(Y+.8*h)+1)):
            for a,z in runs(A[yy]):
                if z-a>3.2*h and a<x+.55*(X-x) and z>x+.45*(X-x) and z-a<.65*W:
                    opts.append((int(yy),int(a),int(z)))
        if not opts:return None
        return max(opts,key=lambda q:q[2]-q[1])
    def vline(b):
        x,y,X,Y=b;h=X-x
        if h<15 or not .65<(Y-y)/h<2.0:return None
        opts=[]
        for xx in range(max(0,int(X-.10*h)),min(W,int(X+1.2*h)+1)):
            for a,z in runs(A[:,xx]):
                if z-a>3.8*h and a<y and z>Y and z-a<.20*H:
                    opts.append((int(xx),int(a),int(z)))
        if not opts:return None
        xx,a,z=max(opts,key=lambda q:q[2]-q[1])
        # At both endpoints a transverse extension and a widening filled
        # arrow are visible, while the central part remains a thin line.
        k=max(2,round(.22*h));l=max(3,round(.70*h))
        if a<3 or z+l>=H or xx-k<0 or xx+k>=W:return None
        mid=int((a+z)/2)
        stem=np.median(A[mid-3:mid+4,xx-k:xx+k+1].sum(axis=1))
        def tip(e,d):
            if not any(A[e+i,xx-k:xx+k+1].sum()>=1.5*k for i in (-2,-1,0,1,2)):return False
            widths=[A[e+d*j,xx-k:xx+k+1].sum() for j in range(max(3,round(.1*h)),l+1)]
            return bool(widths and max(widths)>=max(2.6*stem,.18*h) and np.median(widths[-max(2,len(widths)//3):])>np.median(widths[:max(2,len(widths)//3)])+2)
        if not tip(a,1) or not tip(z,-1):return None
        return xx,a,z
    for row in rows:
        p=row.get('parsed',{});b=row.get('bbox_px')
        if not b or not safe(row) or p.get('type')!='距离' or p.get('fit') or p.get('basic') or p.get('limit_mode'):continue
        if not re.fullmatch(r'\(?\d+(?:\.\d+)?\)?',str(p.get('value',''))):continue
        x,y=center(b)
        if y>.52*H or x>.80*W:continue
        if not (p.get('reference') or p.get('upper_deviation') is not None or re.fullmatch(r'\d+',str(p.get('value',''))) or kind=='disc'):continue
        found=hline(b)
        if not found:continue
        yy,a,z=found;h=b[3]-b[1]
        if kind=='lever' and z-a<.145*W:continue
        if kind=='disc' and (x>.46*W or z-a<4.0*h):continue
        # On shafts/rotational parts, a printed horizontal dimension line
        # in the principal axial drawing measures axial length. A short
        # arbitrary note or a local vertical dimension is not changed.
        old=p['type'];p['type']='长度'
        desc=row.get('description') or p.get('description') or ''
        if desc:
            desc=re.sub(r'(?:图中所标注的|图示|图中)?(?:参考)?距离',('参考' if p.get('reference') else '')+'轴向长度' if kind!='lever' else ('参考' if p.get('reference') else '')+'总长度',desc,count=1)
        else:desc=f'图示{"参考" if p.get("reference") else ""}长度为{p["value"]} mm。'
        row['description']=p['description']=desc;row['original_parsed']=copy.deepcopy(p)
        row.setdefault('evidence',{})['raster_axis_finish']={'part_name':part,'dimension_baseline':[a,yy,z,yy],'previous_type':old}
        audit.append([row['id'],'零件名称与真实轴向尺寸线'])
    if kind!='lever':return audit
    # A plate/lever has a transverse width marked by a vertical pair of
    # dimension arrows. Only use isolated high-confidence digit labels.
    for l in lines:
        t=str(l.get('text','')).strip();b=l.get('bbox_px')
        if not b or not l.get('ocr_pass') or float(l.get('confidence') or 0)<.97 or not re.fullmatch(r'\d{1,3}',t):continue
        x,y=center(b)
        if not .08*W<x<.64*W or not .20*H<y<.82*H:continue
        if any(r.get('bbox_px') and overlap(b,r['bbox_px'])>.35 for r in rows):continue
        if any(m.get('bbox_px') and overlap(b,m['bbox_px'])>.30 for m in markers):continue
        line=vline(b)
        if line is None:continue
        xx,a,z=line
        # OCR label must be near the center of the dimension line, not
        # a random single digit on an extension.
        if not .28<(y-a)/(z-a)<.72:continue
        val=t;desc=f'图示板件两条横向轮廓间的宽度为{val} mm。'
        p=dict(type='宽度',value=val,display_value=val,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=t,normalized_text=t)
        why='板件名称、独立高置信数字及双箭头垂直尺寸线'
        rid=f'RA-{round(b[0])}-{round(b[1])}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[t],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'raster_axis_finish':{'part_name':part,'dimension_baseline':[xx,a,xx,z],'rule':why}}))
        audit.append([rid,why])
    return audit


def raster_special_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Repair fragmented scan glyphs and grouped surface callouts by local
    OCR and pixel evidence. No drawing-specific values or reference answers."""
    import copy, math, re
    import fitz
    from pathlib import Path
    from scipy import ndimage as ndi
    if image is None or not source or not markers:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images():return []
            if not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
    elif ext not in ('.tif','.tiff'):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    A=np.asarray(image.convert('L'))<165
    rows=data.get('items',[]);audit=[]
    def safe(row):return not any(row.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def union(a,b):return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    obs=[(str(l.get('text','')).strip(),l['bbox_px'],l) for l in lines if l.get('ocr_pass') and l.get('bbox_px') and float(l.get('confidence') or 0)>=.85]
    def degree(b):
        x,y,X,Y=b; h=Y-y
        if h<16 or X-x<.65*h:return None
        x0=max(0,int(X-.45*h)); y0=max(0,int(y-.50*h))
        x1=min(W,int(X+.45*h)+1);y1=min(H,int(y+.45*h)+1)
        q=A[y0:y1,x0:x1]
        if not q.size:return None
        labs,n=ndi.label(q,np.ones((3,3),bool))
        for i,sl in enumerate(ndi.find_objects(labs),1):
            c=labs[sl]==i;hh,ww=c.shape
            if not (.12*h<=hh<=.38*h and .12*h<=ww<=.38*h and .65<=ww/hh<=1.5):continue
            holes=ndi.binary_fill_holes(c)&~c
            if not .12<=holes.sum()/(ww*hh)<=.65:continue
            a=[x0+sl[1].start,y0+sl[0].start,x0+sl[1].stop,y0+sl[0].stop]
            if center(a)[1]>y+.35*h or center(a)[0]<X-.35*h:continue
            # Reject components clipped by a crop boundary.
            if sl[0].start==0 or sl[1].start==0 or sl[0].stop==q.shape[0] or sl[1].stop==q.shape[1]:continue
            return a
        return None
    def set_fields(row,p,desc,why,box=None,**evidence):
        row['parsed']=p;row['original_parsed']=copy.deepcopy(p)
        row['description']=p['description']=desc;row['original_parsed']['description']=desc
        if box is not None:row['bbox_px']=list(map(float,box))
        row.setdefault('evidence',{})['raster_special_finish']={'rule':why,**evidence}
        audit.append([row['id'],why])
    for row in rows:
        p=copy.deepcopy(row.get('parsed',{}));b=row.get('bbox_px')
        if not b or not safe(row):continue
        x,y=center(b);h=b[3]-b[1];v=str(p.get('value',''))
        if p.get('type')=='表面粗糙度' and p.get('quantity') in (None,1) and h>=15:
            opts=[]
            for t,q,l in obs:
                m=re.fullmatch(r'(\d{1,2})\s*[x×X]\s*UF',t,re.I)
                if not m:continue
                qx,qy=center(q);qty=int(m[1])
                if not (2<=qty<=99 and 1.8*h<x-qx<6.1*h and .3*h<qy-y<1.6*h):continue
                # A nearby GDT block independently carries the same group
                # quantity; never borrow a distant unrelated callout.
                if not any(r.get('parsed',{}).get('type') in ('线轮廓度','面轮廓度') and r.get('parsed',{}).get('quantity')==qty and r.get('bbox_px') and 0<center(r['bbox_px'])[1]-qy<4.0*h and abs(center(r['bbox_px'])[0]-qx)<5*h for r in rows):continue
                opts.append((qty,q,t))
            if len(opts)==1:
                qty,q,t=opts[0];p['quantity']=qty
                set_fields(row,p,f'图中UF标注的{qty}处指定表面粗糙度为{v} μm。','UF重复数量及相邻轮廓控制框相互印证',quantity_text=t,quantity_bbox=q)
                continue
        if p.get('type')!='距离' or not re.fullmatch(r'\d+(?:\.\d+)?',v) or any(p.get(k) for k in ('reference','basic','fit','limit_mode','upper_deviation','lower_deviation')):continue
        if not row.get('source_number'):continue
        # A separately recognized R immediately before a small dimension;
        # require independent OCR for both characters and no intervening text.
        opts=[]
        for t,q,l in obs:
            if t!='R':continue
            qh=q[3]-q[1];qw=q[2]-q[0]
            if not (.8*h<=qh<=1.8*h and .55*(b[2]-b[0])<=qw<=1.7*(b[2]-b[0]) and -.2*h<=b[0]-q[2]<=.45*h and abs(center(q)[1]-y)<.65*h and q[0]<b[0]):continue
            if any(t2==v and ov(q2,b)>.65 and float(l2.get('confidence') or 0)>.95 for t2,q2,l2 in obs):opts.append(q)
        if len(opts)==1:
            p.update(type='半径',raw_text='R'+v,normalized_text='R'+v,display_value='R'+v)
            set_fields(row,p,f'图示过渡圆弧半径为{v} mm。','分离的R前缀与数字OCR相邻',union(b,opts[0]),prefix_bbox=opts[0]);continue
        if not any(t==v and ov(q,b)>.65 and float(l.get('confidence') or 0)>.95 for t,q,l in obs):continue
        g=degree(b)
        if g:
            p.update(type='角度',unit='°',display_value=v+'°',raw_text=v+'°',normalized_text=v+'°')
            set_fields(row,p,f'图示两尺寸界线之间的夹角为{v}°。','原始数字右上方存在独立闭合度数符号',union(b,g),glyph_bbox=g)
    # Restore an OCR percent substitution only if a matching alternate
    # confirms the digits, a true small degree ring is visible, and an
    # unused original marker is uniquely adjacent.
    occupied={str(r.get('source_number')) for r in rows if r.get('source_number') is not None}
    for t,b,l in obs:
        m=re.fullmatch(r'(\d+(?:\.\d+)?)%',t)
        if not m or float(l.get('confidence') or 0)<.95:continue
        v=m[1]
        if not any(a.get('text') in (v,v+'°') and float(a.get('confidence') or 0)>.95 for a in l.get('ocr_alternatives',[])):continue
        if any(r.get('bbox_px') and ov(r['bbox_px'],b)>.35 for r in rows):continue
        g=degree(b)
        if not g:continue
        h=b[3]-b[1];opts=[]
        for mark in markers:
            q=mark.get('bbox_px');num=mark.get('number')
            if not q or num is None or str(num) in occupied:continue
            if gap(b,q)<.70*h and ov(b,q)<.10:opts.append(mark)
        if len(opts)!=1:continue
        mark=opts[0];num=str(mark['number']);box=union(b,g)
        desc=f'图示两尺寸界线之间的夹角为{v}°。'
        p=dict(type='角度',value=v,display_value=v+'°',quantity=1,unit='°',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=v+'°',normalized_text=v+'°')
        why='OCR多次数字一致、真实度数闭合圆环及唯一相邻原编号'
        rid=f'RG-{round(b[0])}-{round(b[1])}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,box)),bbox_scope='whole_annotation',raw_texts=[t],description=desc,source_number=num,number=num,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'raster_special_finish':{'rule':why,'glyph_bbox':g,'marker_bbox':mark['bbox_px']}}))
        occupied.add(num);audit.append([rid,why])
    return audit


def raster_frame_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Read closed geometry cells and high-confidence scan callouts,
    preserving the original observed numeric text and independent rows."""
    import copy, math, re
    import fitz
    from pathlib import Path
    from scipy import ndimage as ndi
    if image is None or not source:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
    elif ext not in ('.tif','.tiff'):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    rgb=np.asarray(image.convert('RGB'))
    A=rgb.max(axis=2)<165
    rows=data.get('items',[]);audit=[]
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def comps(a):
        lab,n=ndi.label(a,np.ones((3,3),bool))
        for i,sl in enumerate(ndi.find_objects(lab),1):
            if sl is not None:yield sl,lab[sl]==i
    def crop(b,pad,mask):
        x,y,X,Y=b
        x0=max(0,int(x-pad));y0=max(0,int(y-pad))
        return mask[y0:min(H,int(Y+pad+1)),x0:min(W,int(X+pad+1))],x0,y0
    def bounds(sl,x,y):return [x+sl[1].start,y+sl[0].start,x+sl[1].stop,y+sl[0].stop]
    def save(row,p,desc,why,b=None,**ev):
        p['description']=desc;row.update(parsed=p,original_parsed=copy.deepcopy(p),description=desc)
        if b is not None:row['bbox_px']=list(map(float,b))
        row.setdefault('evidence',{})['raster_frame_finish']={'rule':why,**ev}
        audit.append([row['id'],why])
    def para(a):
        for sl,c in comps(a):
            h,w=c.shape
            if not (h>.28*a.shape[0] and .8<w/h<3.4 and w<.95*a.shape[1] and h<.95*a.shape[0]):continue
            hole=ndi.binary_fill_holes(c)&~c
            if not .28<hole.sum()/(w*h)<.8:continue
            ys=np.arange(h);left=np.argmax(c,axis=1);right=w-1-np.argmax(c[:,::-1],axis=1)
            if h<7:continue
            k=max(2,h//5);p=slice(k,h-k)
            if h-2*k<4:continue
            L=np.polyfit(ys[p],left[p],1);R=np.polyfit(ys[p],right[p],1)
            if .20<abs(L[0])<1.8 and abs(L[0]-R[0])<.22 and np.std(left[p]-np.polyval(L,ys[p]))<.12*h and np.std(right[p]-np.polyval(R,ys[p]))<.12*h:return True
        return False
    # An existing scalar is a flatness tolerance only when two adjacent
    # rectangular cells and the enclosed slanted parallelogram are present.
    for row in rows:
        p=copy.deepcopy(row.get('parsed',{}));b=row.get('bbox_px')
        if not b or not safe(row) or p.get('type')!='距离' or not re.fullmatch(r'0\.\d+',str(p.get('value',''))) or p.get('basic') or p.get('reference') or p.get('upper_deviation') is not None:continue
        s=min(b[2]-b[0],b[3]-b[1])
        if s<8:continue
        a,x0,y0=crop(b,3*s,A)
        done=False
        for sl,c in comps(a):
            hh,ww=c.shape
            if max(hh,ww)<2*s:continue
            holes=ndi.binary_fill_holes(c)&~c
            for rot in (0,1,3):
                cc=np.rot90(c,rot);hs=np.rot90(holes,rot);cells=[]
                for cell,mask in comps(hs):
                    h,w=mask.shape
                    if .8*s<h<3.0*s and .6*s<w<4*s and mask.mean()>.92:cells.append(cell)
                for l in cells:
                    for r in cells:
                        if not 0<=r[1].start-l[1].stop<.25*s or abs(l[0].start-r[0].start)>.16*s or abs(l[0].stop-r[0].stop)>.16*s:continue
                        # The existing OCR box must intersect the frame as a whole.
                        def cell_box(cells_):
                            coords=[]
                            for cell in cells_:
                                for iy in (cell[0].start,cell[0].stop-1):
                                    for ix in (cell[1].start,cell[1].stop-1):
                                        if rot==1:ux,uy=ww-1-iy,ix
                                        elif rot==3:ux,uy=iy,hh-1-ix
                                        else:ux,uy=ix,iy
                                        coords.append((ux+x0+sl[1].start,uy+y0+sl[0].start))
                            return [min(q[0] for q in coords)-2,min(q[1] for q in coords)-2,max(q[0] for q in coords)+3,max(q[1] for q in coords)+3]
                        box=cell_box([l,r])
                        if ov(b,box)<.7 or ov(b,cell_box([r]))<.4:continue
                        inner=np.rot90(a[sl],rot)[l]
                        if not para(inner):continue
                        # Exclude any three-cell datum frame in this row.
                        if any(q[1].start>=r[1].stop and q[1].start-r[1].stop<.25*s and abs(q[0].start-r[0].start)<.16*s for q in cells):continue
                        val=str(p['value']);p.update(type='平面度',context='gdt',feature='flatness',unit='mm',quantity=p.get('quantity') or 1,datums=[],modifiers=[],basic=False,reference=False,display_value=val)
                        save(row,p,f'图示被测表面的平面度公差为{val} mm。','相邻闭合公差框与平行四边形轮廓',box,frame_bbox=box)
                        done=True;break
                    if done:break
                if done:break
            if done:break
    def newrow(b,p,desc,why,n=None):
        rid=f'RF-{round(b[0])}-{round(b[1])}'
        r=dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[p['raw_text']],description=desc,source_number=n,number=n,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={})
        rows.append(r);save(r,p,desc,why);return r
    num=r'\d+(?:\.\d+)?'
    for l in lines:
        b=l.get('bbox_px');t=re.sub(r'\s+','',str(l.get('text','')))
        if not b or not l.get('ocr_pass') or float(l.get('confidence') or 0)<.87:continue
        # A chamfer can be misread as a percent sign. Require an independent
        # full OCR alternate, black underline and the true adjacent marker.
        m=re.fullmatch(r'('+num+r')±('+num+r')[xX×]('+num+r')%',t)
        if not m:continue
        val,dev,ang=m.groups()
        exact=[q for q in l.get('ocr_alternatives',[]) if float(q.get('confidence') or 0)>=.92 and re.fullmatch(re.escape(val)+r'±'+re.escape(dev)+r'[xX×]'+re.escape(ang)+r'°',re.sub(r'\s+','',str(q.get('text',''))))]
        if not exact:continue
        h=b[3]-b[1];x,y,X,Y=b
        if h<14 or X-x<2*h:continue
        a=A[max(0,int(Y-.25*h)):min(H,int(Y+.45*h)),max(0,int(x-.3*h)):min(W,int(X+.6*h))]
        if not a.size or a.sum(axis=1).max()<.75*(X-x):continue
        ms=[q for q in markers if q.get('number') is not None and q.get('bbox_px') and gap(b,q['bbox_px'])<.45*h and center(q['bbox_px'])[1]>Y and abs(center(q['bbox_px'])[0]-center(b)[0])<.35*(X-x)]
        if len(ms)!=1 or any(r.get('bbox_px') and ov(b,r['bbox_px'])>.35 for r in rows):continue
        m0=ms[0];n=str(m0['number']);owners=[r for r in rows if str(r.get('source_number'))==n]
        if len(owners)!=1:continue
        owner=owners[0]
        if not safe(owner) or not owner.get('parsed',{}).get('reference') or not owner.get('bbox_px') or gap(b,owner['bbox_px'])<1.5*h:continue
        # Never discard the old reference dimension, just release its
        # demonstrably wrong tentative original marker.
        for k in ('number','source_number','suggested_new_number','display_number','number_kind'):owner[k]=None
        owner.setdefault('evidence',{})['released_tentative_number']=n
        owner['evidence'].pop('numbering',None)
        owner['draw_new']=False
        desc=f'图示边缘倒角为{val} mm×{ang}°，尺寸公差为±{dev} mm。'
        p=dict(type='倒角',value=val,display_value=val+'×'+ang+'°',quantity=1,unit='mm',reference=False,basic=False,upper_deviation='+'+dev,lower_deviation='-'+dev,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',angle=ang,description=desc,status='review',raw_text=exact[0]['text'],normalized_text=exact[0]['text'])
        newrow(b,p,desc,'完整倒角复读、标注基准线和相邻气泡，解除远处参考尺寸误绑定',n)
    return audit


def raster_stacked_diameter_finish(data, lines, source, page=1, *, image=None, markers=(), merged_only=False):
    """Restore rotated diameter text with an observed stacked zero deviation.
    The nominal and signed deviation must come from OCR, not a fit table."""
    import copy, math, re
    import fitz
    from pathlib import Path
    from scipy import ndimage as ndi
    if image is None or not markers or not source:return []
    ext=Path(source).suffix.lower()
    if ext=='.pdf':
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
    elif ext not in ('.tif','.tiff'):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    A=_rgb_max(image)<165
    rows=data.get('items',[]);audit=[]
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def comps(a):
        lab,n=ndi.label(a,np.ones((3,3),bool))
        for i,sl in enumerate(ndi.find_objects(lab),1):
            if sl is not None:yield sl,lab[sl]==i
    num=r'\d+(?:\.\d+)?'
    for l in lines:
        b=l.get('bbox_px');t=re.sub(r'\s+','',str(l.get('text',''))).replace('−','-')
        if not b or not l.get('ocr_pass') or float(l.get('confidence') or 0)<.80:continue
        m=re.fullmatch(r'[Ø⌀Φ@QD&①0]('+num+r')([fghFGH]\d{1,2})?\(?([+-]0\.\d+)\)?',t)
        merged_zero=False
        if not m:
            # OCR sometimes serializes an upper zero and a lower negative
            # deviation as .0.xxx. Recover only if another local read shows
            # the signed suffix, and the pixels independently prove both rows.
            mm=re.fullmatch(r'[Ø⌀Φ@QD&①]('+num+r')\.0\.(\d+)',t)
            if not mm:continue
            val,fit,dev=mm[1],None,'-0.'+mm[2]
            merged_zero=True
        else:
            if merged_only:continue
            val,fit,dev=m.groups()
        # Require at least a second read of the nominal and optional fit.
        # An arbitrary leading OCR zero alone does not prove diameter.
        prefix=re.compile(r'[Ø⌀Φ@QD&①0]?'+re.escape(val)+(re.escape(fit) if fit else '')+r'(?=[(+-]|$)')
        if merged_zero:
            tail=val.split('.')[-1]
            if not any(float(q.get('confidence') or 0)>=.92 and gap(b,k.get('bbox_px',b))==0 and ov(b,k.get('bbox_px',b))>.6 and re.fullmatch(re.escape(tail+dev),re.sub(r'\s+','',str(q.get('text','')))) for k in lines if k.get('bbox_px') for q in k.get('ocr_alternatives',[])):continue
        elif not any(float(q.get('confidence') or 0)>=.8 and prefix.match(re.sub(r'\s+','',str(q.get('text','')))) for q in l.get('ocr_alternatives',[])):continue
        x,y,X,Y=b;s=X-x
        if s<18 or Y-y<2.4*s:continue
        # Same original inspection marker must be associated with the
        # small existing mistaken scalar and physically adjacent to full text.
        ms=[q for q in markers if q.get('bbox_px') and q.get('number') is not None and gap(b,q['bbox_px'])<.75*s and abs(center(q['bbox_px'])[1]-center(b)[1])<.65*(Y-y) and ov(b,q['bbox_px'])<.12]
        if merged_zero:
            ms=[q for q in ms if any(r.get('id')==q.get('dimension_id') and r.get('bbox_px') and ov(b,r['bbox_px'])>.55 for r in rows)]
        if len(ms)!=1:continue
        ids=[r for r in rows if str(r.get('source_number'))==str(ms[0]['number']) and r.get('bbox_px') and ov(b,r['bbox_px'])>.55 and safe(r)]
        if len(ids)!=1:continue
        row=ids[0];p=copy.deepcopy(row.get('parsed',{}))
        if p.get('type') not in ('距离','长度','宽度','高度','厚度','直径','待确认') or p.get('reference') or p.get('basic') or p.get('upper_deviation') is not None or p.get('lower_deviation') is not None:continue
        if any(r is not row and r.get('bbox_px') and ov(b,r['bbox_px'])>.35 for r in rows):continue
        pad=.10 if merged_zero else .25;padx=.10 if merged_zero else .35
        q=A[max(0,int(y-pad*s)):min(H,int(Y+pad*s)),max(0,int(x-padx*s)):min(W,int(X+padx*s))]
        verified=False
        for rot in (1,3):
            a=np.rot90(q,rot);h,w=a.shape;ring=False;zeros=[]
            for sl,c in comps(a):
                hh,ww=c.shape;holes=ndi.binary_fill_holes(c)&~c;hs=[]
                for sl2,m2 in comps(holes):
                    area=m2.sum()
                    if not .012*s*s<area<.45*s*s:continue
                    yy,xx=ndi.center_of_mass(m2);hs.append((area,xx+sl2[1].start+sl[1].start,yy+sl2[0].start+sl[0].start))
                # A slashed ring produces two diagonal enclosed half-cells.
                for i,(ar,xx,yy) in enumerate(hs):
                    for ar2,xx2,yy2 in hs[i+1:]:
                        if .5<ar/ar2<2 and .05*s<abs(xx-xx2)<.55*s and .05*s<abs(yy-yy2)<.55*s and (xx+xx2)/2<.25*w:ring=True
                if .16*s<hh<.48*s  and .18<ww/hh<.65 and sl[1].start>.50*w and .10<(holes.sum()/max(1,ww*hh))<.70 and ndi.label(holes)[1]==1:
                    zeros.append((sl[1].start+ww/2,sl[0].start+hh/2,ww,hh,sl))
            if not ring:continue
            for xx,yy,ww,hh,sl in zeros:
                for xx2,yy2,ww2,hh2,sl2 in zeros:
                    if not (abs(xx-xx2)<.08*s and .20*s<yy2-yy<.65*s and abs(hh-hh2)<.12*s and abs(ww-ww2)<.12*s):continue
                    # Deviation starts with 0., and the other row is a
                    # single isolated zero: prove no additional black glyphs
                    # to the right on that zero row, apart from a parenthesis
                    # or a leader outside the numeric region. Require actual
                    # signed-row digits to its right with matching height.
                    signed,zero=(sl2,sl) if dev.startswith('-') else (sl,sl2)
                    sx=signed[1].stop;sy=(signed[0].start+signed[0].stop)/2;zero_y=(zero[0].start+zero[0].stop)/2
                    digits=[]
                    for sl3,c3 in comps(a):
                        h3,w3=c3.shape;cy=(sl3[0].start+sl3[0].stop)/2
                        if sx<sl3[1].start<sx+1.45*s and .6*hh<h3<1.4*hh and .15<w3/h3<.9 and abs(cy-sy)<.13*s:digits.append(sl3)
                    if len(digits)!=len(dev.split('.')[1]):continue
                    end=max(k[1].stop for k in digits)
                    if any(z[1].start>=zero[1].stop and z[1].stop<=end and abs((z[0].start+z[0].stop)/2-zero_y)<.15*s and .55*hh<c3.shape[0]<1.4*hh for z,c3 in comps(a)):continue
                    # Signed row has a short sign stroke left of its zero.
                    strip=a[max(0,round(sy-.20*s)):min(h,round(sy+.20*s)+1),max(0,signed[1].start-round(.35*s)):signed[1].start]
                    if not strip.size or strip.sum(axis=1).max()<max(2,.20*hh if merged_zero else .06*s):continue
                    if dev.startswith('+') and strip.sum(axis=0).max()<max(2,.12*s):continue
                    verified=True;break
                if verified:break
            if verified:break
        if not verified:continue
        up=dev if dev.startswith('+') else '0';lo=dev if dev.startswith('-') else '0'
        desc=f'图示所指圆柱特征的直径为{val} mm'+(f'，采用{fit}公差带' if fit else '')+f'，上偏差为{up} mm，下偏差为{lo} mm。'
        p.update(type='直径',value=val,display_value='Ø'+val,quantity=p.get('quantity') or 1,unit='mm',fit=fit,upper_deviation=up,lower_deviation=lo,upper_limit=None,lower_limit=None,limit_mode=None,reference=False,basic=False,datums=[],modifiers=[],context='dimension',raw_text=t,normalized_text=t,description=desc)
        row.update(parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[l['text']])
        why='旋转完整OCR、直径斜线双半环、上下同列零字形和独立公差数字及原编号'
        row.setdefault('evidence',{})['raster_stacked_diameter_finish']={'rule':why,'ocr':t}
        audit.append([row['id'],why])
    return audit



def raster_reference_section_finish(data,lines,source,page=1,*,image=None):
    """Recover parenthesized reference lengths between outward arrowheads
    below a sectional contour. Require repeated OCR and drafting evidence."""
    import copy,re,math
    import fitz
    from pathlib import Path
    if image is None or not source:return []
    if Path(source).suffix.lower()!='.pdf':return []
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
    W,H=data.get('image_size_px',(0,0))
    if list(image.size)!=[W,H]:return []
    texts=' '.join(str(l.get('text','')) for l in lines)
    if not re.search(r'auxiliary\s*dimension|Hilfsmass|内为参考尺寸',texts,re.I):return []
    sections=[l['bbox_px'] for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.9 and re.fullmatch(r'(?:SECTION|SCHNITT)\s+[A-Z]\s*[-–]\s*[A-Z]',str(l.get('text','')).strip(),re.I)]
    if not sections:return []
    A=_rgb_max(image)<165
    rows=data.get('items',[]);audit=[]
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def parse(t):
        return re.fullmatch(r'[-←→<>]*\((\d+(?:\.\d+)?)\)[-←→<>]*',re.sub(r'\s+','',str(t)).replace('（','(').replace('）',')').replace('−','-').replace('–','-'))
    def runs(a):
        v=np.r_[False,a,False];ix=np.flatnonzero(v[1:]!=v[:-1]);return list(zip(ix[::2],ix[1::2]))
    for l in lines:
        b=l.get('bbox_px');m=parse(l.get('text',''))
        if not b or not m or not l.get('ocr_pass') or float(l.get('confidence') or 0)<.60:continue
        # Only the case where arrows were included in OCR text; an
        # already parsed plain scalar is left to the usual dimension logic.
        if re.fullmatch(r'\(\d+(?:\.\d+)?\)',str(l.get('text','')).strip()):continue
        val=m[1]
        if not any((m2:=parse(q.get('text',''))) and m2[1]==val and float(q.get('confidence') or 0)>.70 and q.get('ocr_pass')!=l.get('ocr_pass') for q in l.get('ocr_alternatives',[])):continue
        x,y,X,Y=b;h=Y-y;w=X-x;cx=(x+X)/2
        if not (14<h<100 and 3.0*h<w<10*h and .07*W<cx<.86*W):continue
        if any(r.get('bbox_px') and ov(b,r['bbox_px'])>.25 for r in rows):continue
        if not any(1.0*h<s[1]-Y<6.0*h and abs((s[0]+s[2])/2-cx)<4*h for s in sections):continue
        x0=max(0,int(x-.45*h));x1=min(W,int(X+.45*h))
        candidates=[]
        for yy in range(max(0,int(y+.15*h)),min(H,int(Y-.10*h))):
            ls=[(i+x0,j+x0) for i,j in runs(A[yy,x0:x1]) if .52*h<j-i<1.65*h]
            for L in ls:
                for R in ls:
                    if L[1]>cx-.28*h or R[0]<cx+.28*h or not 2*h<R[0]-L[1]<5*h:continue
                    if abs((L[0]+R[1])/2-cx)>.6*h:continue
                    def arrow(run,d):
                        a,z=run;tip=a if d==1 else z-1
                        if not .95*h<A[max(0,int(yy-1.5*h)):min(H,int(yy+.3*h)+1),tip].sum():return False
                        steps=np.arange(max(2,round(.10*h)),round(.65*h),max(1,round(.07*h)))
                        widths=[A[max(0,round(yy-.19*h)):min(H,round(yy+.19*h)+1),tip+d*k].sum() for k in steps if 0<=tip+d*k<W]
                        return len(widths)>=4 and max(widths)>=.15*h and np.mean(widths[-2:])>np.mean(widths[:2])+1
                    if arrow(L,1) and arrow(R,-1):candidates.append((yy,L,R))
        if not candidates:continue
        yy,L,R=max(candidates,key=lambda q:(q[1][1]-q[1][0])+(q[2][1]-q[2][0]))
        a,z=L[0],R[1]
        # An actual horizontal section outline above is independently
        # required; dimensions on note text or isolated arrows are excluded.
        start=max(0,int(y-4*h));end=max(start,int(y-.6*h))
        if end<=start or not np.any(A[start:end,a:z].sum(1)>.80*(z-a)):continue
        desc=f'剖视图所示轴向参考长度为{val} mm。'
        p=dict(type='长度',value=val,display_value=f'({val})',quantity=1,unit='mm',reference=True,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=l['text'],normalized_text=f'({val})')
        why='参考尺寸说明、两次OCR一致、剖视轮廓与外向双箭头尺寸线'
        rid=f'RR-{round(x)}-{round(y)}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[l['text']],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='reference',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'raster_reference_section_finish':{'rule':why,'arrow_axis':list(map(int,[a,yy,z,yy]))}}))
        audit.append([rid,why])
    return audit


def raster_plate_reference_finish(data, lines, source, page=1, *, image=None):
    """Use paired orthographic plate outlines and extension lines to classify
    explicit auxiliary dimensions. No drawing identity or expected values."""
    import re, fitz
    from pathlib import Path
    from scipy.ndimage import binary_opening, label, find_objects
    if image is None or not source or Path(source).suffix.lower()!='.pdf': return []
    rows=data.get('items',[])
    refs=[r for r in rows if r.get('parsed',{}).get('reference') and r.get('parsed',{}).get('type')=='距离' and r.get('bbox_px') and not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override'))]
    if len(refs)<3:return []
    texts=' '.join(str(l.get('text','')) for l in lines)
    if not re.search(r'auxiliary\s*dimension|Hilfsmass|内为参考尺寸',texts,re.I):return []
    secs=[l['bbox_px'] for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.9 and re.fullmatch(r'(?:SECTION|SCHNITT)\s+[A-Z]\s*[-–]\s*[A-Z]',str(l.get('text','')).strip(),re.I)]
    if not secs:return []
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.7*pg.rect.get_area() for q in pg.get_image_info()):return []
    W,H=image.size
    h=float(np.median([r['bbox_px'][3]-r['bbox_px'][1] for r in refs]))
    if not 12<h<100:return []
    x0=max(0,int(min(r['bbox_px'][0] for r in refs)-12*h));x1=min(W,int(max(r['bbox_px'][2] for r in refs)+12*h))
    y0=max(0,int(min(r['bbox_px'][1] for r in refs)-6*h));y1=min(H,int(max(r['bbox_px'][3] for r in refs)+13*h))
    if (x1-x0)*(y1-y0)>.5*W*H:return []
    A=np.asarray(image.convert('RGB'))[y0:y1,x0:x1].max(2)<165
    k=max(10,round(1.4*h))
    def segs(vertical):
        M=binary_opening(A,structure=np.ones((k,1) if vertical else (1,k)))
        out=[]
        for s in find_objects(label(M)[0]):
            a,b=s
            if vertical:out.append((x0+(b.start+b.stop-1)/2,y0+a.start,y0+a.stop))
            else:out.append((y0+(a.start+a.stop-1)/2,x0+b.start,x0+b.stop))
        return out
    V,F=segs(True),segs(False); eps=.19*h
    close=lambda a,b:abs(a-b)<eps
    plates=[]
    for t,l,r in F:
        w=r-l
        if not 1.4*h<w<12*h:continue
        lv=[v for v in V if close(v[0],l) and close(v[1],t) and v[2]-v[1]>5*h]
        rv=[v for v in V if close(v[0],r) and close(v[1],t) and v[2]-v[1]>5*h]
        for a in lv:
            for b in rv:
                bottom=max(a[2],b[2]);height=bottom-t
                if height<1.3*w or min(a[2],b[2])-t<.55*height:continue
                if not any(close(y,bottom) and close(L,l) and R-L>.72*w and R<=r+eps for y,L,R in F):continue
                section=any(1*h<s[1]-bottom<7*h and l-12*h<(s[0]+s[2])/2<r+3*h for s in secs)
                plates.append((l,t,r,bottom,section))
    # Orthographic pair, equal physical height, narrow sectional side and
    # wider front silhouette. Require a unique pair.
    pairs=[(a,b) for a in plates for b in plates if a[4] and not b[4] and abs((a[3]-a[1])-(b[3]-b[1]))<.6*h and abs(a[1]-b[1])<.6*h and b[2]-b[0]>2*(a[2]-a[0]) and abs(a[0]-b[0])>8*h]
    if len(pairs)!=1:return []
    side,front=pairs[0]; audit=[]
    def horizontal_dimension(x,y,l,r,t):
        if not y<t or t-y>5*h or not l-5*h<x<r+5*h:return False
        # Both extension strokes reach from dimension line to the contour.
        if not all(any(close(vx,X) and a<y+.35*h and b>t-.7*h for vx,a,b in V) for X in (l,r)):return False
        return any(abs(yy-y)<.45*h and (close(L,l) or close(R,r)) for yy,L,R in F)
    def update(row,typ,desc):
        p=row['parsed'];old=p.get('type')
        p['type']=typ;p['description']=desc;row['description']=desc
        row.setdefault('evidence',{})['raster_plate_reference_finish']={'previous_type':old,'geometry':'paired orthographic plate outlines and extension lines'}
        audit.append([row['id'],typ])
    for row in refs:
        b=row['bbox_px']; x=(b[0]+b[2])/2;y=(b[1]+b[3])/2;v=row['parsed'].get('value')
        if not re.fullmatch(r'\d+(?:\.\d+)?',str(v)):continue
        l,t,r,B,_=side
        if horizontal_dimension(x,y,l,r,t):
            update(row,'厚度',f'剖视图中板件的参考厚度为{v} mm。');continue
        # Axial extent: the second endpoint must be an outer contour
        # connected to the sectional plate by two distinct horizontal edges.
        for X,a,z in V:
            if X>=l-2*h or not a<y+.4*h or z<t+4*h or z>B:continue
            if not (l-X<12*h and X<x<r and t-5*h<y<t):continue
            if not any(close(vx,r) and aa<y+.3*h and zz>t-.7*h for vx,aa,zz in V):continue
            if sum(1 for yy,L,R in F if t+2*h<yy<B and L<X+eps and R>X+.5*h and (R>=l-.8*h or any(close(yy,qq) and -eps<LL-R<.5*h and RR>=l-.8*h for qq,LL,RR in F)))<=1:continue
            if not any(abs(yy-y)<.45*h and (close(L,X) or close(R,r)) for yy,L,R in F):continue
            update(row,'长度',f'剖视图中轴端至板件外侧面的轴向参考总长度为{v} mm。');break
        else:
            l,t,r,B,_=front
            if horizontal_dimension(x,y,l,r,t):
                update(row,'宽度',f'正投影视图中板件两侧之间的参考宽度为{v} mm。');continue
            if not (l-4*h<x<l-.3*h and t+.2*(B-t)<y<B-.2*(B-t)):continue
            # Overall long-axis dimension has broken vertical line around
            # text and horizontal extension lines at both extreme edges.
            cand=[vx for vx,a,z in V if abs(vx-x)<.55*h and close(a,t) and z<y+.5*h]
            if any(any(close(vx,X) and a>y-.5*h and close(z,B) for vx,a,z in V) and all(any(close(yy,Y) and L<X+eps and R>l-.55*h for yy,L,R in F) for Y in (t,B)) for X in cand):
                update(row,'长度',f'正投影视图中板件沿长轴方向的参考总长度为{v} mm。')
    # A reference dimension between two projected circular centres: both
    # extension strokes, the vertical dimension line and two actual circular
    # contours must be present. This enriches wording only.
    l,t,r,B,_=front;cx=(l+r)/2
    theta=np.linspace(0,2*np.pi,120,endpoint=False)
    def circle(cy):
        for rad in np.arange(.65*h,min((r-l)*.47,2.5*h),max(1,.035*h)):
            xx=np.rint(cx+rad*np.cos(theta)).astype(int)-x0
            yy=np.rint(cy+rad*np.sin(theta)).astype(int)-y0
            if min(xx)<3 or min(yy)<3 or max(xx)>=A.shape[1]-3 or max(yy)>=A.shape[0]-3:continue
            hits=np.zeros(len(theta),bool)
            for dx in range(-2,3):
                for dy in range(-2,3):hits|=A[yy+dy,xx+dx]
            if hits.mean()>.84:return True
        return False
    for row in refs:
        p=row['parsed']
        if p.get('type')!='距离':continue
        b=row['bbox_px'];x=(b[0]+b[2])/2;y=(b[1]+b[3])/2
        if not r+.3*h<x<r+4*h or not t<y<B:continue
        ends=[Y for Y,L,R in F if t+1.5*h<Y<B-1.5*h and L<r+eps and R>x-.35*h]
        groups=[]
        for Y in sorted(ends):
            if not groups or not close(Y,groups[-1]):groups.append(Y)
        pairs2=[(a,z) for a in groups for z in groups if a<y<z and z-a>3*h and abs((a+z)/2-y)<h]
        if len(pairs2)!=1:continue
        a,z=pairs2[0]
        if not any(abs(vx-x)<.45*h and close(aa,a) and zz>y-1.2*h for vx,aa,zz in V):continue
        if not any(abs(vx-x)<.45*h and aa<y+1.2*h and close(zz,z) for vx,aa,zz in V):continue
        if not circle(a) or not circle(z):continue
        val=p['value'];desc=f'正投影视图中两处圆形轮廓的中心参考距离为{val} mm。'
        p['description']=desc;row['description']=desc
        row.setdefault('evidence',{})['raster_plate_reference_finish']={'geometry':'two circular contours and centre extension lines'}
        audit.append([row['id'],'中心距描述'])
    return audit


def raster_axis_guided_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Recover independently reread labels beside proven paired arrowheads
    that the regular text assembly did not retain. Never infer the value."""
    import copy,re
    import ocr_engine
    if image is None:return []
    guided=[l for l in lines if str(l.get('ocr_pass','')).startswith('axis_guided_')]
    if not guided:return []
    original=[l for l in lines if l.get('ocr_pass') and not str(l.get('ocr_pass')).startswith('axis_guided_')]
    rois=ocr_engine.missing_axis_rois(image,original)
    rows=data.get('items',[]);audit=[]
    for l in guided:
        b=l.get('bbox_px');t=str(l.get('text','')).strip()
        if not b or not re.fullmatch(r'\d{1,4}(?:\.\d{1,4})?',t):continue
        if float(l.get('confidence') or 0)<.88 or not any(str(q.get('ocr_pass','')).startswith('axis_guided_') and q.get('ocr_pass')!=l.get('ocr_pass') and q.get('text')==t and float(q.get('confidence') or 0)>=.88 for q in l.get('ocr_alternatives',[])):continue
        opts=[q for q in rois if ocr_engine._same_location(b,q['bbox'])]
        if len(opts)!=1:continue
        q=opts[0]
        if any(r.get('bbox_px') and ocr_engine._overlap(b,r['bbox_px'])[0]>.30 for r in rows):continue
        if any(m.get('bbox_px') and ocr_engine._overlap(b,m['bbox_px'])[0]>.25 for m in markers):continue
        # The line evidence establishes a directional distance, but not
        # a semantic thickness/width or feature identity on its own.
        desc=f'图示两尺寸界线间的{"竖直" if q["vertical"] else "水平"}距离为{t} mm。'
        p=dict(type='距离',value=t,display_value=t,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=t,normalized_text=t)
        why='实际双箭头、两端尺寸界线、空白标注区域两次OCR一致'
        rid=f'AG-{round(b[0])}-{round(b[1])}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[t],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'axis_guided_finish':{'dimension_axis':q['axis'],'rule':why}}))
        audit.append([rid,why])
    return audit


def raster_local_context_finish(data, lines, source, page=1, *, image=None):
    """Explicit hardness-area label and measured disc side silhouette.
    The printed name alone does not establish a thickness; require actual
    dimension arrows, extensions and the diameter outline."""
    import re
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    rows=data.get('items',[]);W,H=image.size
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def norm(t):return re.sub(r'\s+','',str(t)).casefold()
    notes=[l for l in lines if l.get('bbox_px') and float(l.get('confidence',0))>=.88 and norm(l.get('text')) in ('硬度测试区','硬度测量区','hardnesstestarea','hardnessmeasurementarea')]
    discs=[l for l in lines if l.get('bbox_px') and float(l.get('confidence',0))>=.87 and norm(l.get('text')) in ('圆盘','disc','disk') and l['bbox_px'][1]>.56*H]
    if not notes and not discs:return []
    A=_rgb_max(image)<175;out=[]
    def save(row,typ,desc,why):
        p=row['parsed'];before=p.get('type')
        p['type']=typ;p['description']=desc;row['description']=desc
        row.setdefault('evidence',{})['raster_local_context_finish']={'previous_type':before,'rule':why}
        out.append([row['id'],why])
    for r in rows:
        p=r.get('parsed',{});b=r.get('bbox_px');val=p.get('value')
        if not b or not safe(r) or p.get('type') not in ('高度','宽度','距离','长度') or p.get('reference') or p.get('basic') or p.get('fit') or not re.fullmatch(r'\d+(?:\.\d+)?',str(val)):continue
        x,y,X,Y=b;cx=(x+X)/2;cy=(y+Y)/2
        # Label is directly adjacent, inside the vertical span of the
        # two-arrow dimension line rather than simply in the same view.
        for l in notes:
            q=l['bbox_px'];s=q[3]-q[1]
            if s<8 or not 0<q[0]-X<1.4*s or abs((q[1]+q[3])/2-cy)>.55*s:continue
            for xx in range(max(0,round(X)),min(W,round(min(q[0],X+1.3*s)))):
                a=A[max(0,round(cy-1.8*s)):min(H,round(cy+1.8*s)),xx]
                v=np.r_[False,a,False];ix=np.flatnonzero(v[1:]!=v[:-1])
                if any(1.2*s<z-k<3.2*s and k<len(a)/2<z for k,z in zip(ix[::2],ix[1::2])):
                    save(r,'距离',f'图示硬度测试区域的定位距离为{val} mm。','紧邻硬度测试区域原文与竖直尺寸线');break
            else:continue
            break
        if not discs or p.get('type')!='距离' or not p.get('upper_deviation') or not p.get('lower_deviation'):continue
        s=Y-y
        if not 10<s<75 or X-x<1.6*s or cy>.62*H:continue
        # Find the near-horizontal dimension line ending just left of the
        # external text. Multiple dimension spans may share this baseline.
        x0=max(0,round(x-11*s));x1=min(W,round(X+3*s));y0=max(0,round(y-15*s));y1=min(H,round(Y+2*s))
        Q=A[y0:y1,x0:x1];k=max(10,round(1.3*s))
        def segs(vertical):
            M=binary_opening(Q,structure=np.ones((k,1) if vertical else (1,k)))
            return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not vertical else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
        F,V=segs(False),segs(True)
        ds=[(yy,L,R) for yy,L,R in F if y-.15*s<yy<Y+.15*s and .08*s<x-R<1.25*s and R-L>2*s]
        for yy,L,R in ds:
            vs=sorted(set(round(xx) for xx,a,z in V if L-.2*s<xx<R and a<yy-4*s and z>yy-.25*s))
            if len(vs)<2:continue
            a,z=vs[-2:];w=z-a
            if not 1.1*s<w<4*s:continue
            if not any(abs(xx-z)<.2*s and top<yy-4*s and end>yy-.25*s for xx,top,end in V):continue
            # Both filled arrows widen inward from their extension-line tips.
            def arrow(xx,d):
                steps=range(max(3,round(.14*s)),max(6,round(.65*s)))
                vals=[A[max(0,round(yy-.24*s)):min(H,round(yy+.24*s)+1),xx+d*j].sum() for j in steps if 0<=xx+d*j<W]
                return len(vals)>=4 and max(vals)>=.19*s and np.percentile(vals[len(vals)//2:],75)>np.median(vals[:max(2,len(vals)//3)])+1
            if not arrow(a,1) or not arrow(z,-1):continue
            # Nearby true diameter row to the right, with outer top/bottom
            # edges terminating at the same side-face and crossing its text axis.
            found=False
            for rr in rows:
                pp=rr.get('parsed',{});bb=rr.get('bbox_px')
                if pp.get('type')!='直径' or not bb or bb[3]-bb[1]<2.5*(bb[2]-bb[0]):continue
                dx=(bb[0]+bb[2])/2;dy=(bb[1]+bb[3])/2
                if not z+2*s<dx<z+9*s or not dy<yy-3*s:continue
                edges=[Y0 for Y0,L0,R0 in F if z-.85*s<L0<z+.35*s and R0>dx-.3*s and Y0<yy-0.8*s]
                if any(a0<dy<b0 and b0-a0>5*s and w<.4*(b0-a0) and abs((a0+b0)/2-dy)<1.4*s for a0 in edges for b0 in edges):
                    found=True;break
            if not found:continue
            up,lo=str(p['upper_deviation']),str(p['lower_deviation'])
            tol=f'，公差为±{up.lstrip("+")} mm' if up.lstrip('+')==lo.lstrip('-') else f'，上偏差为{up} mm，下偏差为{lo} mm'
            save(r,'厚度',f'圆盘两侧端面之间的轴向厚度为{val} mm{tol}。','圆盘名称、轴向双箭头、侧面界线及外径轮廓一致')
            break
    return out


def raster_groove_limits_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Reassemble rotated maximum dimensions and identify an orthogonal
    groove pair only from the two outward arrow pairs and shared contour."""
    import copy, re, math
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    rows=data.get('items',[])
    limits=[r for r in rows if r.get('parsed',{}).get('limit_mode')=='max' and r.get('parsed',{}).get('type') in ('长度','宽度','距离') and r.get('bbox_px') and r['bbox_px'][2]-r['bbox_px'][0]>1.8*(r['bbox_px'][3]-r['bbox_px'][1])]
    if not limits:return []
    def norm(t):return re.sub(r'\s+','',str(t)).lower()
    def read(l,pat):
        hits={}
        for q in [l]+l.get('ocr_alternatives',[]):
            t=norm(q.get('text',''));b=q.get('bbox_px');s=float(q.get('confidence') or 0)
            if b and s>=.96 and re.fullmatch(pat,t) and b[3]-b[1]>1.5*(b[2]-b[0]):
                hits.setdefault(t,[]).append(q)
        good=[(t,max(qs,key=lambda z:float(z['confidence']))['bbox_px']) for t,qs in hits.items() if len({q.get('ocr_pass') for q in qs})>=2]
        return good[0] if len(good)==1 else None
    nums=[];words=[]
    for l in lines:
        n=read(l,r'\d+\.\d+');m=read(l,r'max\.?')
        if n:nums.append(n)
        if m:words.append(m)
    if not nums or not words:return []
    W,H=image.size;A=np.asarray(image.convert('L'))<135;out=[]
    def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    for val,b in nums:
        for _,m in words:
            h=max(b[2]-b[0],m[2]-m[0]);bx,by=center(b);mx,my=center(m)
            if not (12<h<100 and abs(bx-mx)<.4*h and 0<by-my<5*h and gap(b,m)<.7*h):continue
            box=[min(b[0],m[0]),min(b[1],m[1]),max(b[2],m[2]),max(b[3],m[3])]
            if any(r.get('bbox_px') and gap(b,r['bbox_px'])==0 and gap(m,r['bbox_px'])==0 for r in rows):continue
            candidates=[r for r in limits if 3*h<center(r['bbox_px'])[0]-bx<16*h and .2*h<by-center(r['bbox_px'])[1]<7*h]
            for r in candidates:
                if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
                q=r['bbox_px'];x0=max(0,int(box[0]-2*h));y0=max(0,int(min(q[1],box[1])-2*h));x1=min(W,int(q[2]+2*h));y1=min(H,int(box[3]+7*h))
                P=A[y0:y1,x0:x1]
                if P.size==0:continue
                k=max(12,round(.65*h))
                def segs(v):
                    M=binary_opening(P,structure=np.ones((k,1) if v else (1,k)))
                    return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not v else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
                F,V=segs(False),segs(True)
                def pairs(axis,cross,t,vertical):
                    # Transform coordinates so both cases have text above a
                    # dimension axis, with perpendicular extension lines.
                    ax1,ax2,per1,per2=(t[1],t[3],t[0],t[2]) if vertical else (t[0],t[2],t[1],t[3])
                    M=P.T if vertical else P;ox,oy=(y0,x0) if vertical else (x0,y0)
                    for c,L,R in axis:
                        if not -.16*h<c-per2<.75*h or not L<ax1+.3*h or not R>ax2-.3*h:continue
                        C=round(c-oy)
                        if not 0<=C<M.shape[0]:continue
                        end=[(e,a,z) for e,a,z in cross if a<c+.25*h and z>c+3*h and L<e<R and ((ax2+.2*h<e<ax2+5*h) if vertical else (ax1-6*h<e<ax1-.2*h))]
                        def arrow(e,d):
                            E=round(e-ox);rad=max(4,round(.20*h));a=max(0,C-rad);z=min(M.shape[0],C+rad+1)
                            v=[M[a:z,E+d*j].sum() for j in range(max(2,round(.15*h)),max(5,round(.60*h))) if 0<=E+d*j<M.shape[1]]
                            return len(v)>=4 and np.percentile(v,75)>=max(4,.15*h)
                        for e,a,z in end:
                            for E,Aa,Z in end:
                                if .22*h<E-e<1.8*h and arrow(e,-1) and arrow(E,1):
                                    yield c,e,E,z,Z
                vp=list(pairs(V,F,box,True));hp=list(pairs(F,V,q,False))
                # The extension lines must terminate on the same two-step
                # orthogonal contour, not on two unrelated max dimensions.
                if not any(abs(z-e)<.4*h or abs(Z-E)<.4*h for _,a,b1,z,Z in vp for _,e,E,_,_ in hp):continue
                if not any(abs(z-a)<.38*h and abs(Z-b1)<.38*h for _,a,b1,_,_ in vp for _,e,E,z,Z in hp):continue
                # Associate only an unowned, locally adjacent original marker.
                used={str(rr.get('source_number') or rr.get('number')) for rr in rows}
                opts=[]
                for mm in markers:
                    mb=mm.get('bbox_px');no=mm.get('number')
                    if not mb or not no or str(no) in used:continue
                    if gap(mb,box)<.45*h and abs(center(mb)[1]-by)<1.5*h and center(mb)[0]<bx:
                        opts.append(mm)
                if len(opts)!=1:continue
                marker=opts[0];no=str(marker['number'])
                why='两次独立旋转OCR确认MAX及小数，外置箭头与正交槽口轮廓相交'
                p=copy.deepcopy(r['parsed']);p.update(type='深度',value=val,display_value=val+' MAX',upper_limit=val,lower_limit=None,limit_mode='max',raw_text=val+' max.',normalized_text=val+' max.',description=f'图示槽口的径向深度不得大于{val} mm。')
                rid=f'GL-{round(box[0])}-{round(box[1])}'
                rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=box,bbox_scope='whole_annotation',raw_texts=[val+' max.'],description=p['description'],source_number=no,number=no,display_number=no,number_kind='original',suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'groove_limits_finish':{'rule':why}}))
                p2=r['parsed'];v=p2['value'];p2['type']='宽度';p2['description']=f'图示槽口的轴向宽度不得大于{v} mm。';r['description']=p2['description'];r.setdefault('evidence',{})['groove_limits_finish']={'rule':why}
                out.extend([[rid,why],[r['id'],'正交槽口轴向宽度']]);break
    return out


def raster_section_thickness_finish(data,lines,source,page=1,*,image=None):
    """A thin hatched sectional strip with both outward arrows measures
    thickness rather than a generic vertical length."""
    import re
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    sections=[l['bbox_px'] for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.90 and re.fullmatch(r'\s*([A-Z])\s*[-–]\s*\1\s*',str(l.get('text','')))]
    if not sections:return []
    A=np.asarray(image.convert('L'))<130;H,W=A.shape;out=[]
    for r in data.get('items',[]):
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or p.get('type') not in ('长度','距离','高度') or p.get('reference') or p.get('basic') or not p.get('upper_deviation') or not p.get('lower_deviation'):continue
        if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        x,y,X,Y=b;h=X-x
        if not 14<h<100 or Y-y<2*h:continue
        if not any(0<y-s[3]<11*h and 0<X-s[0]<26*h for s in sections):continue
        x0=max(0,int(x-22*h));x1=min(W,int(X+2*h));y0=max(0,int(y-10*h));y1=min(H,int(Y+2*h));Q=A[y0:y1,x0:x1]
        if Q.size==0:continue
        k=max(10,round(2*h))
        def segs(v):
            M=binary_opening(Q,structure=np.ones((k,1) if v else (1,k)))
            return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not v else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
        F,V=segs(False),segs(True)
        for xx,top,bot in V:
            if not -.12*h<xx-X<.65*h or top>y-2*h or bot<Y-.4*h:continue
            cross=[(yy,L,R) for yy,L,R in F if top<yy<y-.25*h and L<xx-5*h and R>xx-.12*h]
            for a,L,R in cross:
                for z,l,rr in cross:
                    if not .45*h<z-a<2.5*h or not abs(l-L)<2*h:continue
                    s=z-a
                    # Filled outward triangles lie immediately outside the
                    # two measured faces, not inside the material.
                    def arrow(yy,d):
                        vals=[A[round(yy)+d*j,max(0,round(xx-.23*h)):min(W,round(xx+.23*h)+1)].sum() for j in range(max(3,round(.1*h)),max(6,round(.65*h))) if 0<=round(yy)+d*j<H]
                        return len(vals)>4 and np.percentile(vals,75)>=max(5,.15*h)
                    if not arrow(a,-1) or not arrow(z,1):continue
                    # Multiple long, regularly angled ink strokes entirely
                    # within the two parallel faces are sectional hatching.
                    left=max(0,round(max(L,l)));right=min(W,round(xx-1.2*h));mid=int((a+z)/2)
                    if right-left<4*h:continue
                    yy=np.arange(round(a+.15*s),round(z-.15*s));hits=[]
                    for sign in (-1,1):
                        for c in range(left+round(s),right-round(s),max(1,round(.05*h))):
                            xs=np.rint(c+sign*(yy-mid)).astype(int)
                            if (A[yy,xs]|A[yy,xs-1]|A[yy,xs+1]).mean()>.85:hits.append(c)
                        if len(hits)>3 and len([1 for u,v in zip(sorted(hits),sorted(hits)[1:]) if v-u>.20*h])>=3:break
                        hits=[]
                    if not hits:continue
                    v=p['value'];up=str(p['upper_deviation']);lo=str(p['lower_deviation'])
                    tol=f'公差为±{up.lstrip("+")} mm' if up.lstrip('+')==lo.lstrip('-') else f'上偏差为{up} mm，下偏差为{lo} mm'
                    desc=f'剖视图中两平行板面的厚度为{v} mm，{tol}。'
                    p['type']='厚度';p['description']=desc;r['description']=desc
                    why='剖视标识、两平行板面、重复剖面线以及外置双箭头'
                    r.setdefault('evidence',{})['section_thickness_finish']={'rule':why};out.append([r['id'],why]);break
                else:continue
                break
            else:continue
            break
    return out


def raster_edge_two_leaders_finish(data,lines,source,page=1,*,image=None):
    """Confirm a signed edge requirement when two separate filled-arrow
    leaders emerge from the ISO edge symbol. Never infer a missing number."""
    import re
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    rows=data.get('items',[]);out=[]
    for r in rows:
        p=r.get('parsed',{});b=r.get('bbox_px');val=str(p.get('value'))
        if not b or p.get('type')!='距离' or not re.fullmatch(r'0\.\d+',val) or p.get('reference') or p.get('basic') or p.get('upper_deviation') or p.get('lower_deviation'):continue
        if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        x,y,X,Y=b;h=Y-y
        if not 14<h<90 or X-x<1.1*h:continue
        reads=[]
        for l in lines:
            bb=l.get('bbox_px')
            if not bb or abs((bb[0]+bb[2]-x-X)/2)>.5*h or abs((bb[1]+bb[3]-y-Y)/2)>.35*h:continue
            for z in [l]+l.get('ocr_alternatives',[]):
                if str(z.get('text','')).strip().replace('−','-')=='-'+val and float(z.get('confidence') or 0)>=.94:reads.append(z.get('ocr_pass'))
        if len(set(reads))<2:continue
        x0=max(0,int(x-13*h));x1=min(image.width,int(X+9*h));y0=max(0,int(y-1.4*h));y1=min(image.height,int(Y+10*h))
        A=np.asarray(image.crop((x0,y0,x1,y1)).convert('L'))<135;H,W=A.shape
        k=max(10,round(.48*h))
        def segs(v):
            M=binary_opening(A,structure=np.ones((k,1) if v else (1,k)))
            return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not v else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
        F,V=segs(False),segs(True)
        found=False
        for vx,vy,vY in V:
            if not x-1.0*h<vx<x-.15*h or vy>y-.2*h or vY<Y-.1*h or not 1*h<vY-vy<2.5*h:continue
            for hy,L,R in F:
                if not abs(hy-vY)<.12*h or abs(L-vx)>.10*h or not 1.1*h<R-L<2.4*h:continue
                for sy,S,T in F:
                    if not .12*h<sy-hy<.36*h or not .08*h<vx-S<.5*h or abs(T-R)>.15*h:continue
                    # True filled leaders follow straight rays down from the
                    # common elbow. Their arrowheads thicken before the tip.
                    cx=round(S-x0);cy=round(sy-y0)
                    yy=np.arange(cy+round(.5*h),min(H,cy+round(9*h)))
                    if len(yy)<3*h:continue
                    slopes=[];rad=max(2,round(.06*h));wr=max(5,round(.22*h))
                    for slope in np.arange(-1.5,1.501,.005):
                        xx=np.rint(cx+slope*(yy-cy)).astype(int)
                        if min(xx)<wr or max(xx)>=W-wr:continue
                        stroke=np.logical_or.reduce([A[yy,xx+i] for i in range(-rad,rad+1)])
                        if stroke[:round(2*h)].mean()<.90:continue
                        width=np.sum([A[yy,xx+i] for i in range(-wr,wr+1)],axis=0)
                        for j in range(round(2.5*h),len(yy)-5):
                            if stroke[:j].mean()<.92:break
                            if width[j:j+4].min()>=max(5,.15*h) and np.median(width[max(0,j-round(.7*h)):j-5])<=max(4,.10*h):
                                slopes.append(float(slope));break
                    groups=[]
                    for s in sorted(slopes):
                        if not groups or s-groups[-1][-1]>.045:groups.append([s])
                        else:groups[-1].append(s)
                    if len(groups)==2 and np.mean(groups[1])-np.mean(groups[0])>.18 and all(len(g)>=2 for g in groups):
                        desc=f'图示两处所指边缘均采用-{val} mm的边缘要求。'
                        p.update(type='边缘要求',value='-'+val,display_value='-'+val,quantity=2,unit='mm',description=desc)
                        r['description']=desc
                        why='两个独立OCR负号证据、实际L形边缘符号、两个独立引出箭头'
                        r.setdefault('evidence',{})['edge_two_leaders_finish']={'rule':why};out.append([r['id'],why]);found=True;break
                if found:break
            if found:break
    return out


def raster_datum_frame_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Recover horizontal datum frames only with a closed cell chain,
    verified original marker, actual symbol pixels and per-cell text.
    A missed datum may be reread by same-page glyph agreement."""
    import copy, re, math
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None or not markers:return []
    rows=data.get('items',[]);out=[];W,H=image.size
    obs=[(str(l.get('text','')).strip(),l['bbox_px'],float(l.get('confidence') or 0)) for l in lines if l.get('bbox_px')]
    cand=[(t,b,c,m) for t,b,c in obs if c>=.80 and (m:=re.fullmatch(r'([QØ⌀Φ@&]?)(0\.\d+)\s*(CZ)?',t.replace(' ',''),re.I)) and (m[1] or m[3]) and b[2]-b[0]>b[3]-b[1]]
    if not cand:return []
    A=_rgb_max(image)<150
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def overlap(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def groups(ids):
        return [int(round(np.median(q))) for q in np.split(ids,np.where(np.diff(ids)>2)[0]+1) if len(q)]
    def comps(a):
        L,n=ndi.label(a,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield s,L[s]==i
    def component(a):
        cs=[c for s,c in comps(a) if c.sum()>5]
        if len(cs)!=1:return None
        return cs[0]
    def holes(c):
        return [(s,h) for s,h in comps(ndi.binary_fill_holes(c)&~c) if h.sum()>=4]
    def canonical(c):
        if c is None or min(c.shape)<3:return None
        return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,36),Image.Resampling.NEAREST))>0
    templates={}
    for t,b,c in obs:
        if c<.93 or not re.fullmatch('[A-Z]',t):continue
        x,y,X,Y=map(round,b);mask=component(A[max(0,y):min(H,Y),max(0,x):min(W,X)])
        q=canonical(mask)
        if q is not None:templates.setdefault(t,[]).append(q)
    def read_datum(box):
        x,y,X,Y=box
        ts=set(t for t,b,c in obs if c>=.80 and re.fullmatch('[A-Z](?:-[A-Z])?',t) and x<ctr(b)[0]<X and y<ctr(b)[1]<Y and overlap(box,b)>.70)
        if len(ts)==1:return ts.pop()
        if ts:return None
        # Require two independently read examples of the same character.
        glyph=component(A[y+3:Y-3,x+3:X-3]);q=canonical(glyph)
        if q is None:return None
        scores={}
        for t,qs in templates.items():
            if len(qs)<2:continue
            vals=[]
            for u in qs:
                vals.append(max(min((q & ndi.binary_dilation(v)).sum()/max(1,q.sum()),(v & ndi.binary_dilation(q)).sum()/max(1,v.sum())) for dx in (-1,0,1) for dy in (-1,0,1) for v in (np.roll(u,(dy,dx),(0,1)),)))
            scores[t]=sorted(vals,reverse=True)[1]
        ranked=sorted(scores,key=scores.get,reverse=True)
        if not ranked or scores[ranked[0]]<.83 or len(ranked)>1 and scores[ranked[0]]-scores[ranked[1]]<.14:return None
        return ranked[0]
    def sym_type(a):
        c=component(a)
        if c is None:return None
        h,w=c.shape
        if not .65<w/h<1.40 or h<.46*a.shape[0]:return None
        hs=holes(c)
        pts=[(np.mean(np.where(z)[1])+s[1].start,np.mean(np.where(z)[0])+s[0].start,z.sum()) for s,z in hs]
        if len(pts)==4:
            groups4={(int(x>w/2),int(y>h/2)) for x,y,_ in pts}
            if len(groups4)==4 and max(k[2] for k in pts)/min(k[2] for k in pts)<2.5 and c[h//2-1:h//2+2,:].any(axis=0).mean()>.85 and c[:,w//2-1:w//2+2].any(axis=1).mean()>.85:
                return '位置度'
        if 1<=len(pts)<=2 and all(x>.46*w and y<.58*h for x,y,_ in pts):
            yy,xx=np.where(c)
            if np.corrcoef(xx,yy)[0,1]<-.72 and c[-max(2,h//5):,:max(2,w//4)].sum()>0 and c[:max(2,h//4),-max(2,w//4):].sum()>0:return '圆跳动'
        return None
    def diameter(a):
        for s,c in comps(a):
            h,w=c.shape
            if h<.50*a.shape[0] or not .42<w/h<1.1:continue
            hs=holes(c)
            if len(hs)!=2:continue
            a0,b0=hs;cy=[(q[0].start+q[0].stop)/2 for q,z in hs];cx=[(q[1].start+q[1].stop)/2 for q,z in hs]
            if .45<a0[1].sum()/b0[1].sum()<2.22 and abs(cx[0]-cx[1])>.12*w and abs(cy[0]-cy[1])>.045*h:return True
        return False
    for raw,b,conf,m in cand:
        x,y,X,Y=b;h=Y-y
        if not 10<h<100:continue
        x0=max(0,int(x-4*h));x1=min(W,int(X+9*h));y0=max(0,int(y-.65*h));y1=min(H,int(Y+.65*h))
        u=max(x0,round(x-1.4*h));v=min(x1,round(X+.3*h))
        q=A[y0:y1,u:v]
        if not q.size:continue
        hs=np.where(q.mean(axis=1)>.91)[0]+y0
        top=[i for i in hs if y-.6*h<i<y+.10*h];bot=[i for i in hs if Y-.10*h<i<Y+.60*h]
        if not top or not bot:continue
        t=max(top);B=min(bot)
        if not .85*h<B-t<1.85*h:continue
        vs=np.where(A[t:B+1,x0:x1].mean(axis=0)>.86)[0]+x0
        es=groups(vs);left=[i for i in es if x-3.5*h<i<x-.10*h];right=[i for i in es if X-.07*h<i<X+9*h]
        if len(left)<2 or not right:continue
        L,S=left[-2:];R=right[0]
        if not .65*h<S-L<2.4*h or not 1.1*h<R-S<4.8*h:continue
        if not all(A[k-1:k+2,L:R+1].any(axis=0).mean()>.97 for k in (t,B)):continue
        typ=sym_type(A[t+3:B-2,L+3:S-2])
        if typ=='位置度':
            if not m[1] or m[3] or not diameter(A[t+3:B-2,S+3:min(R-2,round(x+1.20*h))]):continue
        elif typ=='圆跳动':
            if m[1] or not m[3]:continue
        else:continue
        last=R;datums=[]
        for e in right[1:]:
            if not .65*h<e-last<2.7*h or not all(A[k-1:k+2,last:e+1].any(axis=0).mean()>.96 for k in (t,B)):break
            datum=read_datum([last,t,e,B])
            if not datum:
                datums=[];break
            datums.append(datum);last=e
        # No partially understood cells. At least two actual datum cells.
        if len(datums)<2:continue
        box=list(map(int,[L,t,last,B]))
        if any(r.get('bbox_px') and overlap(box,r['bbox_px'])>.40 for r in rows):continue
        mark=[z for z in markers if z.get('bbox_px') and z.get('number') is not None and L<ctr(z['bbox_px'])[0]<last and 0<ctr(z['bbox_px'])[1]-B<1.8*h and z['bbox_px'][1]>B-.10*h]
        if len(mark)!=1:continue
        mk=mark[0];n=str(mk['number'])
        if any(str(r.get('source_number'))==n or str(r.get('number'))==n for r in rows):continue
        qty=1
        if typ=='圆跳动':
            qt=[int(mm[1]) for z,q,c in obs if c>=.85 and (mm:=re.fullmatch(r'(\d+)\s*[xX×]',z)) and L-.1*h<q[0]<S and .05*h<t-q[3]<1.5*h]
            if len(set(qt))!=1 or qt[0]<2:continue
            qty=qt[0]
        val=m[2];mods=['CZ'] if m[3] else [];val=('Ø' if typ=='位置度' else '')+val
        desc=f'图示'+(f'{qty}处' if qty>1 else '所指')+'特征相对于基准'+'、'.join(datums)+'的'+typ+('公差带直径' if typ=='位置度' else '公差')+'为'+val+' mm'+('，采用公共公差带CZ' if mods else '')+'。'
        p=dict(type=typ,value=val,display_value=val,quantity=qty,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=datums,modifiers=mods,context='gdt',feature='position' if typ=='位置度' else 'circular_runout',description=desc,status='review',raw_text=raw,normalized_text=raw)
        why='闭合多格公差框、实际形位符号、逐格基准字形及原图编号'
        rid=f'DF-{L}-{t}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=box,bbox_scope='whole_annotation',raw_texts=[raw,*datums],description=desc,source_number=n,number=n,display_number=n,number_kind='original',suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'datum_frame_finish':{'rule':why},'numbering':{'number':n,'bbox_px':mk['bbox_px'],'shape':mk.get('shape'),'status':'proposed_link','needs_review':True}}))
        out.append([rid,typ,n])
    return out


def raster_general_roughness_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Recover the numeric value of a general roughness callout when OCR
    missed Rz. Require an adjacent Rz reading, both prefix glyphs and the
    physical circled roughness symbol attached to the overline."""
    import copy,re,math
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None:return []
    rows=data.get('items',[]);W,H=image.size
    obs=[(str(l.get('text','')).strip(),l['bbox_px'],float(l.get('confidence') or 0)) for l in lines if l.get('bbox_px')]
    nums=[(t,b) for t,b,c in obs if c>=.96 and re.fullmatch(r'\d{1,3}(?:\.\d+)?',t)]
    refs=[(t,b) for t,b,c in obs if c>=.90 and re.fullmatch(r'Rz\s*\d+(?:\.\d+)?',t,re.I)]
    if not nums or not refs:return []
    rgb=np.asarray(image.convert('RGB'));A=rgb.max(2)<155;out=[]
    rgb=rgb.astype('int16');red0=(rgb[:,:,0]>130)&(rgb[:,:,0]-rgb[:,:,1]>55)&(rgb[:,:,0]-rgb[:,:,2]>55);del rgb
    def comps(a):
        L,n=ndi.label(a,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield [s[1].start,s[0].start,s[1].stop,s[0].stop],L[s]==i
    def cb(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((18,28),Image.Resampling.NEAREST))>0
    def score(a,b):
        a=canon(a);b=canon(b)
        return max(min((a & ndi.binary_dilation(v)).sum()/max(1,a.sum()),(v & ndi.binary_dilation(a)).sum()/max(1,v.sum())) for dx in (-1,0,1) for dy in (-1,0,1) for v in (np.roll(b,(dy,dx),(0,1)),))
    def overlaps(b,c):
        return max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))/max(1,min((b[2]-b[0])*(b[3]-b[1]),(c[2]-c[0])*(c[3]-c[1])))
    for rotate in (False,True):
        P=np.rot90(A,3) if rotate else A
        red=np.rot90(red0,3) if rotate else red0
        def tr(b):return [H-b[3],b[0],H-b[1],b[2]] if rotate else list(b)
        def inv(b):return [b[1],H-b[2],b[3],H-b[0]] if rotate else list(b)
        def circle_digits(q):
            hh,ww=q.shape
            if min(hh,ww)<16 or not .8<ww/hh<1.25:return []
            yy,xx=np.indices(q.shape);rad=((xx-(ww-1)/2)/(ww/2))**2+((yy-(hh-1)/2)/(hh/2))**2
            # The outer ring must be red around almost its whole circumference.
            angles=np.arctan2((yy-(hh-1)/2)/hh,(xx-(ww-1)/2)/ww)
            if sum(bool((q & (rad>.73**2) & (angles>=lo) & (angles<lo+np.pi/8)).any()) for lo in np.arange(-np.pi,np.pi,np.pi/8))<15:return []
            cs=[(gb,c) for gb,c in comps(q & (rad<.79**2)) if .38*hh<c.shape[0]<.79*hh and .16*ww<c.shape[1]<.52*ww]
            cs.sort(key=lambda k:k[0][0]);return cs
        templates={}
        for mk in markers:
            no=str(mk.get('number',''))
            if not re.fullmatch(r'\d',no) or mk.get('number_status')=='conflict' or no not in [str(z) for z in mk.get('ocr_numbers',[])]:continue
            bb=mk.get('bbox_px')
            if not bb:continue
            x0,y0,x1,y1=map(round,tr(bb));q=red[max(0,y0-3):min(red.shape[0],y1+3),max(0,x0-3):min(red.shape[1],x1+3)]
            if not q.any():continue
            yy,xx=np.where(q);q=q[yy.min():yy.max()+1,xx.min():xx.max()+1]
            gs=circle_digits(q)
            if len(gs)==1:templates[no]=gs[0][1]
        def nearby_original(lx,By,h):
            if len(templates)<3:return None,None
            u=max(0,round(lx-2.6*h));v=max(0,round(By-2.1*h));R=min(red.shape[1],round(lx+3.4*h));B=min(red.shape[0],round(By+1.7*h))
            opts=[]
            for bb,c in comps(red[v:B,u:R]):
                box=[bb[0]+u,bb[1]+v,bb[2]+u,bb[3]+v];xx,yy=cb(box)
                if not .9*h<bb[3]-bb[1]<2.8*h or not abs(xx-lx)<1.6*h or not abs(yy-By)<1.2*h:continue
                gs=circle_digits(c)
                if len(gs)!=2:continue
                nums=[]
                for _,g in gs:
                    sc=sorted(((score(g,t),n) for n,t in templates.items()),reverse=True)
                    rawscore=sorted(((max((canon(g)&v).sum()/max(1,(canon(g)|v).sum()) for dx in (-1,0,1) for dy in (-1,0,1) for v in (np.roll(canon(t),(dy,dx),(0,1)),)),n) for n,t in templates.items()),reverse=True)
                    if sc[0][0]<.89 or sc[0][0]-sc[1][0]<.08 or rawscore[0][1]!=sc[0][1] or rawscore[0][0]<.55 or rawscore[0][0]-rawscore[1][0]<.10:break
                    nums.append(sc[0][1])
                if len(nums)!=2:continue
                no=''.join(nums)
                if no.startswith('0') or any(str(z.get('source_number'))==no or str(z.get('number'))==no for z in rows):continue
                opts.append((no,inv(box)))
            return opts[0] if len(opts)==1 else (None,None)
        rr=[]
        for text,b in refs:
            q=tr(b);x,y,X,Y=q;s=Y-y
            if not 8<s<100 or X-x<1.4*s:continue
            u=max(0,round(x-.1*s));v=max(0,round(y-.12*s));r=min(P.shape[1],round(X+.1*s));B=min(P.shape[0],round(Y+.12*s))
            gs=[(bb,c) for bb,c in comps(P[v:B,u:r]) if (.30 if rotate else .38)*s<bb[3]-bb[1]<1.35*s and (.10 if rotate else .14)*s<bb[2]-bb[0]<.82*s]
            gs.sort(key=lambda q:q[0][0])
            if len(gs)<(2 if rotate else 3):continue
            rr.append((q,gs[0][1],gs[1][1]))
        for val,b in nums:
            q=tr(b);x,y,X,Y=q;h=Y-y
            if not 8<h<70 or not .7*h<X-x<4*h:continue
            near=[(z,R,Z) for z,R,Z in rr if 2*h<z[0]-X<22*h and abs(cb(z)[1]-cb(q)[1])<.65*h]
            if not near:continue
            if any(r.get('bbox_px') and overlaps(b,r['bbox_px'])>.30 for r in rows):continue
            u=max(0,round(x-7*h));v=max(0,round(y-1.0*h));r=min(P.shape[1],round(X+1.4*h));B=min(P.shape[0],round(Y+3.0*h))
            if r<=u or B<=v:continue
            Q=P[v:B,u:r];cs=list(comps(Q))
            for box,M in cs:
                lx,ly,Rx,By=[box[0]+u,box[1]+v,box[2]+u,box[3]+v]
                if not (ly<y+.10*h and y-1*h<ly and Rx>X-.7*h and lx<x-3*h and By>Y+.6*h):continue
                # A long overline, joined to a V with a circular ring.
                if M[:max(2,round(.22*h)),:].sum(axis=1).max()<2.4*h:continue
                holes=[(bb,c) for bb,c in comps(ndi.binary_fill_holes(M)&~M) if .34*h<bb[2]-bb[0]<1.5*h and .34*h<bb[3]-bb[1]<1.5*h and .65<(bb[2]-bb[0])/(bb[3]-bb[1])<1.5 and c.mean()>.64 and .45<c[:max(1,c.shape[0]//3)].sum()/max(1,c[-max(1,c.shape[0]//3):].sum())<1.8]
                if not holes:continue
                if not any(lx+bb[2]<x-2*h and ly+bb[1]>y+.4*h for bb,c in holes):continue
                glyphs=[(gb,c) for gb,c in cs if x-4*h<gb[0]+u<x-.25*h and y-.25*h<gb[1]+v<y+.45*h and abs(gb[3]+v-Y)<.25*h and .35*h<gb[3]-gb[1]<1.35*h and .15*h<gb[2]-gb[0]<.8*h]
                glyphs.sort(key=lambda g:g[0][0])
                if len(glyphs)!=2:continue
                (rb,R),(zb,Z)=glyphs
                if not any(score(R,r0)>=.75 and score(Z,z0)>=.70 for _,r0,z0 in near):continue
                full=inv([rb[0]+u,min(y,rb[1]+v),X,max(Y,rb[3]+v)])
                if any(r.get('bbox_px') and overlaps(full,r['bbox_px'])>.30 for r in rows):continue
                desc=f'未单独标注的表面，其一般表面粗糙度Rz为{val} μm。'
                p=dict(type='表面粗糙度',value='Rz '+val,display_value='Rz '+val,quantity=1,unit='μm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=val,normalized_text='Rz '+val)
                why='原始数字OCR、同页Rz字形复核及圆圈粗糙度符号与上横线'
                rid=f'GR-{round(full[0])}-{round(full[1])}'
                rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,full)),bbox_scope='whole_annotation',raw_texts=[val],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'general_roughness_finish':{'rule':why}}))
                no,markerbox=nearby_original(lx,By,h)
                if no:
                    row=rows[-1];row.update(source_number=no,number=no,display_number=no,number_kind='original')
                    row['evidence']['numbering']={'number':no,'bbox_px':markerbox,'shape':'circle','status':'proposed_link','needs_review':True}
                    row['evidence']['general_roughness_finish']['marker_rule']='同页原始红圈数字字形匹配'
                out.append([rid,val,no]);break
    return out


def raster_edge_limits_finish(data, lines, source, page=1, *, image=None, markers=()):
    """Read isolated ISO edge notes from their actual L and leader.
    Digit templates come exclusively from independently read page text.
    No guessed sign, decimal point, range endpoint or marker number."""
    import copy, math, re
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None:return []
    rows=data.get('items',[]);W,H=image.size
    obs=[(str(l.get('text','')).strip().replace(' ','').replace('−','-'),l['bbox_px'],float(l.get('confidence') or 0)) for l in lines if l.get('bbox_px')]
    A=_rgb_max(image)<155
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def comp(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield [s[1].start,s[0].start,s[1].stop,s[0].stop],L[s]==i
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((18,30),Image.Resampling.NEAREST))>0
    def similarity(a,b):
        if not .55<(a.shape[1]/a.shape[0])/(b.shape[1]/b.shape[0])<1.8:return 0.,0.
        a=canon(a);b=canon(b);d=ndi.binary_dilation
        vals=[(min((a & d(v)).sum()/max(1,a.sum()),(v & d(a)).sum()/max(1,v.sum())),(a&v).sum()/max(1,(a|v).sum())) for dx in (-1,0,1) for dy in (-1,0,1) for v in (np.roll(b,(dy,dx),(0,1)),)]
        return max(vals,key=lambda q:.6*q[0]+.4*q[1])
    def holes(c):return sum(1 for _,z in comp(ndi.binary_fill_holes(c)&~c) if z.sum()>=3)
    def tr(b,rot):
        if rot==1:return [H-b[3],b[0],H-b[1],b[2]]
        if rot==2:return [b[1],W-b[2],b[3],W-b[0]]
        return list(b)
    def inv(b,rot):
        if rot==1:return [b[1],H-b[2],b[3],H-b[0]]
        if rot==2:return [W-b[3],b[0],W-b[1],b[2]]
        return list(b)
    P=[A,np.rot90(A,3),np.rot90(A,1)]
    bank={}
    # Gather only geometrically consistent, exact-length OCR strings.
    for rot,M in enumerate(P):
        H0,W0=M.shape
        for text,b,conf in obs:
            if conf<.975 or not re.fullmatch(r'[-+]?\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?)?',text) or len(text)>8:continue
            x,y,X,Y=tr(b,rot);h=Y-y
            if not 8<h<90 or not .35*h<X-x<9*h:continue
            u=max(0,round(x-.10*h));v=max(0,round(y-.12*h));r=min(W0,round(X+.10*h));B=min(H0,round(Y+.12*h))
            if r<=u or B<=v:continue
            gs=[(gb,c) for gb,c in comp(M[v:B,u:r]) if c.sum()>=1 and gb[0]>0 and gb[2]<r-u and gb[1]>0 and gb[3]<B-v]
            gs.sort(key=lambda a:a[0][0])
            if len(gs)!=len(text):continue
            tall=[c.shape[0] for (gb,c),t in zip(gs,text) if t.isdigit()]
            if not tall:continue
            size=float(np.median(tall))
            if size<7 or not all(.72*size<q<1.28*size for q in tall):continue
            good=True
            for (gb,c),t in zip(gs,text):
                h0,w0=c.shape
                if t.isdigit() and not .06<w0/h0<.89:good=False
                if t=='.' and not h0<.28*size:good=False
                if t in '-+' and not .06*size<w0<.65*size:good=False
            if not good:continue
            for (gb,c),t in zip(gs,text):
                if t.isdigit():bank.setdefault(t,[]).append((c,holes(c),rot,b))
    if len(bank)<5:return []
    def digit(c,box,rot):
        hh=holes(c);scores=[]
        for t,qs in bank.items():
            vs=[]
            for q,n,r,b in qs:
                # Do not learn from the very glyph being decoded.
                if ov(inv(box,rot),b)>.58:continue
                if n!=hh and min(c.shape[0],q.shape[0])>=14:continue
                if not .5<c.shape[0]/q.shape[0]<2.0:continue
                a,z=similarity(c,q)
                if a:vs.append((.60*a+.40*z,a,z))
            if vs:scores.append((max(vs),t))
        scores.sort(reverse=True)
        if not scores:return None
        (s,a,z),t=scores[0]
        if a<.83 or z<.48 or (len(scores)>1 and s-scores[1][0][0]<.065):return None
        return t
    out=[]
    for rot,M in enumerate(P):
        H0,W0=M.shape
        L,n=ndi.label(M,np.ones((3,3),bool));ss=ndi.find_objects(L)
        rough=[]
        for row in rows:
            if row.get('parsed',{}).get('type')=='表面粗糙度' and row.get('bbox_px'):rough.append(tr(row['bbox_px'],rot))
        # Only closed or explicitly OCR-observed roughness context for a
        # general note; do not treat bracketed alternative notes as general.
        for idx,s in enumerate(ss,1):
            y,x=s[0].start,s[1].start;Y,X=s[0].stop,s[1].stop;h=Y-y;w=X-x
            if not (14<h<140 and .65<w/h<1.45):continue
            c=L[s]==idx
            if c[:,:max(2,round(w*.12))].any(axis=1).mean()<.93 or c[-max(2,round(h*.12)):,:].any(axis=0).mean()<.93:continue
            if c[:round(.85*h),round(.15*w):].sum()>c.sum()*.08:continue
            # Under the L base a second horizontal run continues toward a
            # slanted leader. This distinguishes the edge symbol from letters.
            u=max(0,round(x-.95*w));v=max(0,Y+round(.035*h));r=min(W0,round(X+.14*w));B=min(H0,round(Y+.30*h))
            Q=M[v:B,u:r]
            if not Q.size:continue
            found=[]
            for k,line in enumerate(Q):
                a=np.flatnonzero(np.diff(np.r_[False,line,False].astype('int8'))!=0)
                for i,j in zip(a[::2],a[1::2]):
                    if i+u<x-.03*w and j+u>X-.20*w and j+u<X+.13*w and j-i>.9*w:found.append((k+v,i+u,j+u))
            if not found:continue
            sy,sx,sX=found[0]
            # Require actual ink extending below-left from the second line.
            ly=np.arange(sy+2,min(H0,sy+round(1.25*h)))
            if len(ly)<.35*h:continue
            if not any(np.mean([M[yy,max(0,round(sx-(yy-sy)*a)-1):min(W0,round(sx-(yy-sy)*a)+2)].any() for yy in ys])>.78 for a in np.arange(.20,1.65,.05) for ys in (ly[:max(2,round(.35*h))],np.arange(max(0,sy-round(.35*h)),sy-1)) if len(ys)>2):continue
            # All complete glyph components in the area immediately above L.
            glyph=[]
            for i,sl in enumerate(ss,1):
                xx,yy=sl[1].start,sl[0].start;XX,YY=sl[1].stop,sl[0].stop
                if x<xx and XX<x+1.65*w and y-.28*h<yy and YY<Y-.01*h:
                    glyph.append(([xx,yy,XX,YY],L[sl]==i))
            tall=[(b,g) for b,g in glyph if .28*h<g.shape[0]<.63*h and .045*h<g.shape[1]<.32*h]
            if len(tall) not in (2,4):continue
            tall.sort(key=lambda a:ctr(a[0])[1]);groups=[tall[:2]] if len(tall)==2 else [tall[:2],tall[2:]]
            values=[];allboxes=[]
            for group in groups:
                group=sorted(group,key=lambda a:a[0][0]);(a,z),(b,g)=group;hh=z.shape[0]
                if abs(ctr(a)[1]-ctr(b)[1])>.15*hh or not .8<hh/g.shape[0]<1.25 or not .55*hh< b[0]-a[2]<1.15*hh:break
                # The first glyph must be a narrow zero-shaped ring.
                if holes(z)!=1 or not .22<z.shape[1]/hh<.60:break
                hs=[(bb,gg) for bb,gg in comp(ndi.binary_fill_holes(z)&~z) if gg.sum()>2]
                if len(hs)!=1 or hs[0][1].shape[0]<.64*hh:break
                minus=[(q,k) for q,k in glyph if x<q[0]<q[2]<a[0] and .20*hh<k.shape[1]<.50*hh and k.shape[0]<(.22 if hh<16 else .15)*hh and k.shape[1]>1.4*k.shape[0] and abs(ctr(q)[1]-ctr(a)[1])<.16*hh]
                dot=[(q,k) for q,k in glyph if a[2]<q[0]<q[2]<b[0] and k.shape[0]<.20*hh and k.shape[1]<.20*hh and abs(q[3]-a[3])<.15*hh]
                if len(minus)!=1 or len(dot)!=1:break
                d=digit(g,b,rot)
                if d is None:break
                values.append('-0.'+d);allboxes.extend([a,b,minus[0][0],dot[0][0]])
            if len(values)!=len(groups):continue
            if len(values)==2 and not float(values[0])>float(values[1]):continue
            text=' / '.join(values);value='/'.join(values)
            box=[min(q[0] for q in allboxes),min(q[1] for q in allboxes),max(q[2] for q in allboxes),max(q[3] for q in allboxes)]
            full=inv([x,min(y,box[1]),max(X,box[2]),Y],rot)
            owners=[a for a in rows if a.get('bbox_px') and ov(full,a['bbox_px'])>.35]
            if len(owners)>1 or any(not safe(a) for a in owners):continue
            old=owners[0] if owners else None
            if old and old.get('parsed',{}).get('type')=='边缘要求':continue
            if old and (old.get('parsed',{}).get('type') not in ('距离','待确认') or old.get('parsed',{}).get('reference') or old.get('parsed',{}).get('upper_deviation') is not None):continue
            mc=[]
            for mk in markers:
                if not mk.get('bbox_px') or mk.get('number') is None:continue
                q=tr(mk['bbox_px'],rot);cx,cy=ctr(q)
                if box[2]-.12*h<q[0]<box[2]+.95*h and box[1]-.45*h<cy<box[3]+.55*h:mc.append(mk)
            mk=mc[0] if len(mc)==1 else None
            n=str(mk['number']) if mk else None
            if n and any(a is not old and str(a.get('source_number'))==n for a in rows):continue
            general=False
            if not mk:
                if old or len(values)!=1:continue
                # nearest first edge symbol to the right of the roughness
                # note, and no already recovered general edge requirement.
                near=[q for q in rough if 0<x-q[2]<18*h and abs(ctr(q)[1]-ctr(box)[1])<1.1*h]
                if not near or any(a.get('parsed',{}).get('type')=='边缘要求' and a.get('source_number') is None for a in rows):continue
                general=True
            desc=(f'未单独说明的边缘采用图示{value} mm边缘要求。' if general else f'图示所指边缘的边缘尺寸范围为{values[1]}～{values[0]} mm。' if len(values)==2 else f'图示所指边缘采用{value} mm的边缘要求。')
            p=dict(type='边缘要求',value=value,display_value=value,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=text,normalized_text=value)
            why='独立L形边缘符号、双横线和引线、负号及小数点实物像素、同页数字字形'
            rid=f'EL-{round(full[0])}-{round(full[1])}'
            rr=copy.deepcopy(old) if old else {}
            rr.update(id=rr.get('id') or rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,full)),bbox_scope='whole_annotation',raw_texts=[text],description=desc,source_number=n or rr.get('source_number'),number=n or rr.get('number'),suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why])
            rr.setdefault('evidence',{})['edge_limits_finish']={'rule':why}
            if mk:rr['evidence']['numbering']={'number':n,'bbox_px':mk['bbox_px'],'shape':mk.get('shape'),'status':'proposed_link','needs_review':True}
            if old:rows[rows.index(old)]=rr
            else:rows.append(rr)
            out.append([rr['id'],value,n])
    return out


def raster_enclosed_flatness_finish(data, lines, source, page=1, *, image=None):
    """Confirm a flatness frame even when a capsule enclosure surrounds it.
    Use the straight frame edges and the enclosed slanted parallelogram."""
    import re
    from scipy import ndimage as ndi
    if image is None:return []
    W,H=image.size;A=_rgb_max(image)<155;out=[]
    obs=[(str(l.get('text','')).strip(),l['bbox_px'],float(l.get('confidence') or 0)) for l in lines if l.get('bbox_px')]
    def tr(b,rot):
        if rot==1:return [H-b[3],b[0],H-b[1],b[2]]
        if rot==2:return [b[1],W-b[2],b[3],W-b[0]]
        return list(b)
    def inv(b,rot):
        if rot==1:return [b[1],H-b[2],b[3],H-b[0]]
        if rot==2:return [W-b[3],b[0],W-b[1],b[2]]
        return list(b)
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def group(q):
        return [int(round(np.median(a))) for a in np.split(q,np.where(np.diff(q)>1)[0]+1) if len(a)]
    def symbol(q,h):
        L,n=ndi.label(q,np.ones((3,3),bool))
        for j,s in enumerate(ndi.find_objects(L),1):
            if s is None:continue
            c=L[s]==j;hh,ww=c.shape
            if not .45*h<hh<1.26*h or not 1.3<ww/hh<2.7:continue
            hole=ndi.binary_fill_holes(c)&~c
            if not .20<hole.mean()<.79:continue
            ys=np.arange(hh);a=np.argmax(c,axis=1);b=ww-1-np.argmax(c[:,::-1],axis=1)
            if hh<8:continue
            k=max(2,hh//5);p=slice(k,hh-k)
            m=np.polyfit(ys[p],a[p],1);n=np.polyfit(ys[p],b[p],1)
            if .25<abs(m[0])<1.8 and abs(m[0]-n[0])<.24 and np.std(a[p]-np.polyval(m,ys[p]))<.13*hh and np.std(b[p]-np.polyval(n,ys[p]))<.13*hh:return True
        return False
    for row in data.get('items',[]):
        p=row.get('parsed',{});bb=row.get('bbox_px');val=str(p.get('value',''))
        if not bb or p.get('type')!='距离' or not re.fullmatch(r'0\.\d+',val) or p.get('reference') or p.get('basic') or p.get('upper_deviation') is not None:continue
        if any(row.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        # Use wider independent text observation for the frame line search.
        textboxes=[b for t,b,c in obs if c>.95 and t.replace(' ','')==val and ov(b,bb)>.6]
        if not textboxes:continue
        b=max(textboxes,key=lambda q:(q[2]-q[0])*(q[3]-q[1]));done=False
        for rot,M in enumerate((A,np.rot90(A,3),np.rot90(A,1))):
            x,y,X,Y=tr(b,rot);h=Y-y
            if not 8<h<75 or not 1.3*h<X-x<6*h:continue
            H0,W0=M.shape;u=max(0,round(x-4*h));v=max(0,round(y-.9*h));R=min(W0,round(X+1.8*h));B=min(H0,round(Y+.9*h))
            q=M[v:B,max(0,round(x-.35*h)):min(W0,round(X+.35*h))]
            if not q.size:continue
            hs=group(np.where(q.mean(axis=1)>.94)[0]+v)
            tp=[a for a in hs if y-.8*h<a<y+.05*h];bt=[a for a in hs if Y-.05*h<a<Y+.8*h]
            for t in reversed(tp):
                for z in bt:
                    if not 1.1*h<z-t<1.85*h:continue
                    es=group(np.where(M[t:z+1,u:R].mean(axis=0)>.91)[0]+u)
                    left=[e for e in es if x-3.8*h<e<x-.12*h];right=[e for e in es if X+.05*h<e<X+1.6*h]
                    if len(left)!=2 or len(right)!=1:continue
                    L,S=left;E=right[0]
                    if not .95*h<S-L<2.5*h:continue
                    if not all(M[k-1:k+2,L:E+1].any(axis=0).mean()>.96 for k in (t,z)):continue
                    if not symbol(M[t+2:z-1,L+2:S-1],h):continue
                    # Capsule outer strokes must run independently above and
                    # below the two cells and a curved end must bridge them.
                    outer=[a for a in hs if .10*h<t-a<.44*h]
                    under=[a for a in hs if .10*h<a-z<.44*h]
                    if not outer or not under:continue
                    left_end=M[outer[-1]:under[0]+1,max(0,L-round(.75*h)):L]
                    right_end=M[outer[-1]:under[0]+1,E+1:min(W0,E+round(.75*h)+1)]
                    if not left_end.size or not right_end.size or left_end.any(axis=1).mean()<.60 or right_end.any(axis=1).mean()<.60:continue
                    box=inv([L,t,E,z],rot)
                    if any(r is not row and r.get('bbox_px') and ov(box,r['bbox_px'])>.40 for r in data.get('items',[])):continue
                    desc=f'图示所指表面的平面度公差为{val} mm。'
                    # Preserve both bilingual range statements when they
                    # independently agree; do not infer diameter signs from OCR.
                    en=[];de=[]
                    for txt,a,conf in obs:
                        q=tr(a,rot);cx,cy=ctr(q)
                        if conf<.88 or not L-1.0*h<cx<E+1.5*h or not z<cy<z+4*h:continue
                        m=re.fullmatch(r'Between\s*[Ø⌀g]?\s*(\d+(?:\.\d+)?)\s*and\s*[Ø⌀g]?\s*(\d+(?:\.\d+)?)',txt,re.I)
                        n=re.fullmatch(r'zwischen\s*[Ø⌀g]?\s*(\d+(?:\.\d+)?)\s*und\s*[Ø⌀g]?\s*(\d+(?:\.\d+)?)',txt,re.I)
                        if m:en.append(m.groups())
                        if n:de.append(n.groups())
                    if len(set(en)&set(de))==1:
                        a0,b0=next(iter(set(en)&set(de)));desc=f'标注所指表面在{a0}与{b0}之间的指定范围内，平面度公差为{val} mm。'
                    p.update(type='平面度',context='gdt',feature='flatness',unit='mm',quantity=1,datums=[],modifiers=[],basic=False,reference=False,display_value=val,description=desc)
                    row['description']=desc;row['bbox_px']=list(map(float,box))
                    row.setdefault('evidence',{})['enclosed_flatness_finish']={'rule':'实际双格直线公差框、封闭平行四边形符号及外侧长圆框'}
                    out.append([row['id'],'平面度']);done=True;break
                if done:break
            if done:break
    return out


def raster_roughness_marker_rerender(data,lines,source,page=1,*,image=None,markers=()):
    """Retry only an already confirmed general roughness marker on a
    normalized source render. Small raster rounding can split red digits.
    Keep the existing dimension unless the independent render agrees."""
    import copy
    import fitz
    from pathlib import Path
    from PIL import Image
    if image is None or not source or Path(source).suffix.lower()!='.pdf' or not markers:return []
    targets=[r for r in data.get('items',[]) if str(r.get('id','')).startswith('GR-') and not r.get('source_number') and r.get('bbox_px') and r.get('parsed',{}).get('type')=='表面粗糙度' and not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))]
    if not targets:return []
    W,H=image.size
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
        sx,sy=W/pg.rect.width,H/pg.rect.height
        if abs(sx/sy-1)>.025:return []
        px=pg.get_pixmap(matrix=fitz.Matrix(sx,sy),alpha=False)
        canonical=Image.frombytes('RGB',(px.width,px.height),px.samples).resize((W,H))
    trial=copy.deepcopy(data);ids={r['id'] for r in targets}
    trial['items']=[r for r in trial['items'] if r.get('id') not in ids]
    raster_general_roughness_finish(trial,lines,source,page,image=canonical,markers=markers)
    out=[]
    def overlap(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    for r in targets:
        matches=[q for q in trial['items'] if str(q.get('id','')).startswith('GR-') and q.get('source_number') and q.get('bbox_px') and overlap(r['bbox_px'],q['bbox_px'])>.85 and q.get('parsed',{}).get('value')==r.get('parsed',{}).get('value')]
        if len(matches)!=1:continue
        q=matches[0];no=str(q['source_number']);e=q.get('evidence',{}).get('numbering',{});b=e.get('bbox_px')
        if not b or any(z is not r and str(z.get('source_number'))==no for z in data.get('items',[])):continue
        x,y,X,Y=map(round,b)
        if not (0<=x<X<=W and 0<=y<Y<=H):continue
        rgb=np.asarray(image.crop((x,y,X,Y)).convert('RGB')).astype('int16')
        red=(rgb[:,:,0]>130)&(rgb[:,:,0]-rgb[:,:,1]>45)&(rgb[:,:,0]-rgb[:,:,2]>45)
        # It must be the same actual red ring in the workflow image.
        if red.mean()<.075 or not all(z.any() for z in (red[:max(2,round(red.shape[0]*.23))],red[-max(2,round(red.shape[0]*.23)):],red[:,:max(2,round(red.shape[1]*.23))],red[:,-max(2,round(red.shape[1]*.23)):])):continue
        r.update(source_number=no,number=no,display_number=no,number_kind='original',draw_new=False,suggested_new_number=None)
        r.setdefault('evidence',{})['numbering']=copy.deepcopy(e)
        r['evidence']['roughness_marker_rerender']={'rule':'同页二次规范渲染的数字字形与原页红圈位置互证'}
        out.append([r['id'],no])
    return out


def raster_nested_section_finish(data, lines, source, page=1, *, image=None):
    """Shared sectional face and two independently dimensioned thin layers.
    Require two external arrow pairs, a common face, and a hatched edge.
    No nominal values or drawing ids participate in classification.
    """
    import re
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    sections=[l['bbox_px'] for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.90 and re.fullmatch(r'\s*([A-Z])\s*[-–]\s*\1\s*',str(l.get('text','')))]
    if not sections:return []
    A=np.asarray(image.convert('L'))<130;H,W=A.shape
    rows=[]
    for r in data.get('items',[]):
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or p.get('type') not in ('长度','距离','高度','厚度') or p.get('reference') or p.get('basic') or not p.get('upper_deviation') or not p.get('lower_deviation'):continue
        if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        x,y,X,Y=b;h=X-x
        if not 14<h<100 or Y-y<2*h:continue
        if not any(0<y-s[3]<12*h and 0<X-s[0]<32*h for s in sections):continue
        rows.append((r,b,h))
    def arrow(xx,yy,d,h):
        vals=[A[round(yy)+d*j,max(0,round(xx-.23*h)):min(W,round(xx+.23*h)+1)].sum() for j in range(max(3,round(.1*h)),max(6,round(.65*h))) if 0<=round(yy)+d*j<H]
        return len(vals)>4 and np.percentile(vals,75)>=max(5,.15*h)
    out=[]
    for i,(r,b,h0) in enumerate(rows):
        for s,c,h1 in rows[i+1:]:
            h=(h0+h1)/2
            if not .65<h0/h1<1.55 or not 1.2*h<abs(b[2]-c[2])<4*h or abs(b[1]-c[1])>1.5*h:continue
            x0=max(0,int(min(b[0],c[0])-12*h));x1=min(W,int(max(b[2],c[2])+1.5*h));y0=max(0,int(min(b[1],c[1])-7*h));y1=min(H,int(max(b[3],c[3])+h))
            Q=A[y0:y1,x0:x1]
            def segs(v,k):
                M=binary_opening(Q,structure=np.ones((k,1) if v else (1,k)))
                return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not v else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
            F=segs(False,max(10,round(1.3*h)));V=segs(True,max(10,round(2*h)))
            axes=[]
            for row in (b,c):
                near=[q for q in V if abs(q[0]-row[2])<.3*h and q[1]<row[1]-2*h and q[2]>row[3]-.4*h]
                axes.append(near[0] if len(near)==1 else None)
            if None in axes:continue
            xx,xx2=[q[0] for q in axes];left,right=sorted((xx,xx2))
            tops=[z for z in F if z[1]<left-3*h and z[2]>right+.08*h and max(axes[0][1],axes[1][1])<z[0]<min(b[1],c[1])-h and arrow(xx,z[0],-1,h) and arrow(xx2,z[0],-1,h)]
            matched=False
            for top,L,R in tops:
                bottoms=[]
                for ax,row in zip(axes,(b,c)):
                    v=ax[0]
                    opts=[z for z in F if .40*h<z[0]-top<2*h and z[0]<row[1]-.25*h and z[1]<v-.25*h and z[2]>v+.08*h and arrow(v,z[0],1,h)]
                    bottoms.append(opts)
                for a in bottoms[0]:
                    for z in bottoms[1]:
                        if not .20*h<abs(a[0]-z[0])<1.2*h:continue
                        lo,hi=sorted((a[0],z[0]))
                        # The short hatched edge of the actual section may
                        # stop well before the external dimension extension.
                        yy=np.arange(round(top+.12*(lo-top)),round(lo-.12*(lo-top)))
                        if len(yy)<8:continue
                        mid=(top+lo)/2
                        good=False
                        for sign in (-1,1):
                            hits=[]
                            for u in range(max(x0+round(h),round(L+h)),round(left-2*h)):
                                xs=np.rint(u+sign*(yy-mid)).astype(int)
                                if (A[yy,xs]|A[yy,xs-1]|A[yy,xs+1]).mean()>.88:hits.append(u)
                            groups=[]
                            for u in hits:
                                if not groups or u-groups[-1][-1]>1:groups.append([u])
                                else:groups[-1].append(u)
                            thin=[np.mean(g) for g in groups if len(g)<.30*h]
                            if any(.20*h<v-u<1.4*h for u,v in zip(thin,thin[1:])):good=True;break
                        if good:matched=True;break
                    if matched:break
                if matched:break
            if not matched:continue
            for q in (r,s):
                p=q['parsed']
                if p['type']=='厚度':continue
                up=str(p['upper_deviation']);lo=str(p['lower_deviation'])
                tol=f'公差为±{up.lstrip("+")} mm' if up.lstrip('+')==lo.lstrip('-') else f'上偏差为{up} mm，下偏差为{lo} mm'
                desc=f'剖视图中两平行表面之间的厚度为{p["value"]} mm，{tol}。'
                p.update(type='厚度',description=desc);q['description']=desc
                why='剖视图共用表面、独立外置双箭头和局部剖面线'
                q.setdefault('evidence',{})['nested_section_finish']={'rule':why}
                out.append([q['id'],why])
    return out


def raster_tolerance_tail_finish(data,lines,source,page=1,*,image=None):
    """Recover a clipped final tolerance digit only with independent
    same-page digit templates and a complete, aligned tolerance glyph run."""
    import re
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None:return []
    rows=data.get('items',[]);W,H=image.size
    A=_rgb_max(image)<155
    def comp(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        return [([s[1].start,s[0].start,s[1].stop,s[0].stop],L[s]==i) for i,s in enumerate(ndi.find_objects(L),1) if s is not None]
    def trans(b,rot):
        x,y,X,Y=b
        return ([x,y,X,Y],[y,W-X,Y,W-x],[W-X,H-Y,W-x,H-y],[H-Y,x,H-y,X])[rot]
    def inv(b,rot):
        x,y,X,Y=b
        return ([x,y,X,Y],[W-Y,x,W-y,X],[W-X,H-Y,W-x,H-y],[y,H-X,Y,H-x])[rot]
    def get(M,b,pad):
        x,y,X,Y=b;h=Y-y
        u=max(0,round(x-pad*h));v=max(0,round(y-.12*h));r=min(M.shape[1],round(X+pad*h));B=min(M.shape[0],round(Y+.12*h))
        return sorted([([q[0]+u,q[1]+v,q[2]+u,q[3]+v],c) for q,c in comp(M[v:B,u:r]) if c.sum()>=1 and q[0]>0 and q[2]<r-u and q[1]>0 and q[3]<B-v],key=lambda a:a[0][0])
    bank={}
    def canonical(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((18,30),Image.Resampling.NEAREST))>0
    def holes(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    def decode(c,box,rot,strict=False):
        a=canonical(c);scores=[]
        for t,qs in bank.items():
            z=[]
            for q,b in qs:
                # Must be an independent text at a different physical site.
                x,y,X,Y=inv(box,rot)
                if max(0,min(X,b[2])-max(x,b[0]))*max(0,min(Y,b[3])-max(y,b[1]))>.25*(X-x)*(Y-y):continue
                if not .55<c.shape[0]/q.shape[0]<1.8 or not .65<(c.shape[1]/c.shape[0])/(q.shape[1]/q.shape[0])<1.5 or holes(c)!=holes(q):continue
                B=canonical(q)
                z.append(max((a&np.roll(B,(dy,dx),(0,1))).sum()/max(1,(a|np.roll(B,(dy,dx),(0,1))).sum()) for dx in (-1,0,1) for dy in (-1,0,1)))
            if z:scores.append((max(z),t))
        scores.sort(reverse=True)
        return scores[0][1] if len(scores)>1 and scores[0][0]>(.75 if strict else .59) and scores[0][0]-scores[1][0]>(.20 if strict else .10) else None
    candidates=[]
    for r in rows:
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or p.get('type')!='直径' or p.get('reference') or p.get('basic') or any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        v=str(p.get('value'));up=str(p.get('upper_deviation'));lo=str(p.get('lower_deviation'))
        if not re.fullmatch(r'\d+(?:\.\d+)?',v) or not re.fullmatch(r'\+0\.\d',up) or lo!='-'+up[1:]:continue
        t=v+'±'+up[1:]
        obs=[]
        for l in lines:
            q=l.get('bbox_px')
            if not q or re.sub(r'\s+','',str(l.get('text','')))!=t or float(l.get('confidence') or 0)<.95:continue
            inter=max(0,min(q[2],b[2])-max(q[0],b[0]))*max(0,min(q[3],b[3])-max(q[1],b[1]))
            if inter<.65*(q[2]-q[0])*(q[3]-q[1]):continue
            if not any(re.sub(r'\s+','',str(a.get('text',''))) in (t[:-1],t[:-2]) and float(a.get('confidence') or 0)>.95 for a in l.get('ocr_alternatives',[])):continue
            obs.append(q)
        if len(obs)==1:candidates.append((r,t,obs[0]))
    if not candidates:return []
    # OCR-labelled glyphs of identical character count, normal baseline
    # height and correct dot position, from elsewhere on this same page.
    for rot in range(4):
        M=np.rot90(A,rot)
        for l in lines:
            t=re.sub(r'\s+','',str(l.get('text','')));b=l.get('bbox_px')
            if not b or float(l.get('confidence') or 0)<.975 or not re.fullmatch(r'\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?)?',t) or len(t)>9:continue
            B=trans(b,rot);h=B[3]-B[1]
            if not 8<h<90 or not .2*h<B[2]-B[0]<8*h:continue
            gs=get(M,B,.10)
            if len(gs)!=len(t):continue
            sizes=[g.shape[0] for (_,g),k in zip(gs,t) if k.isdigit()]
            med=np.median(sizes)
            if med<7 or any(not .75*med<h0<1.25*med for h0 in sizes):continue
            if any((k=='.' and (g.shape[0]>.25*med or q[3]<max(z[3] for z,c in gs)-.25*med)) or (k.isdigit() and not .06<g.shape[1]/g.shape[0]<.9) for (q,g),k in zip(gs,t)):continue
            for (q,g),k in zip(gs,t):
                if k.isdigit():bank.setdefault(k,[]).append((g,b))
    if len(bank)<5:return []
    out=[]
    for r,t,b in candidates:
        for rot in range(4):
            M=np.rot90(A,rot);B=trans(b,rot);h=B[3]-B[1]
            if not 2.5*h<B[2]-B[0]<10*h:continue
            gs=get(M,B,1.0)
            # Exclude the preceding diameter sign which can touch its
            # dimension line, but retain every nominal/tolerance glyph.
            gs=[(q,g) for q,g in gs if q[0]>=B[0]-.15*h and q[2]<B[2]+1.0*h and .25*h<g.shape[0]<.90*h and .05<g.shape[1]/g.shape[0]<1.5]
            wanted=[k for k in t if k!='.']
            if len(gs)!=len(wanted)+1:continue
            med=np.median([g.shape[0] for q,g in gs])
            if any(abs(q[3]-gs[-1][0][3])>.25*med or not .75*med<g.shape[0]<1.25*med for q,g in gs):continue
            if not B[2]-.15*h<gs[-1][0][0]<B[2]+.85*h:continue
            # The tolerance digit must follow a small decimal dot and an
            # already recognized digit; require the observed ± cross shape.
            ok=True;uncertain=0
            for (q,g),k in zip(gs,wanted):
                if k=='±':
                    if not g.shape[1]>.55*g.shape[0] or (g.sum(axis=1)>=.65*g.shape[1]).sum()<2:ok=False;break
                else:
                    read=decode(g,q,rot)
                    if read is None:uncertain+=1
                    elif read!=k:ok=False;break
            if not ok or uncertain>2:continue
            # Require real baseline decimal points in the OCR-described gaps.
            glyphs=get(M,B,1.0);idx=0;dots=True
            for k in t:
                if k=='.':
                    prev,nxt=gs[idx-1][0],gs[idx][0]
                    if not any(prev[2]<=q[0]<q[2]<=nxt[0] and g.shape[0]<.3*med and g.shape[1]<.3*med and abs(q[3]-prev[3])<.25*med for q,g in glyphs):dots=False;break
                else:idx+=1
            if not dots:continue
            digit=decode(gs[-1][1],gs[-1][0],rot,strict=True)
            if digit is None:continue
            p=r['parsed'];extra=p['upper_deviation']+digit
            p['upper_deviation']=extra;p['lower_deviation']='-'+extra[1:]
            desc=f'图示圆柱特征的直径为{p["value"]} mm，公差为±{extra[1:]} mm。'
            p['description']=desc;r['description']=desc
            q=inv(gs[-1][0],rot);r['bbox_px']=[min(r['bbox_px'][0],q[0]),min(r['bbox_px'][1],q[1]),max(r['bbox_px'][2],q[2]),max(r['bbox_px'][3],q[3])]
            why='多次OCR截断、公差末位独立像素与同页数字字形互证'
            r.setdefault('evidence',{})['tolerance_tail_finish']={'rule':why};out.append([r['id'],why]);break
    return out


def raster_open_groove_width_finish(data,lines,source,page=1,*,image=None):
    """Distinguish a U-shaped recess width from a generic length.
    Both dimension end extensions, rounded corners, and the floor of
    the same recess must be observed. The nominal value is never used."""
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    A=np.asarray(image.convert('L'))<135;H,W=A.shape;out=[]
    for r in data.get('items',[]):
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or p.get('type') not in ('长度','距离') or p.get('reference') or p.get('basic') or not p.get('upper_deviation') or not p.get('lower_deviation'):continue
        if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        x,y,X,Y=b;h=Y-y
        if not 12<h<100 or X-x<2*h:continue
        x0=max(0,int(x-7*h));x1=min(W,int(X+h));y0=max(0,int(y-h));y1=min(H,int(Y+6*h))
        Q=A[y0:y1,x0:x1];k=max(8,round(.70*h))
        if Q.size==0:continue
        def segs(v):
            M=binary_opening(Q,structure=np.ones((k,1) if v else (1,k)))
            return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not v else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
        F,V=segs(False),segs(True)
        def arrow(e,c,d):
            vals=[A[max(0,round(c-.23*h)):min(H,round(c+.23*h)+1),round(e)+d*j].sum()
                  for j in range(max(2,round(.12*h)),max(4,round(.65*h))) if 0<=round(e)+d*j<W]
            return len(vals)>3 and np.percentile(vals,75)>max(3,.13*h)
        found=False
        for c,L,R in F:
            if not -.15*h<c-Y<.55*h or R<X-.25*h or L>x-1.5*h:continue
            vv=[(e,a,z) for e,a,z in V if L-.15*h<e<x-.15*h and c-.9*h<a<c+.10*h and c+1.5*h<z<c+4.6*h]
            for e,a,z in vv:
                for E,aa,Z in vv:
                    if not 1.2*h<E-e<3.6*h or abs(z-Z)>.25*h or abs(a-aa)>.35*h:continue
                    if not arrow(e,c,1) or not arrow(E,c,-1):continue
                    # White interior and actual corner connections into a
                    # horizontal contiguous floor, not mere extension lines.
                    if A[round(c+.7*h):round(min(z,Z)-.2*h),round(e+.35*h):round(E-.35*h)].mean()>.06:continue
                    for floor,l,rr in F:
                        if not 0.10*h<floor-max(z,Z)<.65*h or not e-.10*h<l<e+.55*h or rr<E-.55*h:continue
                        # A pair of elbows connecting wall to floor must be
                        # visible as connected ink, with the intervening
                        # transition distinct from the square extension end.
                        ok=True
                        for xx,yy,sgn in ((e,z,1),(E,Z,-1)):
                            u=max(0,round(xx-.22*h));v=max(0,round(yy-.22*h));U=min(W,round(xx+.22*h)+1);V0=min(H,round(floor+.12*h)+1)
                            if sgn==1:U=min(W,round(xx+.65*h)+1)
                            else:u=max(0,round(xx-.65*h))
                            m=A[v:V0,u:U];lab,n=label(m,np.ones((3,3),bool))
                            above=set(lab[:max(1,round(.19*h)),:].ravel())-{0};below=set(lab[-max(2,round(.22*h)):,:].ravel())-{0}
                            if not above&below:ok=False;break
                        if ok:found=True;break
                    if found:break
                if found:break
            if found:break
        if not found:continue
        up,lo=str(p['upper_deviation']),str(p['lower_deviation'])
        tol=f'公差为±{up.lstrip("+")} mm' if up.lstrip('+')==lo.lstrip('-') else f'上偏差为{up} mm，下偏差为{lo} mm'
        desc=f'图示凹槽两侧壁之间的宽度为{p["value"]} mm，{tol}。'
        p.update(type='宽度',description=desc);r['description']=desc
        why='凹槽两侧尺寸界线、双箭头、两圆角与共用槽底'
        r.setdefault('evidence',{})['open_groove_width_finish']={'rule':why};out.append([r['id'],why])
    return out


def raster_tolerance_tail_rerender(data,lines,source,page=1,*,image=None):
    """Retry the isolated glyph read on a same-scale original PDF render.
    Verify the added glyph is actually visible on the workflow bitmap."""
    import copy,fitz
    from pathlib import Path
    from PIL import Image
    from scipy.ndimage import binary_dilation
    if image is None or not source or Path(source).suffix.lower()!='.pdf':return []
    import re
    pending=set()
    for r in data.get('items',[]):
        p=r.get('parsed',{});v=str(p.get('value'));up=str(p.get('upper_deviation'));lo=str(p.get('lower_deviation'))
        if p.get('type')=='直径' and re.fullmatch(r'\d+(?:\.\d+)?',v) and re.fullmatch(r'\+0\.\d',up) and lo=='-'+up[1:]:pending.add(v+'±'+up[1:])
    if not pending:return []
    if not any((t:=re.sub(r'\s+','',str(l.get('text','')))) in pending and any(re.sub(r'\s+','',str(a.get('text',''))) in (t[:-1],t[:-2]) and float(a.get('confidence') or 0)>.95 for a in l.get('ocr_alternatives',[])) for l in lines):return []
    W,H=image.size
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
        sx,sy=W/pg.rect.width,H/pg.rect.height
        if abs(sx/sy-1)>.025:return []
        px=pg.get_pixmap(matrix=fitz.Matrix(sx,sy),alpha=False)
        canonical=Image.frombytes('RGB',(px.width,px.height),px.samples).resize((W,H))
    trial=copy.deepcopy(data)
    changes=raster_tolerance_tail_finish(trial,lines,source,page,image=canonical)
    if not changes:return []
    a=_rgb_max(image)<155;b=_rgb_max(canonical)<155
    out=[]
    for rid,why in changes:
        r=next((q for q in data.get('items',[]) if q['id']==rid),None);s=next((q for q in trial.get('items',[]) if q['id']==rid),None)
        if not r or not s:continue
        box=s['bbox_px'];old=r['bbox_px'];x,y,X,Y=map(round,box)
        if not 0<=x<X<=W or not 0<=y<Y<=H:continue
        A=a[y:Y,x:X];B=b[y:Y,x:X]
        if min((A&binary_dilation(B,iterations=2)).sum()/max(1,A.sum()),(B&binary_dilation(A,iterations=2)).sum()/max(1,B.sum()))<.94:continue
        # Ensure the extra glyph area has actual dark ink in both renders.
        margin=np.ones(A.size,bool).reshape(A.shape);u,v,U,V=map(round,old);margin[max(0,v-y):max(0,V-y),max(0,u-x):max(0,U-x)]=False
        if (A&margin).sum()<3 or (B&margin).sum()<3:continue
        r.update(s);r.setdefault('evidence',{})['tolerance_tail_rerender']={'rule':'同尺寸二次渲染与工作图末位笔画像素一致'}
        out.append([rid,why])
    return out


def raster_oblique_radius_tail_finish(data,lines,source,page=1,*,image=None):
    """Read a missing decimal tail on a slanted radius leader.
    Deskew a small neighbourhood; require a real leader, an observed R
    and existing nominal digit, baseline dot and independent digit template."""
    import re,math
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None:return []
    rows=data.get('items',[]);W,H=image.size
    targets=[]
    for r in rows:
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or p.get('type')!='半径' or p.get('reference') or p.get('basic') or p.get('limit_mode') or p.get('upper_deviation') or p.get('lower_deviation') or not re.fullmatch(r'\d',str(p.get('value'))):continue
        if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        h=min(b[2]-b[0],b[3]-b[1])
        if not 16<h<110 or max(b[2]-b[0],b[3]-b[1])>1.65*h:continue
        val=p['value'];obs=[]
        for l in lines:
            q=l.get('bbox_px')
            if not q or re.sub(r'\s+','',str(l.get('text',''))).upper()!='R'+val or float(l.get('confidence') or 0)<.95:continue
            inter=max(0,min(q[2],b[2])-max(q[0],b[0]))*max(0,min(q[3],b[3])-max(q[1],b[1]))
            if inter<.65*(q[2]-q[0])*(q[3]-q[1]):continue
            if not any(str(z.get('text','')).strip().upper()=='R'+val and float(z.get('confidence') or 0)>.95 for z in l.get('ocr_alternatives',[])):continue
            obs.append(q)
        if len(obs)==1:targets.append((r,obs[0],h))
    if not targets:return []
    A=_rgb_max(image)<155
    def components(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        return [([s[1].start,s[0].start,s[1].stop,s[0].stop],L[s]==i) for i,s in enumerate(ndi.find_objects(L),1) if s is not None]
    def holes(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((20,36),Image.Resampling.NEAREST))>0
    bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text','')));b=l.get('bbox_px')
        if not b or float(l.get('confidence') or 0)<.975 or not re.fullmatch(r'R?\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?)?',t) or len(t)>9:continue
        x,y,X,Y=b;h=min(X-x,Y-y)
        if not 12<h<110:continue
        pad=round(.15*h);x0=max(0,round(x)-pad);y0=max(0,round(y)-pad);x1=min(W,round(X)+pad);y1=min(H,round(Y)+pad)
        q=A[y0:y1,x0:x1]
        for rot in range(4):
            M=np.rot90(q,rot);gs=sorted([(z,c) for z,c in components(M) if c.sum()>1 and z[0]>0 and z[1]>0 and z[2]<M.shape[1] and z[3]<M.shape[0]],key=lambda k:k[0][0])
            if len(gs)!=len(t):continue
            med=np.median([g.shape[0] for (z,g),ch in zip(gs,t) if ch.isdigit()])
            if med<10 or any(not .73*med<g.shape[0]<1.27*med or not .08<g.shape[1]/g.shape[0]<.84 for (z,g),ch in zip(gs,t) if ch.isdigit()):continue
            if any(g.shape[0]>.28*med or z[3]<max(a[3] for a,c in gs)-.20*med for (z,g),ch in zip(gs,t) if ch=='.'):continue
            for (z,g),ch in zip(gs,t):
                if ch.isdigit():bank.setdefault(ch,[]).append((g,b))
    if len(bank)<5:return []
    def read(c,b,strict):
        a=canon(c);scores=[]
        for k,ts in bank.items():
            ss=[]
            for z,q in ts:
                if max(0,min(b[2],q[2])-max(b[0],q[0]))*max(0,min(b[3],q[3])-max(b[1],q[1]))>0:continue
                if holes(c)!=holes(z) or not .55<c.shape[0]/z.shape[0]<1.8 or not .60<(c.shape[1]/c.shape[0])/(z.shape[1]/z.shape[0])<1.6:continue
                B=canon(z)
                ss.append(max((a&np.roll(B,(dy,dx),(0,1))).sum()/max(1,(a|np.roll(B,(dy,dx),(0,1))).sum()) for dx in (-1,0,1) for dy in (-1,0,1)))
            if ss:scores.append((max(ss),k))
        scores.sort(reverse=True)
        return scores[0][1] if len(scores)>1 and scores[0][0]>(.68 if strict else .55) and scores[0][0]-scores[1][0]>(.14 if strict else .07) else None
    out=[]
    for r,b,h in targets:
        x,y,X,Y=b;cx=(x+X)/2;cy=(y+Y)/2
        x0=max(0,round(cx-2.5*h));y0=max(0,round(cy-2.5*h));x1=min(W,round(cx+2.5*h));y1=min(H,round(cy+2.5*h))
        Q=A[y0:y1,x0:x1];accepted=[]
        for angle in list(range(-80,-14,2))+list(range(16,81,2)):
            M=ndi.rotate(Q.astype('uint8'),angle,reshape=True,order=0)>0
            # Input pixel centre and output pixel centre are the rotation
            # origin of scipy.ndimage.rotate.
            ang=math.radians(angle);co=math.cos(ang);si=math.sin(ang)
            def inv(u,v):
                xx=u-(M.shape[1]-1)/2;yy=v-(M.shape[0]-1)/2
                return (co*xx-si*yy+(Q.shape[1]-1)/2+x0,si*xx+co*yy+(Q.shape[0]-1)/2+y0)
            gs=components(M);tall=[(g,c) for g,c in gs if .52*h<c.shape[0]<.98*h and .10<c.shape[1]/c.shape[0]<.83]
            tall.sort(key=lambda a:a[0][0])
            for (a,c),(d,g),(e,k) in zip(tall,tall[1:],tall[2:]):
                hh=np.median([c.shape[0],g.shape[0],k.shape[0]])
                if max(a[3],d[3],e[3])-min(a[3],d[3],e[3])>.13*hh or not .10*hh<d[0]-a[2]<.45*hh or not .50*hh<e[0]-d[2]<1.15*hh:continue
                if holes(c)!=1 or not .30<c.shape[1]/c.shape[0]<.70:continue
                # R has a closed bowl in upper half and a diagonal leg.
                if not any(z[3]<.65*c.shape[0] for z,k0 in components(ndi.binary_fill_holes(c)&~c) if k0.sum()>3):continue
                dots=[z for z,g0 in gs if d[2]<z[0]<z[2]<e[0] and .04*hh<g0.shape[0]<.22*hh and .04*hh<g0.shape[1]<.22*hh and abs(z[3]-d[3])<.16*hh]
                if len(dots)!=1:continue
                ac,dc,ec=[inv((z[0]+z[2])/2,(z[1]+z[3])/2) for z in (a,d,e)]
                if not all(x-.12*h<xx<X+.12*h and y-.12*h<yy<Y+.12*h for xx,yy in (ac,dc)):continue
                if x<=ec[0]<=X and y<=ec[1]<=Y:continue
                # Actual local baseline must continue below the full label.
                u=a[0];U=min(M.shape[1],round(e[2]+hh));v=round(max(a[3],d[3],e[3])+.045*hh);V=min(M.shape[0],round(v+.25*hh))
                if V<=v or U<=u:continue
                band=M[max(0,v):V,u:U]
                if np.max(band.sum(1))<.80*(U-u):continue
                if read(g,b,False)!=str(r['parsed']['value']):continue
                digit=read(k,b,True)
                if digit is None:continue
                xy=[inv(xx,yy) for xx in (a[0],e[2]) for yy in (min(a[1],d[1],e[1]),max(a[3],d[3],e[3]))]
                accepted.append((digit,[min(q[0] for q in xy),min(q[1] for q in xy),max(q[0] for q in xy),max(q[1] for q in xy)]))
        if len(accepted)<2 or len({q[0] for q in accepted})!=1:continue
        digit,newbox=accepted[len(accepted)//2];p=r['parsed'];val=str(p['value'])+'.'+digit
        desc=f'图示圆弧过渡处的半径为{val} mm。'
        p.update(value=val,display_value='R'+val,description=desc);r['description']=desc;r['bbox_px']=newbox
        why='斜向引线去倾斜、独立小数点、同页字形与原OCR半径互证'
        r.setdefault('evidence',{})['oblique_radius_tail_finish']={'rule':why};out.append([r['id'],why])
    return out


def raster_oblique_max_radius_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Recover a radius prefix on the same slanted leader as independently
    recognized 'max'. Values are decoded from the source glyphs only."""
    import re,math,copy
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None or not markers:return []
    rows=data.get('items',[])
    def comps(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        return [([s[1].start,s[0].start,s[1].stop,s[0].stop],L[s]==i) for i,s in enumerate(ndi.find_objects(L),1) if s is not None]
    def holes(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((20,36),Image.Resampling.NEAREST))>0
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    targets=[]
    for l in lines:
        if str(l.get('text','')).strip().lower().rstrip('.')!='max' or not l.get('polygon_px') or not l.get('bbox_px'):continue
        obs=[q for q in [l]+l.get('ocr_alternatives',[]) if str(q.get('text','')).strip().lower().rstrip('.')=='max' and float(q.get('confidence') or 0)>.94 and q.get('polygon_px')]
        if len(obs)<2:continue
        pts=np.asarray(obs[0]['polygon_px']);v=pts[1]-pts[0];u=pts[2]-pts[1]
        if np.linalg.norm(v)<1.4*np.linalg.norm(u):continue
        ang=math.degrees(math.atan2(v[1],v[0]));h=np.linalg.norm(u)
        if not 10<h<75 or abs(math.sin(math.radians(ang)))<.20 or abs(math.cos(math.radians(ang)))<.20:continue
        if any(ov(l['bbox_px'],r['bbox_px'])>.6 and r.get('parsed',{}).get('type') not in ('距离','待确认') for r in rows if r.get('bbox_px')):continue
        if not any(m.get("bbox_px") and m.get("number") is not None and m.get("number_status")=="agree" and gap(m["bbox_px"],l["bbox_px"])<3*h for m in markers):continue
        targets.append((l['bbox_px'],ang,h))
    if not targets:return []
    gray=_rgb_max(image);A=gray<155;H,W=A.shape
    bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text','')));b=l.get('bbox_px')
        if not b or float(l.get('confidence') or 0)<.975 or not re.fullmatch(r'R?\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?)?',t) or len(t)>9:continue
        x,y,X,Y=b;h=min(X-x,Y-y)
        if not 8<h<100:continue
        pad=max(2,round(.12*h));q=A[max(0,round(y)-pad):min(H,round(Y)+pad),max(0,round(x)-pad):min(W,round(X)+pad)]
        for rot in range(4):
            M=np.rot90(q,rot);gs=sorted([(z,c) for z,c in comps(M) if c.sum()>0 and z[0]>0 and z[1]>0 and z[2]<M.shape[1] and z[3]<M.shape[0]],key=lambda k:k[0][0])
            if len(gs)!=len(t):continue
            med=np.median([g.shape[0] for (_,g),ch in zip(gs,t) if ch.isdigit()])
            if med<7 or any(not .73*med<g.shape[0]<1.27*med or not .08<g.shape[1]/g.shape[0]<.84 for (_,g),ch in zip(gs,t) if ch.isdigit()):continue
            if any(g.shape[0]>.28*med or z[3]<max(a[3] for a,c in gs)-.20*med for (z,g),ch in zip(gs,t) if ch=='.'):continue
            # Plus/minus and decimal baseline are useful orientation checks;
            # never use arbitrary long text as a digit reference.
            for (z,g),ch in zip(gs,t):
                if ch.isdigit():bank.setdefault(ch,[]).append((g,b))
    if len(bank)<5:return []
    def digit(c,region):
        a=canon(c);scores=[]
        for k,ts in bank.items():
            ss=[]
            for z,q in ts:
                if gap(q,region)==0 or holes(c)!=holes(z) or not .55<c.shape[0]/z.shape[0]<1.8 or not .55<(c.shape[1]/c.shape[0])/(z.shape[1]/z.shape[0])<1.8:continue
                B=canon(z)
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        w=np.roll(B,(dy,dx),(0,1))
                        ss.append(.6*min((a&ndi.binary_dilation(w)).sum()/max(1,a.sum()),(w&ndi.binary_dilation(a)).sum()/max(1,w.sum()))+.4*(a&w).sum()/max(1,(a|w).sum()))
            if ss:scores.append((max(ss),k))
        scores.sort(reverse=True)
        return scores[0][1] if len(scores)>1 and scores[0][0]>.69 and scores[0][0]-scores[1][0]>.09 else None
    out=[]
    for b,ang,h in targets:
        cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        x0=max(0,round(cx-6*h));x1=min(W,round(cx+6*h));y0=max(0,round(cy-6*h));y1=min(H,round(cy+6*h))
        Q=A[y0:y1,x0:x1];votes=[]
        for threshold in (155,175):
            Q=gray[y0:y1,x0:x1]<threshold
            for angle0 in (ang,ang+180):
                for angle in np.arange(angle0-8,angle0+8.1,.25):
                    M=ndi.rotate(Q.astype('uint8'),angle,reshape=True,order=0)>0
                    co,si=math.cos(math.radians(angle)),math.sin(math.radians(angle))
                    def inv(u,v):
                        xx=u-(M.shape[1]-1)/2;yy=v-(M.shape[0]-1)/2
                        return (co*xx-si*yy+(Q.shape[1]-1)/2+x0,si*xx+co*yy+(Q.shape[0]-1)/2+y0)
                    def inside(z):
                        x,y=inv((z[0]+z[2])/2,(z[1]+z[3])/2)
                        return b[0]-.12*h<x<b[2]+.12*h and b[1]-.12*h<y<b[3]+.12*h
                    gs=comps(M);mx=sorted([(z,g) for z,g in gs if inside(z) and .37*h<g.shape[0]<.89*h and .12<g.shape[1]/g.shape[0]<1.4],key=lambda p:p[0][0])
                    if len(mx)!=3:continue
                    mh=np.median([g.shape[0] for z,g in mx]);base=np.median([z[3] for z,g in mx])
                    if max(abs(z[3]-base) for z,g in mx)>.18*mh:continue
                    # a has a bowl, x has none, m is wider than x.
                    if not (holes(mx[1][1])==1 and holes(mx[2][1])==0 and mx[0][1].shape[1]>mx[2][1].shape[1]*1.20):continue
                    pre=sorted([(z,g) for z,g in gs if mx[0][0][0]-5.7*mh<z[0]<z[2]<mx[0][0][0]-.14*mh and .90*mh<g.shape[0]<1.9*mh and abs(z[3]-base)<.22*mh and .10<g.shape[1]/g.shape[0]<.9],key=lambda p:p[0][0])
                    for n in (2,3):
                        if len(pre)<n:continue
                        p=pre[-n:];a,c=p[0];d,g=p[1];last=p[-1][0];hh=np.median([cc.shape[0] for z,cc in p])
                        if not .3<c.shape[1]/c.shape[0]<.85:continue
                        C=ndi.binary_closing(np.pad(c,2),structure=np.ones((3,3),bool))[2:-2,2:-2]
                        C=C|c
                        if holes(C)!=1:continue
                        hs=comps(ndi.binary_fill_holes(C)&~C)
                        if not any(z[3]<.70*c.shape[0] and m.sum()>2 for z,m in hs):continue
                        if not .05*hh<d[0]-a[2]<.55*hh or not .35*hh<mx[0][0][0]-last[2]<1.12*hh:continue
                        if n==3:
                            e,k=p[2];dot=[z for z,g0 in gs if d[2]<z[0]<z[2]<e[0] and .025*hh<g0.shape[0]<.26*hh and .025*hh<g0.shape[1]<.26*hh and abs(z[3]-base)<.23*hh]
                            if len(dot)!=1 or not .40*hh<e[0]-d[2]<1.20*hh:continue
                        else:
                            if any(z[2]<d[0] and z[0]>a[2] and g0.shape[0]<.3*hh for z,g0 in gs):continue
                        # Same continuous leader below both the prefix and max.
                        u=a[0];U=mx[-1][0][2];v=max(0,round(base+.03*hh));V=min(M.shape[0],round(base+.31*hh))
                        if V<=v:continue
                        # One-pixel antialiasing/angle differences can shift a
                        # straight leader across neighbouring raster rows.
                        band=ndi.binary_dilation(M[max(0,v-2):min(M.shape[0],V+2),u:U],structure=np.ones((3,1),bool))
                        if np.max(band.sum(1))<.85*(U-u):continue
                        xy=[inv(xx,yy) for xx in (a[0],U) for yy in (min(z[1] for z,g0 in p+mx),max(z[3] for z,g0 in p+mx))]
                        box=[min(z[0] for z in xy),min(z[1] for z in xy),max(z[0] for z in xy),max(z[1] for z in xy)]
                        # Radius glyph and integer/decimal digits must be independently decoded.
                        # An isolated full-height oval with a single central void is
                        # the zero glyph, independently of OCR's O/0 confusion.
                        void=comps(ndi.binary_fill_holes(g)&~g)
                        val='0' if len(void)==1 and void[0][1].shape[0]>.70*g.shape[0] and .25<g.shape[1]/g.shape[0]<.58 else digit(g,box)
                        if val is None:continue
                        if n==3:
                            tail=digit(k,box)
                            if tail is None:continue
                            val+='.'+tail
                        votes.append((val,box,hh))
        if len(votes)<2 or len({v[0] for v in votes})!=1:continue
        val,box,hh=votes[len(votes)//2]
        # The actual original marker must be close to the slanted label,
        # and no other dimension with that marker may be modified.
        nearby=[m for m in markers if m.get('bbox_px') and m.get('number') is not None and m.get('number_status')=='agree' and gap(m['bbox_px'],box)<.75*hh and ov(m['bbox_px'],box)>.05]
        if len(nearby)!=1:continue
        m=nearby[0];no=str(m['number']);existing=[r for r in rows if str(r.get('source_number'))==no]
        if len(existing)>1:continue
        if existing:
            r=existing[0];p=r.get('parsed',{})
            if p.get('type') not in ('距离','待确认') or p.get('upper_deviation') or p.get('lower_deviation') or p.get('reference') or p.get('basic') or not r.get('bbox_px') or (ov(r['bbox_px'],box)<.40 and not (m.get('dimension_id')==r['id'] and gap(r['bbox_px'],box)<.65*hh and max(r['bbox_px'][2]-r['bbox_px'][0],r['bbox_px'][3]-r['bbox_px'][1])<.6*hh)) or any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        else:
            if any(r.get('bbox_px') and ov(r['bbox_px'],box)>.55 for r in rows):continue
            r=None
        desc=f'图示圆弧过渡处的半径最大为{val} mm。'
        why='斜向max双次OCR、R字形、真实引线及同页数字模板互证'
        p=dict(type='半径',value=val,display_value='R'+val+' max',quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode='max',fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text='R'+val+' max',normalized_text='R'+val+' max')
        if r is None:
            rid=f'RM-{round(box[0])}-{round(box[1])}'
            r=dict(id=rid,source_number=no,number=no,display_number=no,number_kind="original",draw_new=False,suggested_new_number=None,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why])
            rows.append(r)
        r.update(parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=box,bbox_scope='whole_annotation',raw_texts=[p['raw_text']])
        r.setdefault('evidence',{})['oblique_max_radius_finish']={'rule':why,'marker':no}
        out.append([r['id'],why])
    return out


def raster_detail_thin_wall_finish(data,lines,source,page=1,*,image=None):
    """Classify an explicitly enlarged detail's narrow wall thickness.
    Require parallel boundary strokes and two opposed external arrows."""
    import re
    from scipy.ndimage import binary_opening,label,find_objects
    if image is None:return []
    details=[l['bbox_px'] for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.90 and re.fullmatch(r'[A-Z]\s*\(\s*\d+\s*:\s*\d+\s*\)',str(l.get('text','')).strip())]
    if not details:return []
    A=np.asarray(image.convert('L'))<140;H,W=A.shape;out=[]
    for r in data.get('items',[]):
        p=r.get('parsed',{});b=r.get('bbox_px')
        if not b or p.get('type') not in ('距离','长度','高度') or p.get('reference') or p.get('basic') or not p.get('upper_deviation') or not p.get('lower_deviation'):continue
        if any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation')):continue
        x,y,X,Y=b;h=X-x
        if not 10<h<80 or Y-y<2*h:continue
        if not any(0<x-d[2]<3*h and abs(y-d[3])<2*h and d[3]-d[1]>1.5*h for d in details):continue
        x0=max(0,round(x-2*h));x1=min(W,round(X+14*h));y0=max(0,round(y-7*h));y1=min(H,round(Y+h))
        Q=A[y0:y1,x0:x1];k=max(9,round(.85*h))
        if not Q.size:continue
        def segs(v):
            M=binary_opening(Q,structure=np.ones((k,1) if v else (1,k)))
            return [((a.start+a.stop-1)/2+y0,b.start+x0,b.stop+x0) if not v else ((b.start+b.stop-1)/2+x0,a.start+y0,a.stop+y0) for a,b in find_objects(label(M)[0])]
        F,V=segs(False),segs(True)
        def arrow(xx,yy,d):
            rad=max(3,round(.24*h));steps=list(range(max(2,round(.12*h)),max(5,round(.72*h))))
            if not all(0<=round(yy)+d*j<H for j in steps):return False
            z=np.array([A[round(yy)+d*j,max(0,round(xx)-rad):min(W,round(xx)+rad+1)].sum() for j in steps])
            return z.max()>=max(3,.15*h) and z.max()>np.median(z[:max(2,len(z)//4)])+.5 and np.median(z[-max(2,len(z)//5):])<z.max()
        found=False
        for xx,a,z in V:
            if not -.30*h<xx-X<.25*h or not a<y-h or z<Y-.25*h:continue
            cross=[(yy,L,R) for yy,L,R in F if a<yy<y-.45*h and xx-.5*h<L<xx+.10*h and R>xx+4*h]
            for yy,L,R in cross:
                for Y0,L0,R0 in cross:
                    if not max(2,.08*h)<Y0-yy<.45*h or abs(L-L0)>.20*h:continue
                    if not arrow(xx,yy,-1) or not arrow(xx,Y0,1):continue
                    # Thin actual wall starts at a contour return into
                    # material, not merely two parallel extension lines.
                    # Evidence: a perpendicular outline joins the lower
                    # edge and continues at least half a text height.
                    if not any(xx+.45*h<e<xx+4*h and abs(top-Y0)<.24*h and end>Y0+.55*h for e,top,end in V):continue
                    found=True;break
                if found:break
            if found:break
        if not found:continue
        up,lo=str(p['upper_deviation']),str(p['lower_deviation']);tol=f'公差为±{up.lstrip("+")} mm' if up.lstrip('+')==lo.lstrip('-') else f'上偏差为{up} mm，下偏差为{lo} mm'
        desc=f'局部放大图中两平行薄壁轮廓之间的厚度为{p["value"]} mm，{tol}。'
        p.update(type='厚度',description=desc);r['description']=desc
        why='局部放大图、相邻平行薄壁轮廓、实际外向双箭头和轮廓回折'
        r.setdefault('evidence',{})['detail_thin_wall_finish']={'rule':why};out.append([r['id'],why])
    return out


def raster_concentric_frame_finish(data, lines, source, page=1, *, image=None):
    """Read a three-cell concentricity frame from two actual concentric rings,
    a repeatedly recognized scalar, and its independently read datum.
    Only narrow local crops are inspected; no extra OCR is called."""
    import re, copy
    from scipy import ndimage as ndi
    if image is None:return []
    rows=data.get('items',[]);out=[];W,H=image.size
    def overlap(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    labels=[(str(l.get('text','')).strip(),l['bbox_px']) for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.95 and re.fullmatch('[A-Z]',str(l.get('text','')).strip())]
    if not labels:return []
    for l in lines:
        val=str(l.get('text','')).strip();b=l.get('bbox_px')
        if not b or not re.fullmatch(r'0\.\d+',val) or float(l.get('confidence') or 0)<.97:continue
        x,y,X,Y=b;h=Y-y
        if not 10<h<100 or not 1.15*h<X-x<4*h:continue
        if sum(str(a.get('text','')).strip()==val and float(a.get('confidence') or 0)>.95 for a in l.get('ocr_alternatives',[]))<1:continue
        dat=[(v,z) for v,z in labels if 0<z[0]-X<3*h and abs((z[1]+z[3]-y-Y)/2)<.30*h]
        if len(dat)!=1:continue
        datum,z=dat[0]
        x0=max(0,round(x-4*h));x1=min(W,round(z[2]+1.5*h));y0=max(0,round(y-.95*h));y1=min(H,round(Y+.95*h))
        A=np.asarray(image.crop((x0,y0,x1,y1)).convert('RGB')).max(2)<160
        if not A.size:continue
        # Horizontal strokes enclosing the numeric cell, then the four
        # vertical dividers crossing both of those strokes.
        u=max(0,round(x-x0-.15*h));v=min(A.shape[1],round(X-x0+.15*h))
        hs=np.where(A[:,u:v].mean(1)>.94)[0]
        top=[i for i in hs if y-y0-.85*h<i<y-y0+.02*h];bot=[i for i in hs if Y-y0-.02*h<i<Y-y0+.85*h]
        if not top or not bot:continue
        t=max(top);B=min(bot)
        if not 1.08*h<B-t<2.3*h:continue
        vs=np.where(A[t:B+1].mean(0)>.91)[0]
        edges=[round(float(np.median(q))) for q in np.split(vs,np.where(np.diff(vs)>2)[0]+1) if len(q)]
        left=[i for i in edges if i<x-x0-.1*h];right=[i for i in edges if i>X-x0+.1*h]
        if len(left)<2 or len(right)<2:continue
        L,S=left[-2:];R,E=right[:2]
        if not .6*h<S-L<2.8*h or not 1.3*h<R-S<5*h or not .6*h<E-R<2.8*h or not R<z[0]-x0<z[2]-x0<E:continue
        if not all(A[max(0,k-1):k+2,L:E+1].any(0).mean()>.98 for k in (t,B)):continue
        Q=A[t+3:B-2,L+3:S-2]
        lab,n=ndi.label(Q,np.ones((3,3),bool));rings=[]
        for i,sl in enumerate(ndi.find_objects(lab),1):
            if sl is None:continue
            c=lab[sl]==i;hh,ww=c.shape
            if min(hh,ww)<.20*h:continue
            if not .83<ww/hh<1.20:continue
            fill=ndi.binary_fill_holes(c);hole=fill&~c
            if not .38<hole.sum()/(hh*ww)<.80 or not .62<fill.sum()/(hh*ww)<.87:continue
            rings.append(((sl[1].start+sl[1].stop)/2,(sl[0].start+sl[0].stop)/2,hh,ww))
        if len(rings)!=2:continue
        a,c=sorted(rings,key=lambda q:q[2])
        if not .62<a[2]/c[2]<.86 or abs(a[0]-c[0])>.07*c[2] or abs(a[1]-c[1])>.07*c[2] or c[2]<.52*(B-t):continue
        box=list(map(int,[L+x0,t+y0,E+x0,B+y0]))
        if any(r.get('bbox_px') and overlap(r['bbox_px'],box)>.45 for r in rows):continue
        desc=f'图示被测回转特征相对于基准{datum}的同心度公差为{val} mm。'
        p=dict(type='同心度',value=val,display_value=val,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[datum],modifiers=[],context='gdt',feature='concentricity',description=desc,status='review',raw_text=val+' '+datum,normalized_text=val+' '+datum)
        why='三格闭合公差框、两个独立同心圆、重复数值OCR和独立基准OCR'
        rid=f'CF-{box[0]}-{box[1]}'
        # The original numbering detector may miss a faint red ring.
        # Reuse a nearby OCR digit only if its actual red circular boundary
        # is independently visible and the number is not already occupied.
        number=None
        for m in lines:
            n=str(m.get('text','')).strip();mb=m.get('bbox_px')
            if not mb or not re.fullmatch(r'\d{1,3}',n) or float(m.get('confidence') or 0)<.84:continue
            cx,cy=(mb[0]+mb[2])/2,(mb[1]+mb[3])/2
            if not box[0]<cx<box[2] or not 0<cy-box[3]<1.35*h:continue
            if any(str(r.get('source_number'))==n for r in rows):continue
            u0=max(0,round(cx-1.2*h));v0=max(0,round(cy-1.2*h));u1=min(W,round(cx+1.2*h));v1=min(H,round(cy+1.2*h))
            rgb=np.asarray(image.crop((u0,v0,u1,v1)).convert('RGB')).astype('int16')
            red=(rgb[:,:,0]-rgb[:,:,1]>55)&(rgb[:,:,0]-rgb[:,:,2]>55)
            lab,nc=ndi.label(red,np.ones((3,3),bool))
            for i,sl in enumerate(ndi.find_objects(lab),1):
                if sl is None:continue
                hh=sl[0].stop-sl[0].start;ww=sl[1].stop-sl[1].start
                if not .85<ww/hh<1.15 or not .8*h<hh<2.2*h:continue
                if not sl[1].start+u0<cx<sl[1].stop+u0 or not sl[0].start+v0<cy<sl[0].stop+v0:continue
                c=lab[sl]==i
                if (ndi.binary_fill_holes(c)&~c).sum()<.42*hh*ww:continue
                number=n;break
            if number:break
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=box,bbox_scope='whole_annotation',raw_texts=[val,datum],description=desc,source_number=number,number=number,display_number=number,number_kind="original" if number else None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'concentric_frame_finish':{'rule':why}}))
        out.append([rid,why])
    return out


def raster_repeated_radius_finish(data,lines,source,page=1,*,image=None):
    """Repeated explicit radius with same-baseline straight leader and two
    OCR observations. Never borrow a radius value from another location."""
    import re,copy
    from scipy.ndimage import map_coordinates
    if image is None:return []
    rows=data.get('items',[]);out=[]
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text',''))).replace('×','x').lower();b=l.get('bbox_px');poly=l.get('polygon_px')
        m=re.fullmatch(r'([2-9])xr(\d+(?:\.\d+)?)',t)
        if not m or not b or not poly or float(l.get('confidence') or 0)<.83:continue
        if not any(re.sub(r'\s+','',str(q.get('text',''))).replace('×','x').lower()==t and float(q.get('confidence') or 0)>.80 for q in l.get('ocr_alternatives',[])):continue
        if any(r.get('bbox_px') and ov(r['bbox_px'],b)>.40 for r in rows):continue
        P=np.array(poly,float);d=P[1]-P[0];e=P[3]-P[0];w=np.linalg.norm(d);h=np.linalg.norm(e)
        if not 9<h<95 or not 1.7*h<w<7*h:continue
        # Sample a small rotated local band. A leader must be continuous
        # immediately under the label and extend away from it.
        x,y,X,Y=b;pad=int(2*h);x0=max(0,int(x)-pad);y0=max(0,int(y)-pad)
        A=np.asarray(image.crop((x0,y0,min(image.width,int(X)+pad),min(image.height,int(Y)+pad))).convert('RGB')).max(2)<165
        xx,yy=np.meshgrid(np.arange(-.7*h,w+.2*h),np.arange(.65*h,1.7*h))
        XY=P[0]-[x0,y0]+xx[:,:,None]*d/w+yy[:,:,None]*e/h
        Q=map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0,mode='constant')>0
        from scipy.ndimage import binary_dilation
        Q=binary_dilation(Q,structure=np.ones((3,1),bool))
        if Q.sum(1).max()<.78*Q.shape[1]:continue
        qty=int(m[1]);val=m[2];desc=f'图示{qty}处所指圆弧过渡的半径均为{val} mm。'
        p=dict(type='半径',value=val,display_value=f'{qty}×R{val}',quantity=qty,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=l['text'],normalized_text=l['text'])
        why='重复半径两次OCR一致、真实连续斜向引线'
        rid=f'RR-{round(x)}-{round(y)}'
        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[l['text']],description=desc,source_number=None,number=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'repeated_radius_finish':{'rule':why}}))
        out.append([rid,why])
    return out


def raster_targeted_rescue_finish(data,lines,source,page=1,*,image=None,markers=(),recognizer=None,proposal_only=False):
    """Bounded local reread for unresolved scan annotations. Seed from
    actual inspection rings, partial CAD text, and narrow dimension
    geometry: no reference-answer rows, document-name rules or inferred
    digits. Keep the rereads separate from the established OCR pass.
    """
    import re,math,copy,time
    from pathlib import Path
    from scipy import ndimage as ndi
    from PIL import Image,ImageOps,ImageEnhance
    def DecimalSafeZero(s):return bool(re.fullmatch(r'0(?:\.0+)?',s))
    if image is None or not source:return []
    if Path(source).suffix.lower()=='.pdf':
        import fitz
        with fitz.open(str(source)) as doc:
            pg=doc[page-1]
            if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.60*pg.rect.get_area() for q in pg.get_image_info()):return []
    elif Path(source).suffix.lower() not in ('.tif','.tiff','.png','.jpg','.jpeg'):return []
    rows=data.get('items',[]);W,H=image.size
    def center(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def compact(t):return re.sub(r'\s+','',str(t)).replace('−','-').replace('×','x').replace('Φ','Ø').replace('⌀','Ø').replace('（','(').replace('）',')')
    def components(a):
        ll,_=ndi.label(a,np.ones((3,3),bool))
        for i,sl in enumerate(ndi.find_objects(ll),1):
            if sl is not None:yield (sl[1].start,sl[0].start,sl[1].stop,sl[0].stop),ll[sl]==i
    rgb=np.asarray(image.convert('RGB'))
    # Signed comparison without an int16 full-page copy.
    red=(rgb[:,:,0]>130)&(rgb[:,:,1]<145)&(rgb[:,:,2]<145)&(rgb[:,:,0].astype('int16')-rgb[:,:,1]>55)&(rgb[:,:,0].astype('int16')-rgb[:,:,2]>55)
    A=rgb.max(2)<165
    rings=[]
    for b,c in components(red):
        x,y,X,Y=b;d=Y-y
        if not 13<d<125 or not .79<(X-x)/d<1.25:continue
        if not .35<(ndi.binary_fill_holes(c)&~c).sum()/((X-x)*d)<.86:continue
        if not .02*W<x<.96*W or not .03*H<y<.92*H:continue
        ns={str(q.get('number')) for q in markers if q.get('number') is not None and q.get('bbox_px') and ov(q['bbox_px'],b)>.55 and q.get('number_status')!='conflict'}
        if not ns:
            ns={str(l.get('text','')).strip() for l in lines if l.get('bbox_px') and re.fullmatch(r'\d{1,3}',str(l.get('text','')).strip()) and float(l.get('confidence') or 0)>.83 and x<center(l['bbox_px'])[0]<X and y<center(l['bbox_px'])[1]<Y}
        no=next(iter(ns)) if len(ns)==1 else None
        owners=[r for r in rows if no and str(r.get('source_number'))==no]
        if len(owners)>1:continue
        old=owners[0] if owners else None
        # An established dimension is only eligible for replacement if an
        # independent, richer label with an explicit symbol is recovered at
        # the SAME marker and actual text location.
        if old:
            p=old.get('parsed',{})
            if not safe(old) or p.get('type') not in ('距离','待确认') or p.get('upper_deviation') or p.get('lower_deviation') or p.get('reference') or p.get('basic') or not re.fullmatch(r'\d{1,2}',str(p.get('value',''))):continue
        rings.append(dict(box=list(b),d=float(d),number=no,old=old,kind='ring'))
    # OCR prefixes that have an incomplete radius/degree/stack or quantity.
    # These also cover pages with unnumbered dimensions near local details.
    seeds=[]
    for l in lines:
        b=l.get('bbox_px');t=compact(l.get('text',''));poly=l.get('polygon_px')
        if not b or not poly or not .04*W<center(b)[0]<.94*W or not .05*H<center(b)[1]<.86*H:continue
        if not (re.fullmatch(r'(?i)R[O0]?\.?|\d{1,2}x|max\.?|\d+\.\d+[.:]\d+[.:]\d+',t) or (re.search(r'[.:][0-9]+[.:]',t) and len(t)<20 and re.search(r'[ØR+±]',t))):continue
        if any(r.get('bbox_px') and ov(b,r['bbox_px'])>.60 and r.get('parsed',{}).get('type') not in ('距离','待确认') for r in rows):continue
        P=np.array(poly,float);h=min(np.linalg.norm(P[1]-P[0]),np.linalg.norm(P[3]-P[0]))
        if not 7<h<85:continue
        if any(gap(b,q['box'])<q['d']*1.25 for q in rings):continue
        seeds.append(dict(box=list(b),d=float(h*1.5),number=None,old=None,kind='partial'))
    # Physical closed boxes (including tilted ones) not already represented
    # by OCR: find border components by enclosure, exclude long tables.
    # Scan only pages with original inspection circles; component area is
    # bounded to short labels, not large view rectangles.
    frames=[]
    if len(rings)>=2:
        scale=float(np.median([q['d'] for q in rings]))
        for b,c in components(A):
            x,y,X,Y=b;ww=X-x;hh=Y-y
            if not .65*scale<min(ww,hh)<3.2*scale or not 1.1*scale<max(ww,hh)<5.2*scale:continue
            if not .035*W<x<.94*W or not .04*H<y<.87*H:continue
            hole=ndi.binary_fill_holes(c)&~c
            if not .42<hole.sum()/max(1,ww*hh)<.92:continue
            if any(r.get('bbox_px') and ov(b,r['bbox_px'])>.50 for r in rows):continue
            if any(gap(b,q['box'])<q['d']*.75 for q in rings):continue
            # A circle is not a boxed dimension. Estimate actual border
            # rectangularity over orientations, require four straight sides.
            ang=None
            for angle in range(0,180,5):
                m=ndi.rotate(c.astype('uint8'),angle,order=0)>0
                yy,xx=np.where(m)
                if not len(xx):continue
                m=m[yy.min():yy.max()+1,xx.min():xx.max()+1];h,w=m.shape
                if not 1.30<w/h<6.0:continue
                z=max(2,round(.065*h))
                if min(m[:z].any(0).mean(),m[-z:].any(0).mean(),m[:,:z].any(1).mean(),m[:,-z:].any(1).mean())>.89:
                    ang=angle;break
            if ang is not None:frames.append(dict(box=list(b),d=scale,number=None,old=None,kind='frame',angle=ang))
    # Scope bounded: ring gaps first, then explicit failed prefixes and
    # closed boxes. Per region select a few text groups, never run whole-
    # page detection again. Keep all unresolved evidence for the hybrid.
    regions=(rings[:24]+seeds[:12]+frames[:10])[:36]
    if not regions:return []
    proposals=[]
    for ri,q in enumerate(regions):
        d=q['d'];b=q['box'];cx,cy=center(b);r=3.1*d if q['kind']=='ring' else 2.1*d
        x0=max(0,round(min(b[0]-.45*d,cx-r)));x1=min(W,round(max(b[2]+.45*d,cx+r)))
        y0=max(0,round(min(b[1]-.45*d,cy-r)));y1=min(H,round(max(b[3]+.45*d,cy+r)))
        crop=A[y0:y1,x0:x1]
        if not crop.size:continue
        found=[]
        angles=range(0,180,15) if q['kind']!='frame' else (q['angle'],(q['angle']+180)%360)
        for angle in angles:
            M=ndi.rotate(crop.astype('uint8'),angle,reshape=True,order=0)>0 if angle else crop
            co,si=math.cos(math.radians(angle)),math.sin(math.radians(angle))
            def inv(u,v):
                xx=u-(M.shape[1]-1)/2;yy=v-(M.shape[0]-1)/2
                return (co*xx-si*yy+(crop.shape[1]-1)/2+x0,si*xx+co*yy+(crop.shape[0]-1)/2+y0)
            gs=list(components(M))
            # Full-height alphanumeric glyphs. Smaller decimal points,
            # x and degree symbols are included after the baseline is found.
            chars=[(z,c) for z,c in gs if .26*d<c.shape[0]<1.0*d and .08<c.shape[1]/c.shape[0]<1.35 and .06<c.mean()<.82 and c.sum()>4]
            for z,c in chars:
                h=c.shape[0];base=z[3];aligned=[]
                for a,g in chars:
                    if abs(a[3]-base)>.30*h or not .65*h<g.shape[0]<1.40*h:continue
                    aligned.append((a,g))
                aligned.sort(key=lambda k:k[0][0])
                # Only neighboring glyphs on the same baseline, not another
                # annotation on the other side of the view.
                groups=[]
                for a,g in aligned:
                    if not groups or a[0]-groups[-1][-1][0][2]>1.38*h:groups.append([])
                    groups[-1].append((a,g))
                for group in groups:
                    if not any(a==z for a,g in group):continue
                    u=min(a[0] for a,g in group);U=max(a[2] for a,g in group);v=min(a[1] for a,g in group);V=max(a[3] for a,g in group)
                    if len(group)>13 or not .24*h<U-u<10*h:continue
                    # Add punctuation (including degree and decimal) within
                    # the character band; no drawing outlines are copied.
                    group=group+[(a,g) for a,g in gs if (a,g.shape) not in [(b0,k.shape) for b0,k in group] and u-.2*h<a[0]<a[2]<U+.68*h and v-.13*h<a[1]<a[3]<V+.16*h and .04*h<g.shape[0]<.67*h and g.shape[1]<.72*h and g.sum()>1]
                    U=max(a[2] for a,g in group);u=min(a[0] for a,g in group)
                    xy=[inv(a,k) for a in (u,U) for k in (v,V)]
                    bb=[min(a[0] for a in xy),min(a[1] for a in xy),max(a[0] for a in xy),max(a[1] for a in xy)]
                    if bb[0]<0 or bb[1]<0 or bb[2]>W or bb[3]>H:continue
                    if any(item.get('bbox_px') and item is not q['old'] and ov(item['bbox_px'],bb)>.45 for item in rows):continue
                    if q['kind']=='ring' and (gap(bb,b)>1.35*d or ov(bb,b)>.14):continue
                    if q['kind']=='partial' and gap(bb,b)>.65*d:continue
                    if q['kind']=='frame' and ov(bb,b)<.90:continue
                    # line/leader evidence below the printed baseline,
                    # or above if the drawing is upside down. Geometry
                    # also supports short scalar reads beside outer arrows.
                    margin=max(3,round(.16*h));left=max(0,round(u-.8*h));right=min(M.shape[1],round(U+.8*h))
                    bands=[M[min(M.shape[0],V+1):min(M.shape[0],round(V+.85*h)),left:right],M[max(0,round(v-.85*h)):max(0,v-1),left:right]]
                    line=max((float(ndi.binary_dilation(k,structure=np.ones((3,1),bool)).sum(1).max(initial=0))/max(1,right-left) for k in bands if k.size),default=0)
                    if q['kind']!='frame' and line<.58 and not (q['kind']=='ring' and len(group)>=2 and line>.25):continue
                    if len(group)==1 and (q['kind']!='ring' or line<.58):continue
                    paired=False
                    if q['kind']=='ring' and line>=.58 and len(group)<=6:
                        # Short linear dimensions have two arrow wedges
                        # on the same straight line. Detect the two peaks
                        # and their opposite widening directions.
                        uu=max(0,round(u-3.1*h));UU=min(M.shape[1],round(U+3.1*h))
                        for rr in list(range(max(1,V+1),min(M.shape[0]-1,round(V+.85*h))))+list(range(max(1,round(v-.85*h)),max(1,v-1))):
                            L0=M[rr,uu:UU]
                            inds=np.flatnonzero(np.diff(np.r_[False,L0,False]))
                            for ll,zz in zip(inds[::2],inds[1::2]):
                                if not 1.6*h<zz-ll<9*h:continue
                                l0=uu+ll;r0=uu+zz;rad=max(2,round(.25*h))
                                if rr-rad<0 or rr+rad>=M.shape[0]:continue
                                pr=M[rr-rad:rr+rad+1,l0:r0].sum(0)
                                stem=np.percentile(pr,35)
                                ids=np.flatnonzero(np.diff(np.r_[False,pr>=max(3,stem+1.5,.15*h),False]))
                                peaks=[(a,z) for a,z in zip(ids[::2],ids[1::2]) if .16*h<z-a<1.0*h and pr[a:z].max()<.7*h]
                                for l1,l2 in peaks:
                                    for r1,r2 in peaks:
                                        if not .7*h<r1-l2<5*h:continue
                                        a1=pr[l1:l2];a2=pr[r1:r2]
                                        if len(a1)<3 or len(a2)<3:continue
                                        s1=np.polyfit(np.arange(len(a1)),a1,1)[0];s2=np.polyfit(np.arange(len(a2)),a2,1)[0]
                                        if s1*s2<-.04 and abs(s1)>.15 and abs(s2)>.15:paired=True;break
                                    if paired:break
                                if paired:break
                            if paired:break
                    p=margin;G=np.zeros((V-v+2*p,U-u+2*p),bool)
                    for a,g in group:
                        ix=a[0]-u+p;iy=a[1]-v+p
                        if 0<=ix and 0<=iy and ix+g.shape[1]<=G.shape[1] and iy+g.shape[0]<=G.shape[0]:G[iy:iy+g.shape[0],ix:ix+g.shape[1]]|=g
                    if not G.any():continue
                    score=(min(6,len(group))*.11+line*.9-gap(bb,b)/max(1,d)*.23+(.30 if q['kind']=='frame' else 0))
                    # Independently isolate small upper and lower
                    # deviation rows adjacent to the nominal glyphs.
                    # Handle the upside-down orientation as well as
                    # ordinary text. Actual signed values are read later.
                    stack=None
                    for direction in (1,-1):
                        small=[(aa,gg) for aa,gg in gs if .25*h<gg.shape[0]<.78*h and .09<gg.shape[1]/gg.shape[0]<1.18 and ((U-.04*h<aa[0]<U+3.7*h) if direction==1 else (u-3.7*h<aa[2]<u+.04*h))]
                        # Two rows must straddle the nominal center, have a
                        # common start and comparable height.
                        for zz,cc in small:
                            hi=[(aa,gg) for aa,gg in small if abs(aa[3]-zz[3])<.22*h]
                            lo=[(aa,gg) for aa,gg in small if .37*h<aa[3]-zz[3]<1.0*h and abs(gg.shape[0]-cc.shape[0])<.25*h]
                            if not hi or not lo:continue
                            def bounds(gp):return [min(a[0] for a,c in gp),min(a[1] for a,c in gp),max(a[2] for a,c in gp),max(a[3] for a,c in gp)]
                            p1,p2=bounds(hi),bounds(lo)
                            if not .25*h< p2[1]-p1[3]+.5*h<1.4*h:continue
                            if abs((p1[0] if direction==1 else p1[2])-(p2[0] if direction==1 else p2[2]))>.45*h:continue
                            if not v-.60*h<p1[1]<v+.40*h or not V-.38*h<p2[3]<V+.62*h:continue
                            if max(p1[2]-p1[0],p2[2]-p2[0])>3.2*h:continue
                            # Preserve the actual signs and decimal points
                            # from the original band, not inferred digits.
                            def band(p0):
                                x,y,X,Y=p0;pd=max(3,round(.14*h))
                                return M[max(0,y-pd):min(M.shape[0],Y+pd),max(0,x-pd):min(M.shape[1],X+pd)].copy()
                            full=[min(u,p1[0],p2[0]),min(v,p1[1],p2[1]),max(U,p1[2],p2[2]),max(V,p1[3],p2[3])]
                            points=[inv(xx,yy) for xx in (full[0],full[2]) for yy in (full[1],full[3])]
                            fullbox=[min(z[0] for z in points),min(z[1] for z in points),max(z[0] for z in points),max(z[1] for z in points)]
                            stack=(band(p1),band(p2),direction,fullbox);break
                        if stack:break
                    found.append(dict(region=ri,box=bb,angle=int(angle),glyphs=G,score=score+(.25 if stack else 0)+(.18 if paired else 0),line=line,h=float(h),stack=stack,paired=paired))
        # The same text at several rotation estimates is not several
        # independent candidates. Keep one best orientation per location.
        kept=[]
        for f in sorted(found,key=lambda z:-z['score']):
            if any(ov(f['box'],k['box'])>.64 for k in kept):continue
            kept.append(f)
            if len(kept)>=4:break
        proposals.extend(kept)
    if proposal_only:return regions,proposals
    if not proposals:return []
    # Clean radius glyphs can be read without another OCR call when
    # independent same-page OCR supplies shape templates. This is a
    # character classifier, not reuse of a nearby dimension value.
    bank={}
    def canonical(c):
        return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,36),Image.Resampling.NEAREST))>0
    for l in lines:
        text=compact(l.get('text','')).upper();poly=l.get('polygon_px')
        if not poly or not re.fullmatch(r'R?\d+(?:\.\d+)?',text) or float(l.get('confidence') or 0)<.96 or len(text)>8:continue
        P=np.array(poly,float);d=P[1]-P[0];e=P[3]-P[0];w=np.linalg.norm(d);h=np.linalg.norm(e)
        if min(w,h)<9 or w<.65*h:continue
        d/=w;e/=h
        if abs(np.dot(d,e))>.20:continue
        pad=max(3,round(.16*h));O=P[0]-pad*d-pad*e
        xx,yy=np.meshgrid(np.arange(round(w)+2*pad),np.arange(round(h)+2*pad))
        XY=O+xx[:,:,None]*d+yy[:,:,None]*e
        from scipy.ndimage import map_coordinates
        mask=map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0,mode='constant')>0
        for flip in (False,True):
            Q=np.rot90(mask,2) if flip else mask
            gs=sorted([(z,c) for z,c in components(Q) if c.shape[0]>.10*h and c.sum()>1 and z[0]>0 and z[1]>0 and z[2]<Q.shape[1] and z[3]<Q.shape[0]],key=lambda k:k[0][0])
            if len(gs)!=len(text):continue
            if any(not .44*h<c.shape[0]<1.12*h or not .12<c.shape[1]/c.shape[0]<.88 for (z,c),ch in zip(gs,text) if ch!='.'):continue
            if any(c.shape[0]>.29*h or z[3]<max(a[3] for a,g in gs)-.24*h for (z,c),ch in zip(gs,text) if ch=='.'):continue
            # Only use upright shapes, established by decimal baseline,
            # explicit radius R upper bowl or OCR polygon orientation.
            if flip and '.' not in text:continue
            for (z,c),ch in zip(gs,text):
                if ch!='.':bank.setdefault(ch,[]).append((canonical(c),c.shape,ndi.label(ndi.binary_fill_holes(c)&~c)[1],l.get('bbox_px')))
    def template_radius(f,q):
        if q['kind']!='ring' or not q['number'] or f['line']<.70 or 'R' not in bank or len(bank)<5:return None
        for flip in (False,True):
            G=np.rot90(f['glyphs'],2) if flip else f['glyphs']
            gs=sorted([(z,c) for z,c in components(G) if c.shape[0]>.6*f['h']],key=lambda k:k[0][0])
            if len(gs)!=2:continue
            result=[];quality=[]
            for z,c in gs:
                if not .12<c.shape[1]/c.shape[0]<.95:break
                C=canonical(c);scores=[]
                for ch,templates in bank.items():
                    ss=[]
                    for ref,shape,holes,bb in templates:
                        if bb and ov(bb,f['box'])>.1 or ndi.label(ndi.binary_fill_holes(c)&~c)[1]!=holes or not .60<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.67:continue
                        for dx in (-1,0,1):
                            for dy in (-1,0,1):
                                z0=np.roll(ref,(dy,dx),(0,1))
                                ss.append(.55*min((C&ndi.binary_dilation(z0)).sum()/max(1,C.sum()),(z0&ndi.binary_dilation(C)).sum()/max(1,z0.sum()))+.45*(C&z0).sum()/max(1,(C|z0).sum()))
                    if ss:scores.append((max(ss),ch))
                scores.sort(reverse=True)
                if len(scores)<2 or scores[0][0]<.77 or scores[0][0]-scores[1][0]<.09:break
                quality.append(scores[0][0]);result.append(scores[0][1])
            if len(result)==2 and re.fullmatch(r'R\d',''.join(result)):return ''.join(result),min(quality)
        return None
    if recognizer is None:
        from rapidocr_onnxruntime import RapidOCR
        engine=RapidOCR(text_score=.5,max_side_len=1200,det_limit_side_len=736,det_limit_type='min',width_height_ratio=-1,min_height=1,det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,intra_op_num_threads=2,inter_op_num_threads=1)
        def recognizer(view):
            raw,_=engine(view,use_det=False,use_cls=False,use_rec=True)
            if not raw or len(raw)!=1:return None
            return str(raw[0][-2]),float(raw[0][-1])
    N=r'\d{1,4}(?:\.\d{1,4})?'
    # Explicit symbol/quantity/deviation only; naked digits are not
    # automatically called dimensions merely because they are near a ring.
    grammar=re.compile(r'(?:(\d{1,2})x)?(\()?([RØ])?('+N+r')(°)?(?:(max|min)|±('+N+r')|([+-]'+N+r')/([+-]?'+N+r'))?(\))?',re.I)
    readings=[];begun=time.perf_counter();calls=0
    weld_tails=[l['bbox_px'] for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.85 and re.search(r'ISO\s*(?:5817|4063|18274)',str(l.get('text','')),re.I)]
    for f in proposals:
        q=regions[f['region']];hit=template_radius(f,q)
        if hit:
            match=grammar.fullmatch(hit[0]);readings.append((f,q,hit[0],match.groups(),hit[1]))
            f['template']=True
    # Process one best crop for each region before lower ranked crops.
    by_region={}
    for f in sorted(proposals,key=lambda q:-q['score']):by_region.setdefault(f['region'],[]).append(f)
    order=[ls[k] for k in range(4) for ls in by_region.values() if len(ls)>k]
    for f in order:
        if calls>=100 or time.perf_counter()-begun>12:break
        q=regions[f['region']];g=f['glyphs'];
        if any(z[1] is q and z[0].get('template') for z in readings):continue
        im=Image.fromarray((~g).astype('uint8')*255)
        factor=max(2,min(5,round(60/max(1,f['h']))))
        im=im.resize((im.width*factor,im.height*factor),Image.Resampling.LANCZOS)
        for rot in (0,180):
            if calls>=96 or time.perf_counter()-begun>12:break
            view=im if not rot else im.transpose(Image.Transpose.ROTATE_180)
            view=ImageOps.expand(view,border=12,fill=255).convert('RGB')
            try:first=recognizer(view);calls+=1
            except Exception:continue
            if not first or first[1]<.88:continue
            t=compact(first[0]);m=grammar.fullmatch(t)
            if not m or bool(m[2])!=bool(m[10]) or (m[3] and m[5]):continue
            qty,ref,prefix,val,deg,lim,tol,up,lo,end=m.groups()
            # A zero symmetric tolerance in a rescued partial token is not reliable.
            if tol is not None and float(tol)==0:continue
            if f.get('stack') and not (tol or up or ref or lim) and not deg:
                s1,s2,direction,fullbox=f['stack']
                if (direction==1 and rot==0) or (direction==-1 and rot==180):
                    pair=[]
                    for S in ((s1,s2) if direction==1 else (s2,s1)):
                        if direction==-1:S=np.rot90(S,2)
                        a0=Image.fromarray((~S).astype('uint8')*255)
                        sc=max(2,min(5,round(45/max(1,a0.height))))
                        a0=ImageOps.expand(a0.resize((a0.width*sc,a0.height*sc),Image.Resampling.LANCZOS),border=10,fill=255).convert('RGB')
                        try:
                            p1=recognizer(a0);p2=recognizer(a0.filter(__import__('PIL.ImageFilter',fromlist=['UnsharpMask']).UnsharpMask(radius=1,percent=80,threshold=1)));calls+=2
                        except Exception:break
                        if not p1 or not p2 or min(p1[1],p2[1])<.88 or compact(p1[0])!=compact(p2[0]) or not re.fullmatch(r'(?:[+-]'+N+r'|0(?:\.0+)?)',compact(p1[0])):break
                        pair.append(compact(p1[0]))
                    if len(pair)==2 and (pair[0][0]=='+' or DecimalSafeZero(pair[0])) and (pair[1][0]=='-' or DecimalSafeZero(pair[1])):
                        t2=t+pair[0]+'/'+pair[1];parts2=(qty,ref,prefix,val,deg,None,None,pair[0],pair[1],end)
                        ff=dict(f,box=fullbox,stack_verified=True)
                        # Welding context is independently printed on
                        # the same horizontal reference line and nearby
                        # process tail; never infer values from standards.
                        ff['weld']=any(0<z[0]-fullbox[2]<12*f['h'] and abs(center(z)[1]-fullbox[3])<1.8*f['h'] for z in weld_tails) and f['angle'] in (0,180) and f['line']>.75
                        readings.append((ff,q,t2,parts2,min(first[1],.94)))
                        continue
            if not any((prefix,deg,tol,up,ref)) and q['kind']!='frame' and not f.get('paired'):continue
            if q['kind']=='frame' and any((ref,tol,up,lim)):continue
            if q['kind']!='frame' and f['line']<.58 and not (deg and qty):continue
            if q['kind']=='partial' and not (prefix or deg or tol or up):continue
            if q['old'] and not (prefix or deg or f.get('stack')):continue
            if q['old'] and gap(f['box'],q['old'].get('bbox_px',f['box']))>1.2*q['d']:continue
            if prefix and prefix.upper()=='R' and not lim:
                ar=math.radians(f['angle']);along=np.array([math.cos(ar),math.sin(ar)]);cross=np.array([-along[1],along[0]])
                max_obs=[]
                for l0 in lines:
                    if not l0.get('bbox_px') or compact(l0.get('text','')).lower().rstrip('.')!='max' or float(l0.get('confidence') or 0)<.94:continue
                    delta=center(l0['bbox_px'])-center(f['box'])
                    if abs(np.dot(delta,cross))<.48*f['h'] and .45*f['h']<abs(np.dot(delta,along))<4.7*f['h'] and gap(l0['bbox_px'],f['box'])<1.4*f['h'] and any(compact(a0.get('text','')).lower().rstrip('.')=='max' and float(a0.get('confidence') or 0)>.92 for a0 in l0.get('ocr_alternatives',[])):
                        max_obs.append(l0)
                if len(max_obs)==1:
                    # Read the nominal twice first; the existing two
                    # independent max observations are sufficient for suffix.
                    f=dict(f,suffix_max=max_obs[0]['bbox_px'])
            # Re-read contrasting pixels and a distinct scale; do not use
            # repeated reference values or agreement across separate locations.
            from PIL import ImageFilter
            variant=view.filter(ImageFilter.UnsharpMask(radius=1,percent=90,threshold=1))
            try:second=recognizer(variant);calls+=1
            except Exception:continue
            if not second or second[1]<.87 or compact(second[0]).lower()!=t.lower() or max(first[1],second[1])<.94:continue
            parts=m.groups()
            if f.get('suffix_max'):
                z=f['suffix_max'];b0=f['box'];f=dict(f,box=[min(z[0],b0[0]),min(z[1],b0[1]),max(z[2],b0[2]),max(z[3],b0[3])])
                parts=list(parts);parts[5]='max';parts=tuple(parts);t+=' max'
            readings.append((f,q,t,parts,min(first[1],second[1])))
    out=[]
    for f,q,t,parts,confidence in sorted(readings,key=lambda z:-z[-1]):
        qty,ref,prefix,val,deg,lim,tol,up,lo,end=parts
        if tol is not None and float(tol)==0:continue
        b=list(map(float,f['box']));old=q['old'];no=q['number']
        if any(r is not old and r.get('bbox_px') and ov(b,r['bbox_px'])>.40 for r in rows):continue
        if no and any(r is not old and str(r.get('source_number'))==no for r in rows):continue
        # A ring is only used when all plausible readings near it agree
        # on the engineering token. Neighboring labels are not substituted.
        competing=[u for u in readings if u[1] is q and u[2].lower()!=t.lower() and u[0]['score']>f['score']-.20]
        if competing:continue
        if old and not safe(old):continue
        typ='半径' if prefix and prefix.upper()=='R' else '直径' if prefix else '角度' if deg else '距离'
        if f.get('weld'):typ='焊接尺寸'
        unit='°' if deg else 'mm';qty=int(qty or 1)
        if not 1<=qty<=99:continue
        ud='+'+tol if tol else up;ld='-'+tol if tol else lo
        basic=q['kind']=='frame'
        desc=('图示'+(f'{qty}处' if qty>1 else '所指')+('理论正确' if basic else '参考' if ref else '')+typ+('最大' if lim and lim.lower()=='max' else '最小' if lim else '')+f'为{val}'+('°' if deg else ' mm')+(f'，公差为±{tol}'+('°' if deg else ' mm') if tol else f'，上偏差为{up}，下偏差为{lo}' if up else '')+'。')
        p=dict(type=typ,value=val,display_value=t,quantity=qty,unit=unit,reference=bool(ref),basic=basic,upper_deviation=ud,lower_deviation=ld,upper_limit=None,lower_limit=None,limit_mode=lim.lower() if lim else None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=t,normalized_text=t)
        why='局部真实字形与同页独立字符模板、真实半径引线' if f.get('template') else '独立上下偏差字形、尺寸线和局部OCR重复一致' if f.get('stack_verified') else '局部真实字形、尺寸线或闭合框、两次独立预处理OCR一致'
        if old is None:
            old=dict(id=f'TR-{round(b[0])}-{round(b[1])}',source_number=no,number=no,display_number=no,number_kind='original' if no else None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='reference' if ref else 'candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why])
            rows.append(old)
        old.update(parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=b,bbox_scope='whole_annotation',raw_texts=[t])
        old.setdefault('evidence',{})['targeted_rescue']={'rule':why,'confidence':confidence,'local_angle':f['angle'],'line_support':f['line']}
        out.append([old['id'],why])
    data['targeted_rescue_audit']={'region_count':len(regions),'proposal_count':len(proposals),'recognizer_calls':calls,'accepted_count':len(out),'local_seconds':round(time.perf_counter()-begun,3),'unresolved_regions':[dict(bbox_px=q['box'],reason=q['kind'],number=q['number']) for q in regions if not any(f0[1] is q for f0 in readings)]}
    return out


def raster_external_arrow_finish(data,lines,source,page=1,*,image=None,markers=(),recognizer=None):
    """Find clean single-glyph text beside paired inward-facing OUTSIDE
    arrows. Read glyph by independent same-page OCR examples, not spacing."""
    import re,copy,math
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None:return []
    rows=data.get('items',[]);W,H=image.size
    def ov(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def comps(A):
        L,n=ndi.label(A,np.ones((3,3),bool))
        for j,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield (s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==j
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    bank={}
    for l in lines:
        t=str(l.get('text','')).strip();b=l.get('bbox_px')
        if not b or not re.fullmatch(r'\d',t) or float(l.get('confidence') or 0)<.97:continue
        x,y,X,Y=map(round,b)
        if not 8<Y-y<85 or X-x>Y-y:continue
        q=np.asarray(image.crop((max(0,x-2),max(0,y-2),min(W,X+2),min(H,Y+2))).convert('RGB')).max(2)<165
        cs=[c for z,c in comps(q) if c.shape[0]>.40*(Y-y)]
        if len(cs)!=1 or not .12<cs[0].shape[1]/cs[0].shape[0]<.88:continue
        bank.setdefault(t,[]).append((canon(cs[0]),cs[0].shape, b))
    # A clean isolated digit may have no independent template on this
    # page. Use a bounded direct local OCR fallback only after geometry.
    alltext=' '.join(str(l.get('text','')) for l in lines).lower()
    axis=bool(re.search(r'guide\s*pin|adjusting\s*shaft|衬套|导向销|bushing|shaft',alltext))
    plate=bool(re.search(r'\blever\b|\bhebel\b|摇臂',alltext))
    details=[l['bbox_px'] for l in lines if l.get('bbox_px') and re.fullmatch(r'[A-Z]\s*\(\s*\d+\s*:\s*\d+\s*\)',str(l.get('text','')).strip())]
    if not axis and not (plate and details):return []
    seeds=[]
    for r in rows:
        b=r.get('bbox_px');p=r.get('parsed',{})
        if not b or p.get('type') not in ('距离','宽度','长度') or not re.fullmatch(r'\d{1,2}',str(p.get('value'))) or p.get('upper_deviation') or p.get('reference'):continue
        h=b[3]-b[1]
        if not 10<h<85 or b[2]-b[0]>2.1*h:continue
        if plate and not any(0<b[1]-d[3]<20*h and abs(ctr(b)[0]-ctr(d)[0])<6*h for d in details):continue
        seeds.append((b,h,None))
    if axis:
        for m in markers:
            b=m.get('bbox_px');n=m.get('number')
            if not b or n is None or m.get('number_status')=='conflict' or any(str(r.get('source_number'))==str(n) for r in rows):continue
            h=(b[3]-b[1])*.62
            if 10<h<70:seeds.append((b,h,str(n)))
    out=[];ocr_calls=0
    for seed,h,no in seeds[:25]:
        cx,cy=ctr(seed);x0=max(0,round(cx-6*h));x1=min(W,round(cx+6*h));y0=max(0,round(cy-2*h));y1=min(H,round(cy+5*h))
        A=np.asarray(image.crop((x0,y0,x1,y1)).convert('RGB')).max(2)<165
        if not A.size:continue
        hor=ndi.binary_opening(A,structure=np.ones((1,max(10,round(2.4*h))),bool))
        ver=ndi.binary_opening(A,structure=np.ones((max(9,round(.85*h)),1),bool))
        vs=[(round((z[0]+z[2]-1)/2),z[1],z[3]) for z,c in comps(ver)]
        for z,c in comps(hor):
            L,y,R,Y=z;yy=round((y+Y-1)/2)
            if R-L<2.6*h or Y-y>.22*h:continue
            ex=[x for x,t,b in vs if L<x<R and t<yy-.10*h and b>yy+.10*h]
            for l in ex:
                for r in ex:
                    if not .75*h<r-l<4.2*h:continue
                    rad=max(3,round(.25*h))
                    # Both wedges point inward toward the two extension
                    # lines. Filled tips widen on the outside, not inside.
                    def wedge(t,sgn):
                        js=np.arange(max(3,round(.10*h)),max(5,round(.72*h)))
                        xs=t+sgn*js
                        if min(xs)<0 or max(xs)>=A.shape[1] or yy-rad<0 or yy+rad>=A.shape[0]:return False
                        v=A[yy-rad:yy+rad+1,xs].sum(0)
                        return v.max()>=max(4,.16*h) and v.max()>np.median(v[:max(2,len(v)//4)])+1 and v.max()<=.55*h
                    if not wedge(l,-1) or not wedge(r,1):continue
                    for b,g in comps(A[max(0,round(yy-1.5*h)):max(0,yy-2),max(0,round(l-2.1*h)):min(A.shape[1],round(r+3*h))]):
                        a0=max(0,round(l-2.1*h));b0=max(0,round(yy-1.5*h));u,v,U,V=[b[0]+a0,b[1]+b0,b[2]+a0,b[3]+b0]
                        if not .62*h<g.shape[0]<1.28*h or not .17<g.shape[1]/g.shape[0]<.80 or not .08*h<yy-V<.48*h:continue
                        if not l-.8*h<(u+U)/2<r+2.7*h:continue
                        bb=[u+x0,v+y0,U+x0,V+y0]
                        if any(item.get('bbox_px') and ov(bb,item['bbox_px'])>.35 for item in rows):continue
                        if no and any(str(item.get('source_number'))==no for item in rows):continue
                        if no and not (0<bb[1]-seed[3]<.85*h and abs(ctr(bb)[0]-ctr(seed)[0])<.7*h):continue
                        if not no and (not plate or not (0<bb[1]-seed[3]<3.0*h and abs(ctr(bb)[0]-ctr(seed)[0])<2.0*h)):continue
                        C=canon(g);scores=[]
                        for t,exs in bank.items():
                            ss=[]
                            for ref,shape,bx in exs:
                                if ov(bb,bx)>.1 or not .65<(g.shape[1]/g.shape[0])/(shape[1]/shape[0])<1.50:continue
                                for dy in (-1,0,1):
                                    for dx in (-1,0,1):
                                        z0=np.roll(ref,(dy,dx),(0,1));ss.append(.6*min((C&ndi.binary_dilation(z0)).sum()/max(1,C.sum()),(z0&ndi.binary_dilation(C)).sum()/max(1,z0.sum()))+.4*(C&z0).sum()/max(1,(C|z0).sum()))
                            if ss:scores.append((max(ss),t))
                        scores.sort(reverse=True)
                        matched=len(scores)>=2 and scores[0][0]>=.76 and scores[0][0]-scores[1][0]>=.10
                        if matched:val=scores[0][1];strength=scores[0][0]
                        else:
                            if ocr_calls>=8:continue
                            if recognizer is None:
                                try:
                                    from rapidocr_onnxruntime import RapidOCR
                                    engine=RapidOCR(text_score=.5,width_height_ratio=-1,min_height=1,det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,intra_op_num_threads=2,inter_op_num_threads=1)
                                    def recognizer(view):
                                        raw,_=engine(view,use_det=False,use_cls=False,use_rec=True)
                                        return (str(raw[0][-2]),float(raw[0][-1])) if raw and len(raw)==1 else None
                                except ImportError:continue
                            from PIL import ImageOps,ImageFilter
                            im=Image.fromarray((~g).astype('uint8')*255)
                            im=ImageOps.expand(im.resize((im.width*3,im.height*3),Image.Resampling.LANCZOS),border=12,fill=255).convert('RGB')
                            try:
                                p1=recognizer(im);p2=recognizer(im.filter(ImageFilter.UnsharpMask(radius=1,percent=80,threshold=1)));ocr_calls+=2
                            except Exception:continue
                            if not p1 or not p2 or min(p1[1],p2[1])<.91 or p1[0]!=p2[0] or not re.fullmatch(r'\d',p1[0]):continue
                            val=p1[0];strength=min(p1[1],p2[1])
                        typ='长度' if axis else '宽度'
                        desc=f'图示'+('轴段的轴向长度' if axis else '局部放大图中两尺寸界线间的宽度')+f'为{val} mm。'
                        p=dict(type=typ,value=val,display_value=val,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=val,normalized_text=val)
                        why='外置相对箭头、两条真实尺寸界线及独立数字字形复读'
                        rid=f'EA-{u+x0}-{v+y0}'
                        rows.append(dict(id=rid,parsed=p,original_parsed=copy.deepcopy(p),bbox_px=list(map(int,bb)),bbox_scope='whole_annotation',raw_texts=[val],description=desc,source_number=no,number=no,display_number=no,number_kind='original' if no else None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],evidence={'external_arrow_finish':{'rule':why,'local_read_score':strength}}))
                        out.append([rid,why])
    return out


def raster_nested_axial_pair_finish(data,lines,source,page=1,*,image=None):
    """Classify adjacent axial step and disk thickness using the actual
    shared face and two independent pairs of dimension arrows."""
    import re,copy
    from scipy import ndimage as ndi
    if image is None:return []
    if not any(re.search(r'圆盘|\bdisc\b|\bdisk\b|\bscheibe\b',str(l.get('text','')),re.I) and float(l.get('confidence') or 0)>.83 for l in lines):return []
    rows=data.get('items',[]);W,H=image.size;out=[]
    def safe(r):return not any(r.get(k) for k in ('inspection_confirmed','human_confirmed','manual_override','manual_confirmation'))
    def cand(r):
        p=r.get('parsed',{});b=r.get('bbox_px')
        return b and safe(r) and p.get('type')=='距离' and not p.get('reference') and not p.get('basic') and not p.get('fit') and 10<b[2]-b[0]<80 and b[3]-b[1]>1.15*(b[2]-b[0]) and re.fullmatch(r'\d+(?:\.\d+)?',str(p.get('value','')))
    opts=[r for r in rows if cand(r)]
    for a in opts:
        p=a['parsed'];b=a['bbox_px'];h=b[2]-b[0]
        if p.get('upper_deviation') is not None or p.get('lower_deviation') is not None:continue
        for r in opts:
            if r is a:continue
            q=r['parsed'];c=r['bbox_px']
            if q.get('upper_deviation') is None or q.get('lower_deviation') is None or not 1.3*h<c[0]-b[0]<4*h or not -.6*h<c[1]-b[1]<1.6*h:continue
            x0=max(0,round(b[0]-12*h));x1=min(W,round(c[2]+2*h));y0=max(0,round(min(b[1],c[1])-7*h));y1=min(H,round(max(b[3],c[3])+h))
            A=np.asarray(image.crop((x0,y0,x1,y1)).convert('L'))<145
            if not A.size:continue
            def segs(m,vert):
                z=[]
                for sl in ndi.find_objects(ndi.label(m)[0]):
                    y,x=sl
                    z.append(((x.start+x.stop-1)/2,y.start,y.stop) if vert else ((y.start+y.stop-1)/2,x.start,x.stop))
                return z
            hor=segs(ndi.binary_opening(A,structure=np.ones((1,max(12,round(3*h))),bool)),False)
            ver=segs(ndi.binary_opening(A,structure=np.ones((max(10,round(1.7*h)),1),bool)),True)
            def axes(bb):return [(x,t,z) for x,t,z in ver if -.40*h<x+x0-bb[2]<.60*h and z+y0>bb[1]-.3*h and t+y0<bb[1]-1.0*h]
            def arrow(x,y,d):
                xx=round(x);yy=round(y);rad=max(3,round(.25*h))
                js=np.arange(max(2,round(.1*h)),max(5,round(.76*h)))
                ys=yy+d*js
                if ys.min()<0 or ys.max()>=A.shape[0] or xx-rad<0 or xx+rad>=A.shape[1]:return False
                v=A[ys,xx-rad:xx+rad+1].sum(1)
                return v.max()>=max(4,.18*h) and v.max()>np.median(v[:max(2,len(v)//4)])+1
            found=False
            for x,t,z in axes(b):
                for X,T,Z in axes(c):
                    for mid,L,R in hor:
                        if not max(t,T)<mid<min(z,Z) or not L<x<X<R+.2*h or L>x-4*h:continue
                        upp=[(yy,l,rr) for yy,l,rr in hor if .9*h<mid-yy<3.8*h and l<x-4*h and rr>X-.15*h and T-.2*h<yy<mid]
                        lower=[(yy,l,rr) for yy,l,rr in hor if .75*h<yy-mid<3.8*h and l<x-4*h and x-.15*h<rr<X-.7*h and mid<yy<z]
                        for yy,_,_ in upp:
                            for Y,_,_ in lower:
                                if not arrow(X,yy,1) or not arrow(X,mid,-1) or not arrow(x,mid,-1) or not arrow(x,Y,1):continue
                                found=True;break
                            if found:break
                        if found:break
                    if found:break
                if found:break
            if not found:continue
            for row,typ,desc in [(a,'长度',f'图示轴段的轴向长度为{p["value"]} mm。'),(r,'厚度',f'图示圆盘两轴向端面间的厚度为{q["value"]} mm，上偏差为{q["upper_deviation"]} mm，下偏差为{q["lower_deviation"]} mm。')]:
                row['parsed']['type']=typ;row['parsed']['description']=desc;row['description']=desc;row['original_parsed']=copy.deepcopy(row['parsed'])
                why='圆盘语义、共用端面尺寸界线和两组独立轴向箭头'
                row.setdefault('evidence',{})['nested_axial_pair_finish']={'rule':why}
                out.append([row['id'],why])
    return out


def raster_nested_axial_pair_rerender(data,lines,source,page=1,*,image=None):
    """Retry only unresolved axial pairs on a same-pixel-size PDF rendering.
    Require pixel agreement with the production rendering before merging."""
    import copy,re,fitz
    from pathlib import Path
    from PIL import Image
    from scipy.ndimage import binary_dilation
    if image is None or not source or Path(source).suffix.lower()!='.pdf':return []
    if not any(re.search(r'圆盘|\bdisc\b|\bdisk\b|\bscheibe\b',str(l.get('text','')),re.I) and float(l.get('confidence') or 0)>.83 for l in lines):return []
    opts=[r for r in data.get('items',[]) if r.get('bbox_px') and r.get('parsed',{}).get('type')=='距离' and r['bbox_px'][3]-r['bbox_px'][1]>1.15*(r['bbox_px'][2]-r['bbox_px'][0])]
    if len(opts)<2:return []
    W,H=image.size
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if not pg.get_images() or not any(fitz.Rect(q['bbox']).get_area()>.70*pg.rect.get_area() for q in pg.get_image_info()):return []
        sx,sy=W/pg.rect.width,H/pg.rect.height
        if abs(sx/sy-1)>.025:return []
        px=pg.get_pixmap(matrix=fitz.Matrix(sx,sy),alpha=False)
        alt=Image.frombytes('RGB',(px.width,px.height),px.samples).resize((W,H))
    trial=copy.deepcopy(data);changes=raster_nested_axial_pair_finish(trial,lines,source,page,image=alt)
    if not changes:return []
    ids={a[0] for a in changes};rows=[r for r in data.get('items',[]) if r['id'] in ids]
    if len(rows)!=2:return []
    h=max(r['bbox_px'][2]-r['bbox_px'][0] for r in rows);bb=[min(r['bbox_px'][0] for r in rows),min(r['bbox_px'][1] for r in rows),max(r['bbox_px'][2] for r in rows),max(r['bbox_px'][3] for r in rows)]
    b=(max(0,round(bb[0]-12*h)),max(0,round(bb[1]-7*h)),min(W,round(bb[2]+2*h)),min(H,round(bb[3]+h)))
    A=np.asarray(image.crop(b).convert('L'))<145;B=np.asarray(alt.crop(b).convert('L'))<145
    if not A.size or min((A&binary_dilation(B,iterations=2)).sum()/max(1,A.sum()),(B&binary_dilation(A,iterations=2)).sum()/max(1,B.sum()))<.95:return []
    out=[]
    for r in rows:
        new=next(z for z in trial['items'] if z['id']==r['id'])
        r.update(new);why='生产渲染与同尺寸独立渲染的端面、箭头像素互证'
        r.setdefault('evidence',{})['nested_axial_pair_rerender']={'rule':why}
        out.append([r['id'],why])
    return out


def raster_quantity_angle_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Resolve horizontal repeated angular labels. Require an OCR-observed
    count, a physical degree ring, opposed arrowheads and same-page digit
    glyph evidence. Do not read the inspection number as dimension text."""
    import re,copy
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None or not markers:return []
    rows=data.get('items',[]);W,H=image.size
    def overlap(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def comps(A):
        L,n=ndi.label(A,np.ones((3,3),bool))
        for i,sl in enumerate(ndi.find_objects(L),1):
            if sl is not None:yield (sl[1].start,sl[0].start,sl[1].stop,sl[0].stop),L[sl]==i
    def canon(a):return np.asarray(Image.fromarray(a.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    def hole(a):return ndi.label(ndi.binary_fill_holes(a)&~a)[1]
    # Count tokens must have independent OCR agreement at this location.
    counts=[]
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text',''))).lower().replace('×','x');b=l.get('bbox_px')
        if not b or not re.fullmatch(r'[2-9]\d?x',t) or float(l.get('confidence') or 0)<.80:continue
        if not any(re.sub(r'\s+','',str(a.get('text',''))).lower().replace('×','x')==t and float(a.get('confidence') or 0)>.80 for a in l.get('ocr_alternatives',[])):continue
        h=b[3]-b[1]
        if 12<h<100 and .7*h<b[2]-b[0]<2.8*h:counts.append((l,t,b,h))
    if not counts:return []
    # Learn character strokes from genuine high-confidence angular/scalar
    # observations. Red ring text is intentionally absent from black masks.
    A=_rgb_max(image)<165
    bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text','')));poly=l.get('polygon_px');b=l.get('bbox_px')
        if not b or not poly or not re.fullmatch(r'\d+(?:\.\d+)?°?',t) or len(t)>7 or float(l.get('confidence') or 0)<.965:continue
        P=np.asarray(poly,float);d=P[1]-P[0];e=P[3]-P[0];w=np.linalg.norm(d);h=np.linalg.norm(e)
        if min(w,h)<12 or w<.5*h or abs(d[1])>.2*w:continue
        d/=w;e/=h
        if abs(np.dot(d,e))>.18:continue
        pad=max(3,round(.12*h));O=P[0]-pad*d-pad*e
        x,y=np.meshgrid(np.arange(round(w)+2*pad),np.arange(round(h)+2*pad));XY=O+x[:,:,None]*d+y[:,:,None]*e
        q=ndi.map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0,mode='constant')>0
        gs=sorted([(z,c) for z,c in comps(q) if c.sum()>1 and z[0]>0 and z[1]>0 and z[2]<q.shape[1] and z[3]<q.shape[0]],key=lambda k:k[0][0])
        if len(gs)!=len(t):continue
        if any(not .43*h<c.shape[0]<1.12*h or not .12<c.shape[1]/c.shape[0]<.85 for (_,c),ch in zip(gs,t) if ch.isdigit()):continue
        if any(c.shape[0]>.30*h or z[3]<max(a[3] for a,c0 in gs)-.24*h for (z,c),ch in zip(gs,t) if ch=='.'):continue
        for (z,c),ch in zip(gs,t):
            if ch.isdigit():bank.setdefault(ch,[]).append((canon(c),c.shape,hole(c),b))
    if len(bank)<5:return []
    out=[]
    for l,t,b,h in counts:
        nearby=[m for m in markers if m.get('bbox_px') and m.get('number') is not None and m.get('number_status')=='agree' and 0<b[1]-m['bbox_px'][1]<3*h and abs(ctr(m['bbox_px'])[0]-ctr(b)[0])<1.6*h]
        if len(nearby)!=1:continue
        m=nearby[0];no=str(m['number']);owned=[r for r in rows if str(r.get('source_number'))==no]
        if len(owned)>1:continue
        old=owned[0] if owned else None
        if old and (old['parsed'].get('type')!='距离' or old['parsed'].get('upper_deviation') or old['parsed'].get('lower_deviation') or any(old.get(k) for k in ('human_confirmed','manual_override','inspection_confirmed')) or overlap(old.get('bbox_px',b),b)<.40):continue
        # Right-hand digit and its upper-right small closed degree ring.
        x0=max(0,round(b[2]-.1*h));x1=min(W,round(b[2]+3.0*h));y0=max(0,round(b[1]-.55*h));y1=min(H,round(b[3]+.35*h))
        Q=A[y0:y1,x0:x1];gs=list(comps(Q))
        glyphs=[(z,c) for z,c in gs if .60*h<c.shape[0]<1.25*h and .20<c.shape[1]/c.shape[0]<.80 and abs(z[3]+y0-b[3])<.30*h and z[0]>.08*h]
        rings=[(z,c) for z,c in gs if .17*h<c.shape[0]<.45*h and .70<c.shape[1]/c.shape[0]<1.30 and hole(c)==1]
        pairs=[(z,c,a,g) for z,c in glyphs for a,g in rings if -.10*h<a[0]-z[2]<.35*h and -.30*h<a[1]-z[1]<.18*h]
        if len(pairs)!=1:continue
        z,c,a,g=pairs[0];box=[b[0],min(b[1],a[1]+y0,z[1]+y0),a[2]+x0,max(b[3],z[3]+y0)]
        if any(r is not old and r.get('bbox_px') and overlap(box,r['bbox_px'])>.35 for r in rows):continue
        # Require substantial real arrowhead ink at either side of the
        # annotation. Their sides are outside the text band.
        yc=round((b[1]+b[3])/2);left=A[max(0,round(yc-.6*h)):min(H,round(yc+.6*h)),max(0,round(b[0]-2.8*h)):max(0,round(b[0]-.3*h))]
        right=A[max(0,round(yc-.6*h)):min(H,round(yc+.6*h)),min(W,round(box[2]+.3*h)):min(W,round(box[2]+3.5*h))]
        def arrow(q):
            if not q.size:return False
            v=q.sum(0)
            return any(.18*h<c.shape[0]<.55*h and .4*h<c.shape[1]<2.7*h for z,c in comps(q)) or (v.max()>=.25*h and (v>=.18*h).sum()>=.35*h)
        if not arrow(left) or not arrow(right):continue
        C=canon(c);scores=[]
        for k,examples in bank.items():
            ss=[]
            for ref,shape,holes,bb in examples:
                if overlap(bb,box)>.1 or holes!=hole(c) or not .65<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.55:continue
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        B=np.roll(ref,(dy,dx),(0,1));ss.append(.55*min((C&ndi.binary_dilation(B)).sum()/max(1,C.sum()),(B&ndi.binary_dilation(C)).sum()/max(1,B.sum()))+.45*(C&B).sum()/max(1,(C|B).sum()))
            if ss:scores.append((max(ss),k))
        scores.sort(reverse=True)
        if len(scores)<2 or scores[0][0]<.78 or scores[0][0]-scores[1][0]<.085:continue
        val=scores[0][1];qty=int(t[:-1]);raw=f'{qty}x{val}°';desc=f'图示{qty}处所指的角度均为{val}°。'
        p=dict(type='角度',value=val,display_value=raw,quantity=qty,unit='°',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        why='数量双次OCR、右上独立度数圆环、两侧真实箭头及同页角度字符模板'
        if old is None:
            old=dict(id=f'QA-{round(box[0])}-{round(box[1])}',source_number=no,number=no,display_number=no,number_kind='original',suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why]);rows.append(old)
        old.update(parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=box,bbox_scope='whole_annotation',raw_texts=[raw])
        old.setdefault('evidence',{})['quantity_angle_finish']={'rule':why,'template_score':scores[0][0]}
        out.append([old['id'],why])
    return out


def raster_weld_tolerance_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Read stacked tolerances on a physical welding reference line.
    Process-tail text gates the crop; the numeric values are independently
    read from black components using same-page OCR character templates."""
    import re,copy
    from PIL import Image
    from scipy import ndimage as ndi
    if image is None or not markers:return []
    tails=[l for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.90 and re.search(r'ISO\s*(?:5817|4063)',str(l.get('text','')),re.I)]
    if not tails:return []
    rows=data.get('items',[]);W,H=image.size;A=_rgb_max(image)<165
    def ctr(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def comps(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield (s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==i
    def hole(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    bank={}
    for l in lines:
        b=l.get('bbox_px');t=re.sub(r'\s+','',str(l.get('text','')));conf=float(l.get('confidence') or 0)
        if not b or conf<.93:continue
        x,y,X,Y=map(round,b);h=Y-y
        if not 12<h<70:continue
        prefix=re.match(r'^(\d{3})/',t) if re.search('ISO',t,re.I) else None
        if not prefix and not re.fullmatch(r'\(?\d+(?:\.\d+)?\)?',t):continue
        if prefix:X=min(X,x+round(3*h))
        if X-x<h*.12 or X-x>15*h:continue
        M=A[max(0,y-2):min(H,Y+2),max(0,x-2):min(W,X+2)]
        gs=sorted([(z,c) for z,c in comps(M) if c.sum()>1],key=lambda q:q[0][0])
        if prefix:
            gs=[(z,c) for z,c in gs if .5*h<c.shape[0]<1.12*h][:3];t=prefix[1]
        if len(gs)!=len(t):continue
        if any(not .45*h<c.shape[0]<1.20*h or not .10<c.shape[1]/c.shape[0]<.95 for (z,c),k in zip(gs,t) if k.isdigit()):continue
        if any(c.shape[0]>.35*h or z[3]<max(a[3] for a,g in gs)-.25*h for (z,c),k in zip(gs,t) if k=='.'):continue
        for (z,c),k in zip(gs,t):
            if k.isdigit():bank.setdefault(k,[]).append((canon(c),c.shape,hole(c),b))
    if len(bank)<9:return []
    def read(c,b):
        C=canon(c);scores=[];nh=hole(c)
        for k,examples in bank.items():
            vals=[]
            for ref,shape,holes,bb in examples:
                if ov(bb,b)>.01 or holes!=nh or not .58<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.72:continue
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        R=np.roll(ref,(dy,dx),(0,1));vals.append(.57*min((C&ndi.binary_dilation(R)).sum()/max(1,C.sum()),(R&ndi.binary_dilation(C)).sum()/max(1,R.sum()))+.43*(C&R).sum()/max(1,(C|R).sum()))
            if vals:scores.append((max(vals),k))
        scores.sort(reverse=True)
        if not scores:return None
        if len(scores)==1:
            # A unique topology (a two-hole digit, or a slender vertical
            # digit) must also have strong independent stroke agreement.
            if scores[0][0]<.85 or not (nh==2 or (nh==0 and c.shape[1]/c.shape[0]<.25 and scores[0][0]>.92)):return None
        elif scores[0][0]<.80 or scores[0][0]-scores[1][0]<.095:return None
        return scores[0][1]
    out=[]
    for l in tails[:8]:
        b=l['bbox_px'];h=b[3]-b[1]
        if not 15<h<80:continue
        x0=max(0,round(b[0]-14*h));x1=min(W,round(b[0]+.1*h));y0=max(0,round(b[1]-3*h));y1=min(H,round(b[3]+.6*h))
        M=A[y0:y1,x0:x1]
        if not M.size:continue
        base_candidates=[z for z,c in comps(ndi.binary_opening(M,structure=np.ones((1,round(6*h)),bool))) if z[2]-z[0]>7*h and abs(z[1]+y0-ctr(b)[1])<.40*h and z[2]+x0>b[0]-.85*h]
        if len(base_candidates)!=1:continue
        L,yy,R,Y=base_candidates[0];base=round((yy+Y-1)/2)
        dashed=[z for z,c in comps(M[base+2:min(M.shape[0],base+round(.45*h)),L:R]) if .20*h<z[2]-z[0]<.65*h and z[3]-z[1]<.15*h]
        if len(dashed)<5:continue
        q=M[max(0,base-round(1.1*h)):min(M.shape[0],base+round(1.1*h)),max(0,L-round(1.1*h)):min(M.shape[1],L+round(1.1*h))]
        found_circle=False
        if q.size:
            cy=base-max(0,base-round(1.1*h));cx=L-max(0,L-round(1.1*h))
            aa=np.arange(0,2*np.pi,2*np.pi/32);fq=ndi.binary_dilation(q,iterations=1)
            for rad in np.arange(.45*h,.85*h,.05*h):
                for dx in (-.15*h,0,.15*h):
                    for dy in (-.12*h,0,.12*h):
                        xs=np.rint(cx+dx+rad*np.cos(aa)).astype(int);ys=np.rint(cy+dy+rad*np.sin(aa)).astype(int)
                        if min(xs)>=0 and max(xs)<q.shape[1] and min(ys)>=0 and max(ys)<q.shape[0] and fq[ys,xs].mean()>.78:found_circle=True
        if not found_circle:continue
        gs=[(z,c) for z,c in comps(M) if L+.65*h<z[0]<z[2]<L+5*h and base-2.1*h<z[1]<z[3]<base-.10*h and c.sum()>1]
        large=sorted([(z,c) for z,c in gs if .68*h<c.shape[0]<1.10*h and .10<c.shape[1]/c.shape[0]<.80 and .35*h<base-z[3]<.85*h],key=lambda q:q[0][0])
        if not 1<=len(large)<=4 or max(z[3] for z,c in large)-min(z[3] for z,c in large)>.13*h:continue
        u=large[0][0][0];U=large[-1][0][2];v=min(z[1] for z,c in large);V=max(z[3] for z,c in large)
        def sequence(items,base0):
            parts=[]
            for i,(z,c) in enumerate(items):
                if i:
                    z0=items[i-1][0]
                    ds=[a for a,g in gs if z0[2]<a[0]<a[2]<z[0] and .04*h<a[3]-a[1]<.18*h and a[2]-a[0]<.18*h and abs(a[3]-base0)<.15*h]
                    if len(ds)>1:return None
                    if ds:parts.append('.')
                k=read(c,[z[0]+x0,z[1]+y0,z[2]+x0,z[3]+y0])
                if k is None:return None
                parts.append(k)
            return ''.join(parts)
        nominal=sequence(large,V)
        if not nominal or not re.fullmatch(r'\d+(?:\.\d+)?',nominal):continue
        small=[(z,c) for z,c in gs if U<z[0]<U+2.1*h and .43*h<c.shape[0]<.72*h and .17<c.shape[1]/c.shape[0]<.78]
        upper=sorted([(z,c) for z,c in small if v-.65*h<z[1]<v+.1*h and z[3]<V-.35*h],key=lambda q:q[0][0])
        lower=sorted([(z,c) for z,c in small if V-.30*h<z[1]<V+.25*h and .10*h<base-z[3]<.4*h],key=lambda q:q[0][0])
        if not upper or not lower or len(upper)>4 or len(lower)>4 or abs(upper[0][0][0]-lower[0][0][0])>.27*h:continue
        def sign(items):
            z=items[0][0];cand=[]
            for a,c in gs:
                if not -.05*h<z[0]-a[2]<.30*h or not .035*h<c.shape[0]<.50*h or not .11*h<c.shape[1]<.40*h or abs((a[1]+a[3]-z[1]-z[3])/2)>.19*h:continue
                if c.shape[0]>.15*h and c.sum(0).max()>.70*c.shape[0] and c.sum(1).max()>.70*c.shape[1]:cand.append('+')
                elif c.shape[0]<.20*h and c.shape[1]>.16*h:cand.append('-')
            return cand[0] if len(cand)==1 else None
        up=sequence(upper,max(z[3] for z,c in upper));lo=sequence(lower,max(z[3] for z,c in lower))
        if not up or not lo or not re.fullmatch(r'\d+(?:\.\d+)?',up) or not re.fullmatch(r'\d+(?:\.\d+)?',lo):continue
        su,sl=sign(upper),sign(lower)
        if (su!='+' and float(up)!=0) or (sl!='-' and float(lo)!=0):continue
        up=('+'+up) if su else up;lo=('-'+lo) if sl else lo
        box=[u+x0,min(z[1] for z,c in upper+large)+y0,max(z[2] for z,c in upper+lower+large)+x0,max(z[3] for z,c in lower+large)+y0]
        ms=[m for m in markers if m.get('bbox_px') and m.get('number') is not None and m.get('number_status')!='conflict' and abs(ctr(m['bbox_px'])[0]-ctr(box)[0])<1.7*h and 0<m['bbox_px'][1]-(base+y0)<2*h]
        if len(ms)!=1:continue
        n=str(ms[0]['number']);old=[r for r in rows if str(r.get('source_number'))==n]
        if len(old)>1:continue
        old=old[0] if old else None
        if old and (old['parsed'].get('type') not in ('距离','待确认') or old['parsed'].get('upper_deviation') or old['parsed'].get('lower_deviation') or any(old.get(k) for k in ('manual_override','human_confirmed','inspection_confirmed')) or not ov(old.get('bbox_px',box),box)>.35):continue
        if any(r is not old and r.get('bbox_px') and ov(r['bbox_px'],box)>.35 for r in rows):continue
        raw=f'{nominal} {up}/{lo}';desc=f'图示连接处采用环焊，焊接尺寸为{nominal} mm，上偏差为{up} mm，下偏差为{lo} mm。'
        p=dict(type='焊接尺寸',value=nominal,display_value=raw,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=up,lower_deviation=lo,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        why='焊接工艺尾部、环焊圆、实虚双参考线、上下偏差及同页数字模板'
        if old is None:
            old=dict(id=f'WT-{box[0]}-{box[1]}',source_number=n,number=n,display_number=n,number_kind='original',suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why]);rows.append(old)
        old.update(parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=box,bbox_scope='whole_annotation',raw_texts=[raw])
        old.setdefault('evidence',{})['weld_tolerance_finish']={'rule':why};out.append([old['id'],why])
    return out


def raster_long_radius_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Recover long slanted quantity/radius/tolerance labels using the
    complete real glyph run. A partial quantity OCR token seeds the angle;
    explicit R, multiplier, ±, decimal points and a leader are mandatory."""
    import re,math,copy
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None or not markers:return []
    rows=data.get('items',[]);W,H=image.size
    def ctr(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def comps(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield (s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==i
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    def hole(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    seeds=[]
    for m in markers:
        b=m.get('bbox_px');n=m.get('number')
        if not b or n is None or m.get('number_status')!='agree' or any(str(r.get('source_number'))==str(n) for r in rows):continue
        d=b[3]-b[1]
        if not 25<d<120:continue
        for l in lines:
            bb=l.get('bbox_px');P=l.get('polygon_px');s=re.sub(r'\s+','',str(l.get('text',''))).replace('×','x').lower()
            if not bb or not P or not re.fullmatch(r'(?:\d{1,2}x|x\d{0,2})',s) or not .34<float(l.get('confidence') or 0) or np.linalg.norm(ctr(bb)-ctr(b))>3.5*d:continue
            P=np.asarray(P,float);vec=P[1]-P[0];v=np.linalg.norm(vec)
            if v<10:continue
            ang=(math.degrees(math.atan2(vec[1],vec[0]))+90)%180-90
            if not 12<abs(ang)<84:continue
            seeds.append((m,ang,bb))
    if not seeds:return []
    A=_rgb_max(image)<165;bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text',''))).replace('×','x').upper();P=l.get('polygon_px');b=l.get('bbox_px')
        if not b or not P or float(l.get('confidence') or 0)<.94 or not re.fullmatch(r'(?:\d+X)?R?\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?)?',t) or len(t)>14:continue
        P=np.asarray(P,float);d1=P[1]-P[0];e=P[3]-P[0];w=np.linalg.norm(d1);h=np.linalg.norm(e)
        if not 9<h<100 or w<.12*h or w>15*h:continue
        d1/=w;e/=h
        pd=max(2,round(.15*h));O=P[0]-pd*d1-pd*e
        xx,yy=np.meshgrid(np.arange(round(w)+2*pd),np.arange(round(h)+2*pd));XY=O+xx[:,:,None]*d1+yy[:,:,None]*e
        mask=ndi.map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0)>0
        for flip in (False,True):
            M=np.rot90(mask,2) if flip else mask
            gs=sorted([(z,c) for z,c in comps(M) if c.sum()>1 and z[0]>0 and z[1]>0 and z[2]<M.shape[1] and z[3]<M.shape[0]],key=lambda x:x[0][0])
            if len(gs)!=len(t) or (flip and '.' not in t):continue
            med=np.median([c.shape[0] for (z,c),k in zip(gs,t) if k.isdigit()])
            if med<8 or any(not .68*med<c.shape[0]<1.35*med or not .08<c.shape[1]/c.shape[0]<.87 for (z,c),k in zip(gs,t) if k.isdigit()):continue
            if any(c.shape[0]>.3*med or z[3]<max(a[3] for a,g in gs)-.24*med for (z,c),k in zip(gs,t) if k=='.'):continue
            for (z,c),k in zip(gs,t):
                if k!='.':bank.setdefault(k,[]).append((canon(c),c.shape,hole(c),b))
    if 'R' not in bank or '±' not in bank or sum(k.isdigit() for k in bank)<9:return []
    def read(c,b):
        C=canon(c);scores=[];nh=hole(c)
        for k,ex in bank.items():
            vals=[]
            for ref,shape,holes,bb in ex:
                if ov(bb,b)>.05 or holes!=nh or not .55<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.8:continue
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        R=np.roll(ref,(dy,dx),(0,1));vals.append(.57*min((C&ndi.binary_dilation(R)).sum()/max(1,C.sum()),(R&ndi.binary_dilation(C)).sum()/max(1,R.sum()))+.43*(C&R).sum()/max(1,(C|R).sum()))
            if vals:scores.append((max(vals),k))
        scores.sort(reverse=True)
        if not scores or scores[0][0]<.76:return None
        if len(scores)<2 and (scores[0][1]!='±' or scores[0][0]<.82):return None
        if len(scores)>1 and scores[0][0]-scores[1][0]<.105:return None
        return scores[0][1]
    def cross(c):
        if hole(c) or not .22<c.shape[1]/c.shape[0]<.9:return False
        h,w=c.shape;yy,xx=np.where(c);u=xx/max(1,w-1);v=yy/max(1,h-1)
        return (np.minimum(abs(u-v),abs(u+v-1))<.25).mean()>.88 and all(c[:max(1,h//4),i:j].sum()>0 and c[-max(1,h//4):,i:j].sum()>0 for i,j in ((0,max(1,w//3)),(2*w//3,w)))
    out=[]
    for m,ang,b0 in seeds[:8]:
        b=m['bbox_px'];n=str(m['number'])
        if any(str(r.get('source_number'))==n for r in rows):continue
        cx,cy=ctr(b);d=b[3]-b[1];rr=round(4.9*d)
        x0=max(0,round(cx)-rr);y0=max(0,round(cy)-rr);x1=min(W,round(cx)+rr);y1=min(H,round(cy)+rr)
        Q=A[y0:y1,x0:x1];votes={}
        for a0 in (ang,ang+180):
            for angle in np.arange(round(a0)-8,round(a0)+8.1,.5):
                M=ndi.rotate(Q.astype('uint8'),angle,order=0)>0
                co,si=math.cos(math.radians(angle)),math.sin(math.radians(angle))
                def inv(u,v):
                    xx=u-(M.shape[1]-1)/2;yy=v-(M.shape[0]-1)/2
                    return (co*xx-si*yy+(Q.shape[1]-1)/2+x0,si*xx+co*yy+(Q.shape[0]-1)/2+y0)
                mx=(M.shape[1]-1)/2;my=(M.shape[0]-1)/2
                gs=sorted([(z,c) for z,c in comps(M) if c.sum()>1],key=lambda q:q[0][0])
                tall=[(z,c) for z,c in gs if .29*d<c.shape[0]<.73*d and .11<c.shape[1]/c.shape[0]<1.16 and abs(z[3]-my)<1.7*d]
                tested=set()
                for z,c in tall:
                    h=c.shape[0];base=z[3]
                    aligned=[(a,g) for a,g in tall if abs(a[3]-base)<.18*h and .79*h<g.shape[0]<1.20*h]
                    runs=[]
                    for a,g in aligned:
                        if not runs or a[0]-runs[-1][-1][0][2]>1.82*h:runs.append([])
                        runs[-1].append((a,g))
                    for run in runs:
                        if len(run)<5 or len(run)>14:continue
                        u,U=run[0][0][0],run[-1][0][2];v=min(a[1] for a,g in run);V=max(a[3] for a,g in run)
                        if (u,U,v,V) in tested:continue
                        tested.add((u,U,v,V))
                        if not 5*h<U-u<13*h or not u-.8*h<mx<U+.8*h or not .24*d<my-V<1.25*d:continue
                        # Must have the actual uninterrupted sloping leader
                        # immediately underneath this entire glyph run.
                        band=M[V+1:min(M.shape[0],round(V+.48*h)),u:U]
                        if not band.size or ndi.binary_dilation(band,structure=np.ones((3,1),bool)).sum(1).max()<.87*(U-u):continue
                        # Include punctuation and a short multiplier only
                        # when their physical placement agrees with baseline.
                        extra=[(a,g) for a,g in gs if u<a[0]<a[2]<U and v-.1*h<a[1]<a[3]<V+.16*h and abs(a[3]-base)<.23*h and .04*h<g.shape[0]<.77*h and g.shape[1]<.70*h]
                        run=sorted(run+extra,key=lambda q:q[0][0]);token=[]
                        for a,g in run:
                            pts=[inv(xx,yy) for xx in (a[0],a[2]) for yy in (a[1],a[3])];bb=[min(q[0] for q in pts),min(q[1] for q in pts),max(q[0] for q in pts),max(q[1] for q in pts)]
                            if g.shape[0]<.22*h and g.shape[1]<.22*h:ch='.'
                            elif g.shape[0]<.77*h:ch='X' if cross(g) else None
                            else:ch=read(g,bb)
                            if ch is None:break
                            token.append(ch)
                        if len(token)!=len(run):continue
                        t=''.join(token);match=re.fullmatch(r'([2-9]\d?)XR(\d+(?:\.\d+)?)±(\d+(?:\.\d+)?)',t)
                        if not match or float(match[3])<=0:continue
                        # The OCR seed must overlap the quantity glyphs.
                        pts=[inv(xx,yy) for xx in (run[0][0][0],run[1][0][2]) for yy in (v,V)]
                        qb=[min(q[0] for q in pts),min(q[1] for q in pts),max(q[0] for q in pts),max(q[1] for q in pts)]
                        if ov(qb,b0)<.16:continue
                        pts=[inv(xx,yy) for xx in (u,U) for yy in (v,V)]
                        bb=[min(q[0] for q in pts),min(q[1] for q in pts),max(q[0] for q in pts),max(q[1] for q in pts)]
                        if any(r.get('bbox_px') and ov(r['bbox_px'],bb)>.40 for r in rows):continue
                        votes.setdefault(t,{})[round(float(angle),2)]=bb
        # Re-read at neighboring independently deskewed angles. Varying
        # valid strings are kept unresolved, never choose by expected value.
        if len(votes)!=1:continue
        t,accepted=next(iter(votes.items()))
        if len(accepted)<2:continue
        qty,val,tol=re.fullmatch(r'(\d+)XR(\d+(?:\.\d+)?)±(\d+(?:\.\d+)?)',t).groups()
        bb=list(accepted.values())[len(accepted)//2];raw=f'{qty}x R{val}±{tol}'
        desc=f'图示{qty}处所指圆弧的半径均为{val} mm，公差为±{tol} mm。'
        p=dict(type='半径',value=val,display_value=raw,quantity=int(qty),unit='mm',reference=False,basic=False,upper_deviation='+'+tol,lower_deviation='-'+tol,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        why='完整斜向引线、数量符号、半径符号和小数公差字形，多角度互证'
        r=dict(id=f'LR-{round(bb[0])}-{round(bb[1])}',source_number=n,number=n,display_number=n,number_kind='original',suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=bb,bbox_scope='whole_annotation',raw_texts=[raw],evidence={'long_radius_finish':{'rule':why}})
        rows.append(r);out.append([r['id'],why])
    return out


def raster_diameter_stack_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Read a stacked diameter annotation from its nominal and two
    independent deviation bands; reject unless the slashed circle and
    a physical dimension line are observed."""
    import re,math,copy
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None or not markers:return []
    rows=data.get('items',[]);W,H=image.size
    def ctr(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def comps(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield (s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==i
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    def hole(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    seeds=[]
    for m in markers:
        b=m.get('bbox_px');n=m.get('number')
        if not b or n is None or m.get('number_status')!='agree' or any(str(r.get('source_number'))==str(n) for r in rows):continue
        d=b[3]-b[1]
        if not 25<d<100:continue
        for l in lines:
            bb=l.get('bbox_px');t=re.sub(r'\s+','',str(l.get('text','')))
            if not bb or not re.fullmatch(r'[ØΦ⌀]?\d+[.]\d+(?::\d+){2,}',t) or float(l.get('confidence') or 0)<.6 or np.linalg.norm(ctr(bb)-ctr(b))>3*d:continue
            seeds.append((m,bb))
    if not seeds:return []
    A=_rgb_max(image)<165;bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text',''))).replace('×','x').upper();P=l.get('polygon_px');b=l.get('bbox_px')
        if not b or not P or float(l.get('confidence') or 0)<.94 or not re.fullmatch(r'(?:\d+X)?R?\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?)?',t) or len(t)>14:continue
        P=np.asarray(P,float);d1=P[1]-P[0];e=P[3]-P[0];w=np.linalg.norm(d1);h=np.linalg.norm(e)
        if not 9<h<100 or w<.12*h or w>15*h:continue
        d1/=w;e/=h
        pd=max(2,round(.15*h));O=P[0]-pd*d1-pd*e
        xx,yy=np.meshgrid(np.arange(round(w)+2*pd),np.arange(round(h)+2*pd));XY=O+xx[:,:,None]*d1+yy[:,:,None]*e
        mask=ndi.map_coordinates(A,[XY[:,:,1],XY[:,:,0]],order=0)>0
        for flip in (False,True):
            M=np.rot90(mask,2) if flip else mask
            gs=sorted([(z,c) for z,c in comps(M) if c.sum()>1 and z[0]>0 and z[1]>0 and z[2]<M.shape[1] and z[3]<M.shape[0]],key=lambda x:x[0][0])
            if len(gs)!=len(t) or (flip and '.' not in t):continue
            med=np.median([c.shape[0] for (z,c),k in zip(gs,t) if k.isdigit()])
            if med<8 or any(not .68*med<c.shape[0]<1.35*med or not .08<c.shape[1]/c.shape[0]<.87 for (z,c),k in zip(gs,t) if k.isdigit()):continue
            if any(c.shape[0]>.3*med or z[3]<max(a[3] for a,g in gs)-.24*med for (z,c),k in zip(gs,t) if k=='.'):continue
            for (z,c),k in zip(gs,t):
                if k!='.':bank.setdefault(k,[]).append((canon(c),c.shape,hole(c),b))
    if sum(k.isdigit() for k in bank)<9:return []
    def read(c,b):
        C=canon(c);scores=[];nh=hole(c)
        for k,ex in bank.items():
            if not k.isdigit():continue
            vals=[]
            for ref,shape,holes,bb in ex:
                if ov(bb,b)>.05 or holes!=nh or not .55<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.8:continue
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        R=np.roll(ref,(dy,dx),(0,1));vals.append(.57*min((C&ndi.binary_dilation(R)).sum()/max(1,C.sum()),(R&ndi.binary_dilation(C)).sum()/max(1,R.sum()))+.43*(C&R).sum()/max(1,(C|R).sum()))
            if vals:scores.append((max(vals),k))
        scores.sort(reverse=True)
        # The zero has a long central closed cavity; unlike 6 or 9,
        # it occupies both the upper and lower halves of the digit.
        if nh==1:
            holes=list(comps(ndi.binary_fill_holes(c)&~c))
            if len(holes)==1:
                z,g=holes[0];h=c.shape[0]
                if z[1]<.26*h and z[3]>.74*h and z[3]-z[1]>.53*h:
                    if any(k=='0' and sc>.65 for sc,k in scores):return '0'
        if not scores or scores[0][0]<.79:return None
        if len(scores)<2 and (scores[0][1]!='±' or scores[0][0]<.82):return None
        if len(scores)>1 and scores[0][0]-scores[1][0]<.105:return None
        return scores[0][1]
    out=[]
    for m,seed in seeds[:8]:
        b=m['bbox_px'];n=str(m['number']);cx,cy=ctr(b);d=b[3]-b[1]
        if any(str(r.get('source_number'))==n for r in rows):continue
        rr=round(3.3*d);x0=max(0,round(cx)-rr);y0=max(0,round(cy)-rr);x1=min(W,round(cx)+rr);y1=min(H,round(cy)+rr);Q=A[y0:y1,x0:x1]
        hits={}
        for rot in range(4):
            M=np.rot90(Q,rot);F=ndi.binary_dilation(M,iterations=1)
            def inv(u,v):
                if rot==0:return (u+x0,v+y0)
                if rot==1:return (Q.shape[1]-1-v+x0,u+y0)
                if rot==2:return (Q.shape[1]-1-u+x0,Q.shape[0]-1-v+y0)
                return (v+x0,Q.shape[0]-1-u+y0)
            def bbox(z):
                p=[inv(xx,yy) for xx in (z[0],z[2]) for yy in (z[1],z[3])]
                return [min(a[0] for a in p),min(a[1] for a in p),max(a[0] for a in p),max(a[1] for a in p)]
            gs=sorted([(a,g) for a,g in comps(M) if g.sum()>1],key=lambda q:q[0][0])
            tall=[(a,g) for a,g in gs if .34*d<g.shape[0]<.75*d and .09<g.shape[1]/g.shape[0]<.85]
            for z,c in tall:
                h=c.shape[0];base=z[3]
                aligned=[(a,g) for a,g in tall if abs(a[3]-base)<.13*h and .80*h<g.shape[0]<1.20*h]
                runs=[]
                for a,g in aligned:
                    if not runs or a[0]-runs[-1][-1][0][2]>.95*h:runs.append([])
                    runs[-1].append((a,g))
                for run in runs:
                    if not 2<=len(run)<=5 or not any(a==z for a,g in run):continue
                    u,U=run[0][0][0],run[-1][0][2];v=min(a[1] for a,g in run);V=max(a[3] for a,g in run)
                    if ov(bbox([u,v,U,V]),seed)<.40 or u-2*h<0 or V+.5*h>=M.shape[0]:continue
                    band=M[V+1:round(V+.5*h),round(u-1.2*h):min(M.shape[1],round(U+2.1*h))]
                    if not band.size or ndi.binary_dilation(band,structure=np.ones((3,1),bool)).sum(1).max()<.85*band.shape[1]:continue
                    # Circular glyph crossed by an oblique slash, near the
                    # actual nominal start and baseline.
                    aa=np.arange(0,2*np.pi,2*np.pi/40);found=None
                    for x in range(round(u-1.18*h),round(u-.72*h)):
                        for y in range(round(V-.52*h),round(V-.13*h)):
                            for rad in range(max(3,round(.34*h)),round(.53*h)+1):
                                xs=np.rint(x+rad*np.cos(aa)).astype(int);ys=np.rint(y+rad*np.sin(aa)).astype(int)
                                if min(xs)<0 or max(xs)>=M.shape[1] or min(ys)<0 or max(ys)>=M.shape[0] or F[ys,xs].mean()<.87:continue
                                t=np.arange(-rad-2,rad+3);xx=np.rint(x+.52*t).astype(int);yy=np.rint(y-.86*t).astype(int)
                                if min(xx)>=0 and max(xx)<M.shape[1] and min(yy)>=0 and max(yy)<M.shape[0] and F[yy,xx].mean()>.85:found=(x,y,rad);break
                            if found:break
                        if found:break
                    if not found:continue
                    def sequence(ls):
                        token=[]
                        for i,(a,g) in enumerate(ls):
                            if i:
                                prev=ls[i-1][0]
                                dots=[q for q,k in gs if prev[2]<q[0]<q[2]<a[0] and .035*h<k.shape[0]<.20*h and .035*h<k.shape[1]<.20*h and abs(q[3]-a[3])<.16*h]
                                if len(dots)>1:return None
                                if dots:token.append('.')
                            k=read(g,bbox(a))
                            if k is None:return None
                            token.append(k)
                        return ''.join(token)
                    nominal=sequence(run)
                    if not nominal or not re.fullmatch(r'\d+(?:\.\d+)?',nominal):continue
                    small=[(a,g) for a,g in gs if U<a[0]<U+3.4*h and .43*h<g.shape[0]<.74*h and .12<g.shape[1]/g.shape[0]<.78]
                    upper=sorted([(a,g) for a,g in small if v-.55*h<a[1]<v+.08*h and a[3]<V-.36*h],key=lambda q:q[0][0])
                    lower=sorted([(a,g) for a,g in small if v+.35*h<a[1]<V-.1*h and V-.13*h<a[3]<V+.35*h],key=lambda q:q[0][0])
                    if not upper or not lower or len(upper)>5 or len(lower)>5 or abs(upper[0][0][0]-lower[0][0][0])>.22*h:continue
                    up=sequence(upper);lo=sequence(lower)
                    if not up or not lo or not re.fullmatch(r'\d+(?:\.\d+)?',up) or not re.fullmatch(r'\d+(?:\.\d+)?',lo):continue
                    # Both actual signs must exist, never assume symmetry.
                    def sign(ls):
                        a=ls[0][0]
                        for z,c in gs:
                            if not -.02*h<a[0]-z[2]<.24*h or abs((z[1]+z[3]-a[1]-a[3])/2)>.15*h or not .09*h<c.shape[1]<.40*h:continue
                            if .16*h<c.shape[0]<.50*h and c.sum(0).max()>.7*c.shape[0] and c.sum(1).max()>.7*c.shape[1]:return '+'
                            if .035*h<c.shape[0]<.15*h and c.shape[1]>.10*h:return '-'
                    if sign(upper)!='+' or sign(lower)!='-':continue
                    xx,yy,rad=found;box=bbox([xx-rad-2,min(v,upper[0][0][1]),max(a[2] for a,g in lower+upper),max(a[3] for a,g in lower+run)])
                    if any(r.get('bbox_px') and ov(r['bbox_px'],box)>.5 for r in rows):continue
                    hits[(nominal,up,lo)]=box
        if len(hits)!=1:continue
        (val,up,lo),bb=next(iter(hits.items()));raw=f'Ø{val}+{up}/-{lo}'
        desc=f'图示圆柱段的直径为{val} mm，上偏差为+{up} mm，下偏差为-{lo} mm。'
        p=dict(type='直径',value=val,display_value=raw,quantity=1,unit='mm',reference=False,basic=False,upper_deviation='+'+up,lower_deviation='-'+lo,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        why='真实直径斜杠圆、尺寸线、独立上下偏差与同页数字模板'
        r=dict(id=f'DS-{round(bb[0])}-{round(bb[1])}',source_number=n,number=n,display_number=n,number_kind='original',suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=bb,bbox_scope='whole_annotation',raw_texts=[raw],evidence={'diameter_stack_finish':{'rule':why}})
        rows.append(r);out.append([r['id'],why])
    return out


def raster_native_small_radius_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Decode decimal radii from native-resolution scan evidence, only
    near an actual inspection ring. No filename or answer-dependent logic."""
    import re,math,copy,fitz
    from pathlib import Path
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None or not source or Path(source).suffix.lower()!='.pdf':return []
    rows=data.get('items',[]);W,H=image.size
    if not any(l.get('bbox_px') and float(l.get('confidence') or 0)>=.6 and re.fullmatch(r'(?:[2-9]X)?R0[.]?',re.sub(r'\s+','',str(l.get('text',''))).upper().replace('×','X').replace('O','0')) for l in lines):return []
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if not any(fitz.Rect(i['bbox']).get_area()>.70*pg.rect.get_area() and i['width']*i['height']>=3.2*W*H for i in pg.get_image_info()):return []
    def ctr(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def comps(q):
        L,n=ndi.label(q,np.ones((3,3),bool))
        for i,s in enumerate(ndi.find_objects(L),1):
            if s is not None:yield (s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==i
    def canonical(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    def voids(c):
        C=ndi.binary_closing(np.pad(c,2),structure=np.ones((3,3),bool))[2:-2,2:-2]|c
        return [(z,g) for z,g in comps(ndi.binary_fill_holes(C)&~C) if g.sum()>max(3,c.size*.015)]
    def hole(c):return len(voids(c))
    def rp(c):
        h,w=c.shape;v=voids(c)
        if len(v)!=1 or not .22<w/h<.80 or v[0][0][3]>.63*h:return False
        bot=c[-max(2,round(.18*h)):].any(0)
        return bot[:max(1,w//3)].any() and bot[2*w//3:].any() and not bot[w//2] and c[:h//2,:max(1,w//3)].sum()>.04*h*w
    def zero(c):
        v=voids(c);h,w=c.shape
        return len(v)==1 and v[0][0][1]<.25*h and v[0][0][3]>.74*h and v[0][1].shape[0]>.58*h and .22<w/h<.74
    def cross(c):
        if hole(c) or not .22<c.shape[1]/c.shape[0]<.9:return False
        h,w=c.shape;yy,xx=np.where(c);u=xx/max(1,w-1);v=yy/max(1,h-1)
        return (np.minimum(abs(u-v),abs(u+v-1))<.27).mean()>.85 and all(c[:max(1,h//4),i:j].sum()>0 and c[-max(1,h//4):,i:j].sum()>0 for i,j in ((0,max(1,w//3)),(2*w//3,w)))
    rgb=np.asarray(image.convert('RGB'));red=(rgb[:,:,0]>130)&(rgb[:,:,1]<145)&(rgb[:,:,2]<145)&(rgb[:,:,0].astype('int16')-rgb[:,:,1]>55)&(rgb[:,:,0].astype('int16')-rgb[:,:,2]>55)
    rings=[]
    for b,c in comps(red):
        x,y,X,Y=b;d=Y-y
        if not 13<d<105 or not .75<(X-x)/d<1.28 or not .35<(ndi.binary_fill_holes(c)&~c).sum()/((X-x)*d)<.9:continue
        if not .03*W<x<.96*W or not .03*H<y<.94*H:continue
        rings.append(list(b))
    if len(rings)<3:return []
    seeds=[]
    for l in lines:
        b=l.get('bbox_px');P=l.get('polygon_px');t=re.sub(r'\s+','',str(l.get('text',''))).upper().replace('×','X').replace('O','0')
        if not b or not P or not re.fullmatch(r'(?:[2-9]X)?R0[.]?',t) or float(l.get('confidence') or 0)<.6:continue
        if any(r.get('bbox_px') and ov(b,r['bbox_px'])>.6 for r in rows):continue
        nearby=[q for q in rings if gap(q,b)<2.3*(q[3]-q[1])]
        if not nearby:continue
        nearest=min(nearby,key=lambda q:np.linalg.norm(ctr(q)-ctr(b)))
        if any(ov(b,v[0])>.55 for v in seeds):continue
        seeds.append((b,nearest,t,False))
    if not seeds:return []
    # A low-confidence digit inside a currently unlinked circle can be
    # an incomplete inspection marker, not the engineering dimension.
    for q in rings:
        if any(r.get('bbox_px') and gap(q,r['bbox_px'])<.60*(q[3]-q[1]) for r in rows):continue
        if any(np.linalg.norm(ctr(q)-ctr(a[1]))<.85*(q[3]-q[1]) for a in seeds):continue
        if any(l.get('bbox_px') and re.fullmatch(r'\d{1,2}',str(l.get('text','')).strip()) and .30<float(l.get('confidence') or 0)<.85 and ov(l['bbox_px'],q)>.72 for l in lines):
            seeds.append((q,q,'',True))
    if not seeds:return []
    # Render only pages whose embedded scan has materially more source
    # samples than the production bitmap. Cap the extra work and memory.
    with fitz.open(str(source)) as doc:
        pg=doc[page-1];ims=[i for i in pg.get_image_info() if fitz.Rect(i['bbox']).get_area()>.70*pg.rect.get_area()]
        if not ims:return []
        im0=max(ims,key=lambda i:i['width']*i['height'])
        if im0['width']*im0['height']<3.2*W*H:return []
        factor=min(3.,math.sqrt(37e6/(W*H)),math.sqrt(im0['width']*im0['height']/(W*H)))
        if factor<1.75:return []
        # Preserve original page geometry and match the existing pixel grid.
        F=max(2,int(round(factor)))
        if W*H*F*F>39e6:return []
        px=pg.get_pixmap(matrix=fitz.Matrix(W*F/pg.rect.width,H*F/pg.rect.height),alpha=False)
        im=Image.frombytes('RGB',(px.width,px.height),px.samples).resize((W*F,H*F))
    A=np.asarray(im.convert('RGB')).max(2)<170
    bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text',''))).upper();b=l.get('bbox_px')
        if not b or float(l.get('confidence') or 0)<.95 or not re.fullmatch(r'R?\d+\.\d+(?:±\d+(?:\.\d+)?)?',t) or len(t)>14:continue
        x,y,X,Y=np.asarray(b)*F;h=min(X-x,Y-y);pd=max(3,round(.15*h))
        Q=A[max(0,round(y)-pd):min(A.shape[0],round(Y)+pd),max(0,round(x)-pd):min(A.shape[1],round(X)+pd)]
        for rot in range(4):
            M=np.rot90(Q,rot);gs=sorted([(z,c) for z,c in comps(M) if c.sum()>2 and z[0]>0 and z[1]>0 and z[2]<M.shape[1] and z[3]<M.shape[0]],key=lambda x:x[0][0])
            if len(gs)!=len(t):continue
            med=np.median([c.shape[0] for (z,c),k in zip(gs,t) if k.isdigit()])
            if med<12 or any(not .70*med<c.shape[0]<1.3*med or not .08<c.shape[1]/c.shape[0]<.9 for (z,c),k in zip(gs,t) if k.isdigit()):continue
            if any(c.shape[0]>.3*med or z[3]<max(a[3] for a,g in gs)-.24*med for (z,c),k in zip(gs,t) if k=='.'):continue
            for (z,c),k in zip(gs,t):
                if k.isdigit():bank.setdefault(k,[]).append((canonical(c),c.shape,hole(c),b))
    if len(bank)<5:return []
    def digit(c,b):
        if zero(c):return '0'
        if hole(c)==2:
            vs=sorted(voids(c),key=lambda q:q[0][1])
            if vs[0][0][3]<.55*c.shape[0] and vs[1][0][1]>.35*c.shape[0] and all(g.sum()>.045*c.size for _,g in vs):return '8'
        C=canonical(c);scores=[];nh=hole(c)
        for k,ex in bank.items():
            vals=[]
            for ref,shape,holes,bb in ex:
                if ov(bb,b)>.05 or holes!=nh or not .55<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.8:continue
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        R=np.roll(ref,(dy,dx),(0,1));vals.append(.57*min((C&ndi.binary_dilation(R)).sum()/max(1,C.sum()),(R&ndi.binary_dilation(C)).sum()/max(1,R.sum()))+.43*(C&R).sum()/max(1,(C|R).sum()))
            if vals:scores.append((max(vals),k))
        scores.sort(reverse=True)
        if len(scores)>1 and scores[0][1]=='6' and scores[0][0]>.87 and scores[0][0]-scores[1][0]>.085:
            vs=voids(c)
            if len(vs)==1 and vs[0][0][1]>.30*c.shape[0] and vs[0][0][3]>.75*c.shape[0]:return '6'
        return scores[0][1] if len(scores)>1 and scores[0][0]>.76 and scores[0][0]-scores[1][0]>.11 else None
    out=[]
    for seed,ring,hint,ring_only in seeds[:12]:
        cx,cy=ctr(seed)*F;d=(ring[3]-ring[1])*F;rr=round(2.65*d)
        x0=max(0,round(cx)-rr);y0=max(0,round(cy)-rr);x1=min(W*F,round(cx)+rr);y1=min(H*F,round(cy)+rr)
        Q=A[y0:y1,x0:x1];votes={};seen_angles=set();coarse_hits=[]
        prefix_read=any(l.get('bbox_px')==seed and sum(float(q.get('confidence') or 0)>.85 and re.fullmatch(r'R[0O]\.?',re.sub(r'\s+','',str(q.get('text',''))).upper()) is not None for q in [l]+l.get('ocr_alternatives',[]))>=2 for l in lines)
        max_read=any(l.get('bbox_px') and gap(l['bbox_px'],seed)<1.3*d/F and sum(float(q.get('confidence') or 0)>.94 and str(q.get('text','')).lower().rstrip('.')=='max' for q in [l]+l.get('ocr_alternatives',[]))>=2 for l in lines)
        def scan(angle):
            M=ndi.rotate(Q.astype('uint8'),angle,order=0)>0
            co,si=math.cos(math.radians(angle)),math.sin(math.radians(angle))
            def inv(u,v):
                xx=u-(M.shape[1]-1)/2;yy=v-(M.shape[0]-1)/2
                return ((co*xx-si*yy+(Q.shape[1]-1)/2+x0)/F,(si*xx+co*yy+(Q.shape[0]-1)/2+y0)/F)
            def bbox(z):
                pp=[inv(xx,yy) for xx in (z[0],z[2]) for yy in (z[1],z[3])]
                return [min(q[0] for q in pp),min(q[1] for q in pp),max(q[0] for q in pp),max(q[1] for q in pp)]
            def forward(b):
                xx=b[0]*F-(Q.shape[1]-1)/2-x0;yy=b[1]*F-(Q.shape[0]-1)/2-y0
                return (co*xx+si*yy+(M.shape[1]-1)/2,-si*xx+co*yy+(M.shape[0]-1)/2)
            gs=sorted([(z,c) for z,c in comps(M) if c.sum()>2],key=lambda q:q[0][0])
            tall=[(z,c) for z,c in gs if .30*d<c.shape[0]<.68*d and .15<c.shape[1]/c.shape[0]<.82]
            anchors=[(a,c,False) for a,c in tall if rp(c)]
            # A radius prefix can touch the neighbouring projection stroke.
            # Permit a virtual R position only if the R0 prefix itself was
            # read independently twice and a separate MAX observation exists.
            if hint in ('R0','R0.') and prefix_read and max_read:
                for z,g in tall:
                    if not zero(g):continue
                    hh=g.shape[0];a=(round(z[0]-.73*hh),z[1],round(z[0]-.28*hh),z[3])
                    # Must really contain ink at the missing prefix location.
                    if a[0]<0 or a[1]<0 or np.count_nonzero(M[a[1]:a[3],a[0]:a[2]])<.10*hh*hh:continue
                    anchors.append((a,np.ones((hh,1),bool),True))
            for a,c,touching in anchors:
                h=c.shape[0];base=a[3]
                for z,g in tall:
                    if not .08*h<z[0]-a[2]<.48*h or abs(z[3]-base)>.15*h or not .84*h<g.shape[0]<1.18*h or not zero(g):continue
                    # Read the actual decimal point and the next full-height
                    # digit, not a nominal guessed from a nearby dimension.
                    for e,k in tall:
                        if not .35*h<e[0]-z[2]<1.30*h or abs(e[3]-base)>.17*h or not .84*h<k.shape[0]<1.20*h:continue
                        dots=[(q,f) for q,f in gs if z[2]<q[0]<q[2]<e[0] and .035*h<f.shape[0]<.23*h and .035*h<f.shape[1]<.23*h and abs(q[3]-base)<.15*h]
                        if len(dots)!=1:continue
                        u,U=a[0],e[2];v,V=min(a[1],z[1],e[1]),max(a[3],z[3],e[3])
                        core=bbox([u,v,U,V])
                        if ring_only or ov(core,seed)>.22:coarse_hits.append(angle)
                        if not ring_only and not hint.startswith(tuple(str(k)+'X' for k in range(2,10))) and ov(core,seed)<.22:continue
                        # The line must continue underneath the whole label.
                        band=M[V+1:min(M.shape[0],round(V+.46*h)),u:U]
                        if not band.size or ndi.binary_dilation(band,structure=np.ones((5,1),bool)).sum(1).max()<.86*(U-u):continue
                        # Marker must be adjacent to the text in the actual
                        # deskewed coordinates, not merely its axis bbox.
                        mx,my=forward(ctr(ring))
                        if not .43*d<math.hypot(max(u-mx,mx-U,0),max(v-my,my-V,0))<2.0*d:continue
                        qty=1
                        if hint.startswith(tuple(str(k)+'X' for k in range(2,10))):
                            prev=[(p,j) for p,j in gs if .28*h<p[0]<p[2]<a[0] and .51*h<j.shape[0]<.84*h and .10*h<a[0]-p[2]<.62*h and abs(p[3]-base)<.18*h and cross(j)]
                            if len(prev)!=1:continue
                            p,j=prev[0];pre=[(q,f) for q,f in tall if .08*h<p[0]-q[2]<.55*h and abs(q[3]-base)<.18*h and .82*h<f.shape[0]<1.2*h]
                            if len(pre)!=1:continue
                            q,f=pre[0];num=digit(f,bbox(q))
                            if num is None or num!=hint[0] or int(num)<2:continue
                            qty=int(num);u=q[0];v=min(v,q[1]);V=max(V,q[3])
                        else:
                            # Refuse a standalone R when a physical count
                            # glyph precedes it; avoid dropping quantity.
                            if any(.08*h<a[0]-p[2]<.62*h and .51*h<j.shape[0]<.84*h and abs(p[3]-base)<.18*h and cross(j) for p,j in gs):continue
                        # A suffix 'max' consists of m (three feet), a
                        # (one closed bowl), and x (crossed diagonals).
                        suf=[(p,j) for p,j in gs if U+.32*h<p[0]<p[2]<U+3.4*h and .47*h<j.shape[0]<.88*h and abs(p[3]-base)<.22*h]
                        limit=None
                        if suf:
                            if len(suf)!=3:continue
                            (p,j),(q,f),(r,j2)=suf
                            if not .38*h<p[0]-U<1.2*h or not .03*h<q[0]-p[2]<.32*h or not .10*h<r[0]-q[2]<.47*h or hole(j)!=0 or hole(f)!=1 or not cross(j2):continue
                            foot=j[-max(2,round(j.shape[0]*.18)):].any(0);runs=np.count_nonzero(np.diff(np.r_[False,foot,False]))//2
                            if runs!=3 or j.shape[1]<1.15*j2.shape[1]:continue
                            limit='max';U=r[2];V=max(V,r[3]);v=min(v,p[1])
                            band=M[V+1:min(M.shape[0],round(V+.48*h)),u:U]
                            if not band.size or ndi.binary_dilation(band,structure=np.ones((5,1),bool)).sum(1).max()<.82*(U-u):continue
                        if touching and limit!='max':continue
                        # Reject any extra nominal digit/tolerance connected
                        # to this glyph run; this prevents partial outputs.
                        if any(U+.01*h<p[0]<U+.67*h and abs(p[3]-base)<.18*h and .7*h<j.shape[0]<1.24*h for p,j in gs):continue
                        box=bbox([u,v,U,V])
                        if not ring_only and ov(box,seed)<.25:continue
                        if any(r.get('bbox_px') and ov(box,r['bbox_px'])>.52 and np.linalg.norm(ctr(box)-ctr(r['bbox_px']))<.7*max(box[2]-box[0],box[3]-box[1]) for r in rows):continue
                        # Circle adjacency resolved in rotated coordinates.
                        def ring_distance(q):
                            xx,yy=forward(ctr(q));return math.hypot(max(u-xx,xx-U,0),max(v-yy,yy-V,0))
                        q0=min(rings,key=ring_distance)
                        if q0!=ring and ring_distance(q0)<.75*ring_distance(ring):continue
                        val=digit(k,bbox(e))
                        if val is None:continue
                        votes.setdefault((qty,'0.'+val,limit),{})[round(angle,2)]=box
                        coarse_hits.append(angle)
        # Rotation only on the bounded local neighbourhood. Coarse angles
        # provide a fast line direction search, then refine around it.
        for angle in range(-180,180,5):
            scan(angle);seen_angles.add(angle)
        for angle in list(set(coarse_hits)):
            for a in range(round(angle)-3,round(angle)+4):
                if a not in seen_angles:scan(a);seen_angles.add(a)
        # A complete, independently read max suffix may supersede
        # an isolated partial read of the same nominal at the same place.
        if len(votes)==2:
            full=[k for k,vv in votes.items() if k[2]=='max' and len(vv)>=2]
            if len(full)==1:
                k=full[0];bare=(k[0],k[1],None)
                if bare in votes and len(votes[bare])*2<=len(votes[k]) and all(ov(bb,next(iter(votes[k].values())))>.8 for bb in votes[bare].values()):
                    del votes[bare]
        if len(votes)!=1:continue
        (qty,val,limit),accepted=next(iter(votes.items()))
        if len(accepted)<2:continue
        box=list(accepted.values())[len(accepted)//2]
        if any(r.get('bbox_px') and ov(box,r['bbox_px'])>.58 and np.linalg.norm(ctr(box)-ctr(r['bbox_px']))<.7*max(box[2]-box[0],box[3]-box[1]) for r in rows):continue
        # Only inherit an already reliable marker; never guess a red
        # inspection number from the engineering glyphs.
        mm=[q for q in markers if q.get('number') is not None and q.get('bbox_px') and ov(q['bbox_px'],ring)>.65 and q.get('number_status')=='agree']
        no=str(mm[0]['number']) if len(mm)==1 and not any(str(r.get('source_number'))==str(mm[0]['number']) for r in rows) else None
        if no is None and not mm and not any(q.get('bbox_px') and ov(q['bbox_px'],ring)>.55 and q.get('number_status')=='conflict' for q in markers):
            reads=set()
            for l in lines:
                if not l.get('bbox_px') or ov(l['bbox_px'],ring)<.78:continue
                cx,cy=ctr(l['bbox_px'])
                if not (ring[0]<cx<ring[2] and ring[1]<cy<ring[3]):continue
                n=str(l.get('text','')).strip()
                if not re.fullmatch(r'\d{1,3}',n) or float(l.get('confidence') or 0)<.94:continue
                if len({str(q.get('ocr_pass')) for q in [l]+l.get('ocr_alternatives',[]) if str(q.get('text','')).strip()==n and float(q.get('confidence') or 0)>.93 and q.get('ocr_pass')})>=2:
                    reads.add(n)
            if len(reads)==1 and not any(str(r.get('source_number')) in reads for r in rows):no=next(iter(reads))
        raw=(f'{qty}x ' if qty>1 else '')+'R'+val+(' max' if limit else '')
        desc=(f'图示{qty}处所指' if qty>1 else '图示所指')+'圆弧过渡处的半径'+('最大为' if limit else '为')+val+' mm。'
        p=dict(type='半径',value=val,display_value=raw,quantity=qty,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=limit,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        why='原始扫描分辨率、真实半径/小数字形、引线及局部多角度互证'
        rid=f'NR-{round(box[0])}-{round(box[1])}'
        r=dict(id=rid,source_number=no,number=no,display_number=no,number_kind='original' if no else None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=box,bbox_scope='whole_annotation',raw_texts=[raw],evidence={'native_small_radius_finish':{'rule':why,'ring_bbox_px':ring}})
        rows.append(r);out.append([rid,why])
    # Native single-digit dimensions between two extension lines.
    # Ring candidates require physical arrows at both ends; a textual
    # hardness-zone anchor can also seed an unnumbered locating dimension.
    scalar_seeds=[]
    for q in rings:
        if any(r.get('bbox_px') and gap(q,r['bbox_px'])<.62*(q[3]-q[1]) for r in rows):continue
        if any(ov(q,r.get('evidence',{}).get('native_small_radius_finish',{}).get('ring_bbox_px',[0,0,0,0]))>.6 for r in rows):continue
        scalar_seeds.append((ctr(q),q,False))
    hard=[l for l in lines if l.get('bbox_px') and float(l.get('confidence') or 0)>.94 and re.search(r'hardness\s*measuring\s*area',str(l.get('text','')),re.I)]
    if hard and any(re.search(r'haertemessstelle|härtemessstelle|硬度测量区域',str(l.get('text','')),re.I) and float(l.get('confidence') or 0)>.85 for l in lines):
        for l in hard[:2]:
            b=l['bbox_px'];h=min(b[2]-b[0],b[3]-b[1])
            if not 8<h<75:continue
            if b[3]-b[1]>b[2]-b[0]:ends=[((b[0]+b[2])/2,b[1]),((b[0]+b[2])/2,b[3])]
            else:ends=[(b[0],(b[1]+b[3])/2),(b[2],(b[1]+b[3])/2)]
            for c in ends:
                d=1.35*h;scalar_seeds.append((np.array(c),[c[0]-d/2,c[1]-d/2,c[0]+d/2,c[1]+d/2],True))
    for center,ring,hardness in scalar_seeds[:28]:
        d=(ring[3]-ring[1])*F;cx,cy=center*F;rr=round(3.0*d if hardness else 2.3*d)
        x0=max(0,round(cx)-rr);y0=max(0,round(cy)-rr);x1=min(W*F,round(cx)+rr);y1=min(H*F,round(cy)+rr);Q=A[y0:y1,x0:x1]
        hits=[]
        for rot in range(4):
            M=np.rot90(Q,rot)
            def inv(u,v):
                if rot==0:return ((u+x0)/F,(v+y0)/F)
                if rot==1:return ((Q.shape[1]-1-v+x0)/F,(u+y0)/F)
                if rot==2:return ((Q.shape[1]-1-u+x0)/F,(Q.shape[0]-1-v+y0)/F)
                return ((v+x0)/F,(Q.shape[0]-1-u+y0)/F)
            def bbox(z):
                pp=[inv(xx,yy) for xx in (z[0],z[2]) for yy in (z[1],z[3])]
                return [min(a[0] for a in pp),min(a[1] for a in pp),max(a[0] for a in pp),max(a[1] for a in pp)]
            hor=ndi.binary_opening(M,structure=np.ones((1,max(12,round(1.05*d))),bool))
            ver=ndi.binary_opening(M,structure=np.ones((max(10,round(.60*d)),1),bool))
            vs=[z for z,c in comps(ver)]
            gs=list(comps(M))
            for z,c in comps(hor):
                L,y,R,Y=z;yy=round((y+Y-1)/2);length=R-L
                if not 1.05*d<length<3.6*d or Y-y>.13*d or not .15*d<yy<M.shape[0]-.15*d:continue
                if not all(any(abs((a[0]+a[2])/2-end)<.11*d and a[1]<yy-.18*d and a[3]>yy+.18*d for a in vs) for end in (L,R)):continue
                # Outward-pointing arrows: both filled wedges widen from
                # the extension line toward the interior.
                rad=max(3,round(.13*d));js=np.arange(max(2,round(.045*d)),round(min(.48*d,.28*length)))
                if len(js)<5 or min(L+js)<0 or max(R-js)>=M.shape[1] or yy-rad<0 or yy+rad>=M.shape[0]:continue
                if max(L+js)>=R or min(R-js)<=L:continue
                def wedge(xs):
                    v=M[yy-rad:yy+rad+1,xs].sum(0)
                    return (v[-max(3,len(v)//4):].mean()>v[:max(3,len(v)//4)].mean()+.06*d and v.max()>.10*d and v.max()<.34*d)
                if not wedge(L+js) or not wedge(R-js):continue
                for a,g in gs:
                    h=g.shape[0];u,v,U,V=a
                    if not .31*d<h<.70*d or not .14<g.shape[1]/h<.82 or not L+.25*length<(u+U)/2<L+.75*length or not .07*h<yy-V<.40*h:continue
                    # Only a genuinely isolated full-height digit, not
                    # one piece of a longer decimal/diameter/angle label.
                    if any(q!=a and u-1.2*h<q[0]<U+1.2*h and abs(q[3]-V)<.26*h and .05*h<f.shape[0]<1.35*h and .04*h<f.shape[1]<1.0*h for q,f in gs):continue
                    bb=bbox(a);linebox=bbox([L,yy-1,R,yy+1])
                    if any(r.get('bbox_px') and (ov(bb,r['bbox_px'])>.40 or np.linalg.norm(ctr(bb)-ctr(r['bbox_px']))<.25*d/F) for r in rows):continue
                    if not hardness:
                        # The real ring should sit beyond the line on the
                        # opposite side of the printed digit.
                        linecenter=np.array(inv((L+R)/2,yy));textcenter=ctr(bb)
                        delta=center-linecenter;dv=textcenter-linecenter
                        if np.dot(delta,dv)>=-.18*(d/F)**2 or np.linalg.norm(delta)>2.8*d/F:continue
                        if min(rings,key=lambda q:gap(q,bb))!=ring:continue
                    else:
                        if np.linalg.norm(center-ctr(bb))>3.15*d/F:continue
                    val=digit(g,bb)
                    if val is None:continue
                    hits.append((val,bb,linebox))
        uniq=[]
        for z in hits:
            if not any(z[0]==k[0] and ov(z[1],k[1])>.75 for k in uniq):uniq.append(z)
        if len(uniq)!=1:continue
        val,bb,linebox=uniq[0]
        # A second independent geometry-based observation is not needed
        # for an isolated digit: both arrows, extension lines and an
        # independent same-page glyph already witness the annotation.
        mm=[q for q in markers if q.get('number') is not None and q.get('bbox_px') and ov(q['bbox_px'],ring)>.65 and q.get('number_status')=='agree']
        no=str(mm[0]['number']) if not hardness and len(mm)==1 and not any(str(r.get('source_number'))==str(mm[0]['number']) for r in rows) else None
        desc=f'图示硬度测量区域的定位距离为{val} mm。' if hardness else f'图示两尺寸界线之间的距离为{val} mm。'
        p=dict(type='距离',value=val,display_value=val,quantity=1,unit='mm',reference=False,basic=False,upper_deviation=None,lower_deviation=None,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=val,normalized_text=val)
        why='原始扫描分辨率、独立数字模板、双箭头与双尺寸界线'
        rid=f'NS-{round(bb[0])}-{round(bb[1])}'
        rows.append(dict(id=rid,source_number=no,number=no,display_number=no,number_kind='original' if no else None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[why],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[why],parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=bb,bbox_scope='whole_annotation',raw_texts=[val],evidence={'native_scalar_finish':{'rule':why,'ring_bbox_px':ring if not hardness else None,'line_bbox_px':linebox}}))
        out.append([rid,why])
    return out


def raster_local_glyph_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Local connected glyph recovery for reference diameter repeats,
    unlinked angular callouts and misparsed stacked unilateral deviations."""
    import re,math,copy
    from scipy import ndimage as ndi, signal
    from PIL import Image
    from decimal import Decimal
    if image is None:return []
    W,H=image.size;rows=data.get('items',[]);out=[]
    unresolved=[m for m in markers if m.get('number_status')=='agree' and m.get('bbox_px') and m.get('number') is not None and not any(str(r.get('source_number'))==str(m['number']) for r in rows)]
    refrows=[r for r in rows if r.get('bbox_px') and r.get('parsed',{}).get('type')=='直径' and r.get('parsed',{}).get('reference') and not r.get('parsed',{}).get('upper_deviation') and not r.get('parsed',{}).get('lower_deviation')]
    if not unresolved and not refrows:return []
    A=_rgb_max(image)<165
    def comps(M):
        L,n=ndi.label(M,np.ones((3,3),bool))
        return [( (s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==i) for i,s in enumerate(ndi.find_objects(L),1) if s is not None]
    def ctr(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def existing(b):return any(r.get('bbox_px') and ov(b,r['bbox_px'])>.36 for r in rows)
    def emit(b,typ,val,raw,reason,*,no=None,ref=False,up=None,lo=None,lim=None):
        if existing(b):return
        if no and any(str(r.get('source_number'))==str(no) for r in rows):return
        if typ=='角度':desc=f'图示两轮廓方向之间的夹角为{val}°。'
        elif typ=='直径':desc=f'图示所指圆柱段的参考直径为{val} mm。'
        elif typ=='宽度':desc=f'图示两相邻平行槽壁之间的宽度为{val} mm，上偏差为{up} mm，下偏差为{lo} mm。'
        else:desc=f'图示所指过渡圆弧的半径为{val} mm。'
        p=dict(type=typ,value=val,display_value=raw,quantity=1,unit='°' if typ=='角度' else 'mm',reference=ref,basic=False,upper_deviation=up,lower_deviation=lo,upper_limit=None,lower_limit=None,limit_mode=lim,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        rid=f'LG-{round(b[0])}-{round(b[1])}';rows.append(dict(id=rid,source_number=no,number=no,display_number=no,number_kind='original' if no else None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[reason],inspection_role='reference' if ref else 'candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[reason],parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=list(map(float,b)),bbox_scope='whole_annotation',raw_texts=[raw],evidence={'local_glyph_finish':{'rule':reason}}));out.append([rid,reason])
    # Explicit auxiliary-dimension convention is required. The accepted
    # reference annotation is used as a pixel template only; another
    # independently visible complete glyph run must match, plus two
    # extension lines and its own dimension axis.
    if refrows and any(re.search(r'auxiliary\s*dimension|Hilfsmass|为参考尺寸|是参考尺寸',str(l.get('text','')),re.I) for l in lines):
        for r in refrows[:6]:
            b=r['bbox_px'];p=r['parsed'];v=str(p.get('value',''))
            if not re.fullmatch(r'\d+(?:\.\d+)?',v):continue
            obs=[l for l in lines if l.get('bbox_px') and ov(l['bbox_px'],b)>.70 and re.fullmatch(r'[\[(][QØ@Φ⌀0]'+re.escape(v)+r'\)',re.sub(r'\s+','',str(l.get('text','')))) and float(l.get('confidence') or 0)>.70]
            if not obs:continue
            z=max(obs,key=lambda l:(l['bbox_px'][2]-l['bbox_px'][0])*(l['bbox_px'][3]-l['bbox_px'][1]))['bbox_px'];x,y,X,Y=map(round,z);h=min(X-x,Y-y)
            if not 15<h<85 or not 2<max(X-x,Y-y)/h<6:continue
            # Focus on orthographic views above the notes and title block.
            # Never perform this search on the full high-resolution page.
            if Y>.67*H or X>.85*W:continue
            Q=A[y:Y,x:X].astype('float32');Z=Q-Q.mean()
            if Z.std()<.12:continue
            # True source appearance: exact-size normalized correlation;
            # one match per physically distinct text location.
            a0=max(0,round(.027*W));a1=min(W,round(.85*W));b0=max(0,round(.04*H));b1=min(H,round(.68*H))
            # Existing reference templates more than 4% of the page are
            # unusual and not suitable for matching.
            if Q.size>.04*(a1-a0)*(b1-b0):continue
            T=A[b0:b1,a0:a1].astype('float32')
            S=signal.fftconvolve(T,Z[::-1,::-1],mode='valid')
            K=signal.fftconvolve(T,np.ones(Q.shape,dtype='float32'),mode='valid')
            C=S/np.sqrt(np.maximum(.01,K-K*K/Q.size)*(Z*Z).sum())
            for _ in range(5):
                yy,xx=np.unravel_index(np.argmax(C),C.shape);score=float(C[yy,xx]);C[max(0,yy-Q.shape[0]):yy+Q.shape[0],max(0,xx-Q.shape[1]):xx+Q.shape[1]]=-1
                if score<.81:break
                box=[int(xx+a0),int(yy+b0),int(xx+a0+Q.shape[1]),int(yy+b0+Q.shape[0])]
                if existing(box) or gap(b,box)<3*h:continue
                # Vertical reference callout is printed immediately left of
                # a dimension axis that crosses two long extension strokes.
                if Y-y<=X-x:continue
                u,t,U,B=box;cy=(t+B)/2;rad=round(3*h);xx0=max(0,U-round(.25*h));xx1=min(W,U+round(.85*h));yy0=max(0,t-rad);yy1=min(H,B+rad)
                if yy1-yy0<5*h or xx1<=xx0:continue
                vs=A[yy0:yy1,xx0:xx1].sum(0);axis=xx0+int(np.argmax(vs))
                if vs.max()<.65*(yy1-yy0):continue
                def extension(y0,y1):
                    a=A[max(0,y0):min(H,y1),max(0,axis-3*h):min(W,axis+3*h)]
                    if not a.size:return []
                    return np.flatnonzero(a.sum(1)>1.5*h)+max(0,y0)
                above=extension(round(t-2*h),round(t+.15*h));below=extension(round(B-.15*h),round(B+2*h))
                if not len(above) or not len(below):continue
                emit(box,'直径',v,'Ø'+v,'完整参考直径像素模板在独立位置高相关，且有自身尺寸线与两端界线',ref=True)
    if not unresolved:return out
    # Build a page-local engineering digit bank from separately recognized
    # glyphs. The matching glyph itself never supplies its own template.
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((24,40),Image.Resampling.NEAREST))>0
    def holes(c):return ndi.label(ndi.binary_fill_holes(c)&~c)[1]
    bank={}
    for l in lines:
        t=re.sub(r'\s+','',str(l.get('text','')));b=l.get('bbox_px')
        if not b or not re.fullmatch(r'[+-]?\d{1,7}(?:\.\d{1,4})?',t) or float(l.get('confidence') or 0)<.965:continue
        x,y,X,Y=map(round,b);h=min(X-x,Y-y);pd=max(2,round(.12*h))
        if not 10<h<90:continue
        Q=A[max(0,y-pd):min(H,Y+pd),max(0,x-pd):min(W,X+pd)]
        for rot in ((0,) if X-x>=Y-y else (0,1,3)):
            M=np.rot90(Q,rot);g=sorted([(z,c) for z,c in comps(M) if c.sum()>2 and z[0]>0 and z[1]>0 and z[2]<M.shape[1] and z[3]<M.shape[0]],key=lambda q:q[0][0])
            if len(g)!=len(t):continue
            hh=np.median([c.shape[0] for (z,c),k in zip(g,t) if k.isdigit()])
            if hh<9 or any(not .75*hh<c.shape[0]<1.25*hh or not .08<c.shape[1]/c.shape[0]<.90 for (z,c),k in zip(g,t) if k.isdigit()):continue
            if any(c.shape[0]>.30*hh or z[3]<max(a[3] for a,g0 in g)-.23*hh for (z,c),k in zip(g,t) if k=='.'):continue
            if len(t)==1 and rot!=0:continue
            for (z,c),k in zip(g,t):
                if k.isdigit():bank.setdefault(k,[]).append((canon(c),c.shape,holes(c),b))
    if len(bank)<5:return out
    def digit(c,b):
        # An elongated isolated oval is a zero, independently of template
        # scores (the same OCR zero often has a different stroke width).
        cc=ndi.binary_closing(np.pad(c,1),structure=np.ones((3,3),bool))[1:-1,1:-1]|c
        vs=comps(ndi.binary_fill_holes(cc)&~cc)
        if len(vs)==1 and vs[0][0][1]<.26*c.shape[0] and vs[0][0][3]>.73*c.shape[0] and .19<c.shape[1]/c.shape[0]<.62:return '0'
        C=canon(c);ss=[]
        for k,examples in bank.items():
            scores=[]
            for R,shape,ho,bb in examples:
                if ov(b,bb)>.10 or ho!=holes(c) or not .55<(c.shape[1]/c.shape[0])/(shape[1]/shape[0])<1.8:continue
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        T=np.roll(R,(dy,dx),(0,1));scores.append(.55*min((C&ndi.binary_dilation(T)).sum()/max(1,C.sum()),(T&ndi.binary_dilation(C)).sum()/max(1,T.sum()))+.45*(C&T).sum()/max(1,(C|T).sum()))
            if scores:ss.append((max(scores),k))
        ss.sort(reverse=True)
        if len(ss)>1 and ss[0][0]>.72 and ss[0][0]-ss[1][0]>.076:return ss[0][1]
        return None
    for marker in unresolved[:24]:
        b=marker['bbox_px'];d=b[3]-b[1];no=str(marker['number']);cx,cy=ctr(b)
        if not 24<d<105:continue
        # Avoid attaching the dimension of another already-linked marker.
        def nearest(box):
            return min([m for m in markers if m.get('bbox_px')],key=lambda m:gap(m['bbox_px'],box)) is marker
        x0=max(0,round(cx-2.3*d));x1=min(W,round(cx+2.3*d));y0=max(0,round(cy-2.3*d));y1=min(H,round(cy+2.3*d))
        Q=A[y0:y1,x0:x1];gs=comps(Q)
        def at(z):return [z[0]+x0,z[1]+y0,z[2]+x0,z[3]+y0]
        tall=[(z,c) for z,c in gs if .35*d<c.shape[0]<.65*d and .11<c.shape[1]/c.shape[0]<.82 and z[1]>0 and z[3]<Q.shape[0]]
        degree=[(z,c) for z,c in gs if .10*d<c.shape[0]<.25*d and .68<c.shape[1]/c.shape[0]<1.43 and holes(ndi.binary_closing(np.pad(c,1),structure=np.ones((3,3),bool))[1:-1,1:-1]|c)==1]
        candidates=[]
        for a,c in tall:
            hh=c.shape[0]
            for z,g in tall:
                if not .05*hh<z[0]-a[2]<.60*hh or abs(z[3]-a[3])>.13*hh or not .87*hh<g.shape[0]<1.13*hh:continue
                for k,j in degree:
                    if not -.05*hh<k[0]-z[2]<.28*hh or not -.38*hh<k[1]-z[1]<.15*hh:continue
                    box=at((a[0],min(a[1],z[1],k[1]),k[2],max(a[3],z[3],k[3])))
                    if gap(box,b)>.60*d or ov(box,b)>.05 or existing(box) or not nearest(box):continue
                    # An actual wedge terminating an angular leader is
                    # thicker than a text stroke and lies near the degree
                    # label, but outside the text itself.
                    ink=Q.copy();u,v,U,V=map(round,(a[0],min(a[1],z[1],k[1]),k[2],max(a[3],z[3],k[3])));ink[max(0,v-2):V+2,max(0,u-2):U+2]=False
                    X0=max(0,round(u-3*hh));X1=min(Q.shape[1],round(U+3*hh));Y0=max(0,round(v-2.2*hh));Y1=min(Q.shape[0],round(V+2.2*hh));local=ink[Y0:Y1,X0:X1]
                    if not local.size or ndi.distance_transform_edt(local).max()<max(2,.082*hh):continue
                    a0=digit(c,box);a1=digit(g,box)
                    if a0 is None or a1 is None or a0=='0' or not 0<int(a0+a1)<100:continue
                    # Exclude a third digit or attached deviation.
                    if any(t!=a and t!=z and abs(t[3]-a[3])<.20*hh and a[0]-.65*hh<t[0]<k[2]+.5*hh for t,gg in tall):continue
                    candidates.append((a0+a1,box))
        unique=[]
        for z in candidates:
            if not any(q[0]==z[0] and ov(q[1],z[1])>.75 for q in unique):unique.append(z)
        if len(unique)==1:
            val,box=unique[0];emit(box,'角度',val,val+'°','未关联原编号、独立上标角度圆环、同页数字字形与附近确实存在的箭头',no=no)
            continue
        # For a partially read horizontal asymmetric stack, independently
        # confirm the nominal and both physical tolerance rows.
        for l in lines:
            z=l.get('bbox_px');t=re.sub(r'\s+','',str(l.get('text','')))
            mm=re.fullmatch(r'(\d+\.\d+)\+.*',t)
            if not z or not mm or float(l.get('confidence') or 0)<.78 or gap(b,z)>.40*d or not nearest(z) or existing(z):continue
            hh=.49*d
            xx0=max(0,round(z[0]-.28*hh));xx1=min(W,round(z[2]+.4*hh));yy0=max(0,round(z[1]-.22*hh));yy1=min(H,round(z[3]+.22*hh))
            M=A[yy0:yy1,xx0:xx1];gg=sorted([(v,g) for v,g in comps(M) if v[0]>0 and v[1]>0 and v[2]<M.shape[1] and v[3]<M.shape[0] and g.sum()>2],key=lambda q:q[0][0])
            digits=[(v,g) for v,g in gg if .76*hh<g.shape[0]<1.20*hh and .12<g.shape[1]/g.shape[0]<.8]
            if len(digits)!=len(mm[1].replace('.','')):continue
            vals=[digit(g,z) for v,g in digits]
            if None in vals or ''.join(vals)!=mm[1].replace('.',''):continue
            if max(v[3] for v,g in digits)-min(v[3] for v,g in digits)>.14*hh:continue
            base=max(v[3] for v,g in digits)
            dotidx=mm[1].index('.');a=digits[dotidx-1][0];aa=digits[dotidx][0]
            if not any(a[2]<v[0]<v[2]<aa[0] and .035*hh<g.shape[0]<.24*hh and abs(v[3]-base)<.15*hh for v,g in gg):continue
            end=digits[-1][0][2]
            ss=[(v,g) for v,g in gg if v[0]>end and .38*hh<g.shape[0]<.70*hh and .08<g.shape[1]/g.shape[0]<1.1]
            plus=[(v,g) for v,g in gg if end<v[0]<end+.45*hh and .28*hh<g.shape[0]<.55*hh and .4<g.shape[1]/g.shape[0]<1.2 and g[g.shape[0]//2].mean()>.65 and g[:,g.shape[1]//2].mean()>.65]
            if len(plus)!=1:continue
            sign=plus[0][0];up=[(v,g) for v,g in ss if v[0]>sign[2] and abs(v[1]-sign[1])<.23*hh];lo=[(v,g) for v,g in ss if v[1]>sign[1]+.50*hh and v[0]>sign[2]]
            if len(up)!=2 or len(lo)!=1:continue
            uu=[digit(g,z) for v,g in up];ll=digit(lo[0][1],z)
            if None in uu or ll is None or ll!='0':continue
            if not any(up[0][0][2]<v[0]<v[2]<up[1][0][0] and .035*hh<g.shape[0]<.21*hh and abs(v[3]-up[0][0][3])<.15*hh for v,g in gg):continue
            # Verify closely spaced two vertical extension strokes and
            # a common dimension line immediately beneath the label.
            gx=max(0,round(z[0]-3*hh));gy=max(0,round(z[3]-.4*hh));gX=min(W,round(z[2]+.6*hh));gY=min(H,round(z[3]+3*hh));G=A[gy:gY,gx:gX]
            if not G.size:continue
            vline=ndi.binary_opening(G,structure=np.ones((max(6,round(1.6*hh)),1),bool));hline=ndi.binary_opening(G,structure=np.ones((1,max(6,round(2*hh))),bool))
            if len(comps(vline))<2 or not len(comps(hline)):continue
            upper='+'+uu[0]+'.'+uu[1]
            emit(z,'宽度',mm[1],mm[1]+upper+'/0','OCR名义值与实际字形一致，上下偏差分层解码，且具有独立双界线及尺寸线',no=no,up=upper,lo='0')
            break
        if any(str(r.get('source_number'))==no for r in rows):continue
        # Search slanted R + decimal glyphs around a missing marker; require
        # a real R bowl and legs, an oval zero, dot, independent digit and
        # a continuous leader directly below the whole string.
        hits=[]
        angles=list(range(-165,181,5));seen=set(angles)
        for angle in angles:
            if abs(angle)%90<15 or abs(angle)%90>75:continue
            M=ndi.rotate(Q.astype('uint8'),angle,order=0)>0
            co,si=math.cos(math.radians(angle)),math.sin(math.radians(angle))
            def inv(u,v):
                xx=u-(M.shape[1]-1)/2;yy=v-(M.shape[0]-1)/2
                return (co*xx-si*yy+(Q.shape[1]-1)/2+x0,si*xx+co*yy+(Q.shape[0]-1)/2+y0)
            def bbox(z):
                pp=[inv(xx,yy) for xx in (z[0],z[2]) for yy in (z[1],z[3])]
                return [min(q[0] for q in pp),min(q[1] for q in pp),max(q[0] for q in pp),max(q[1] for q in pp)]
            chars=comps(M);tall=[(z,c) for z,c in chars if .38*d<c.shape[0]<.65*d and .18<c.shape[1]/c.shape[0]<.85]
            def void(c):
                C=ndi.binary_closing(np.pad(c,1),structure=np.ones((3,3),bool))[1:-1,1:-1]|c
                return [(z,g) for z,g in comps(ndi.binary_fill_holes(C)&~C) if g.sum()>2]
            for a,c in tall:
                hh=c.shape[0];vs=void(c)
                if len(vs)!=1 or vs[0][0][3]>.65*hh:continue
                bot=c[-max(2,round(.17*hh)):].any(0)
                if not bot[:max(1,len(bot)//3)].any() or not bot[2*len(bot)//3:].any() or bot[len(bot)//2]:continue
                for z,g in tall:
                    if not .04*hh<z[0]-a[2]<.55*hh or abs(z[3]-a[3])>.14*hh or not .84*hh<g.shape[0]<1.16*hh:continue
                    vv=void(g)
                    if len(vv)!=1 or vv[0][0][1]>.25*hh or vv[0][0][3]<.73*hh:continue
                    for e,k in tall:
                        if not .34*hh<e[0]-z[2]<1.18*hh or abs(e[3]-z[3])>.16*hh or not .84*hh<k.shape[0]<1.18*hh:continue
                        if len([v for v,j in chars if z[2]<v[0]<v[2]<e[0] and .035*hh<j.shape[0]<.25*hh and .03*hh<j.shape[1]<.25*hh and abs(v[3]-z[3])<.14*hh])!=1:continue
                        u,U=a[0],e[2];v,V=min(a[1],z[1],e[1]),max(a[3],z[3],e[3]);box=bbox((u,v,U,V))
                        if gap(box,b)>.60*d or ov(box,b)>.06 or existing(box) or not nearest(box):continue
                        band=M[V+1:min(M.shape[0],round(V+.46*hh)),u:U]
                        if not band.size or ndi.binary_dilation(band,structure=np.ones((3,1),bool)).sum(1).max()<.86*(U-u):continue
                        # Do not truncate a printed MAX/suffix/tolerance.
                        if any(U+.08*hh<q[0]<U+2.6*hh and abs(q[3]-V)<.22*hh and .35*hh<f.shape[0]<1.25*hh for q,f in chars):continue
                        val=digit(k,box)
                        if val is not None:
                            hits.append((val,box,angle))
                            if angle%5==0:
                                for nxt in range(angle-2,angle+3):
                                    if nxt not in seen:angles.append(nxt);seen.add(nxt)
        group=[]
        for val,box,ang in hits:
            if not any(val==q[0] and ov(box,q[1])>.75 for q in group):group.append((val,box,ang))
        if len(group)==1 and len({q[2] for q in hits})>=2:
            val,box,_=group[0];emit(box,'半径','0.'+val,'R0.'+val,'实际半径字形与小数点、局部多角度引线证据、独立数字模板',no=no)
    return out

def raster_local_stacked_detail_finish(data,lines,source,page=1,*,image=None,markers=()):
    """Recover isolated rotated detail dimensions; no document or answer lookup.
    Scope is bounded by printed detail scale labels and fragmented quantity OCR.
    """
    import copy, math, re
    from scipy import ndimage as ndi
    from PIL import Image
    if image is None:return []
    W,H=image.size;rows=data.get('items',[]);out=[]
    def ctr(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    def gap(a,b):return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))
    def ov(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
    def present(b):return any(r.get('bbox_px') and ov(b,r['bbox_px'])>.42 for r in rows)
    def txt(l):return re.sub(r'\s+','',str(l.get('text',''))).replace('×','x')
    heads=[l for l in lines if l.get('bbox_px') and re.fullmatch(r'[A-Z]\(\d+:\d+\)',txt(l)) and float(l.get('confidence') or 0)>.90]
    # A fragmented count alone is not a dimension: corroborate a nearby
    # independent, signed tolerance fragment and a scaled local view.
    frags=[l for l in lines if l.get('bbox_px') and re.fullmatch(r'[2-9]x',txt(l)) and float(l.get('confidence') or 0)>.70 and not present(l['bbox_px']) and any(0<ctr(l['bbox_px'])[1]-ctr(q['bbox_px'])[1]<.25*H and abs(ctr(l['bbox_px'])[0]-ctr(q['bbox_px'])[0])<.17*W for q in heads)]
    frags=[l for l in frags if any(q.get('bbox_px') and re.fullmatch(r'[+-]\d+\.\d+',txt(q)) and float(q.get('confidence') or 0)>.88 and gap(l['bbox_px'],q['bbox_px'])<4*min(l['bbox_px'][2]-l['bbox_px'][0],l['bbox_px'][3]-l['bbox_px'][1]) for q in lines)]
    if not frags:return []
    # Use the existing page bitmap; the entire page is not re-OCR'd.
    # The connected-glyph work operates only on bounded local patches.
    A=_rgb_max(image)<165
    def comps(M):
        L,n=ndi.label(M,np.ones((3,3),bool))
        return [((s[1].start,s[0].start,s[1].stop,s[0].stop),L[s]==i) for i,s in enumerate(ndi.find_objects(L),1) if s is not None]
    def voids(c):
        # Allow one pixel of joining at rotated outline gaps without
        # interpreting neighboring independent glyphs as a single hole.
        q=ndi.binary_closing(np.pad(c,1),structure=np.ones((3,3),bool))[1:-1,1:-1]|c
        return [(z,g) for z,g in comps(ndi.binary_fill_holes(q)&~q) if g.sum()>=max(3,c.size*.025)]
    def shape(c):
        """Conservative stroke-topology decoder for common engineering digits.
        Unclear characters remain unread; no inference from expected values."""
        h,w=c.shape
        if h<10 or w<3:return None
        vv=voids(c);C=np.asarray(Image.fromarray(c.astype('uint8')*255).resize((16,28),Image.Resampling.NEAREST))>0
        # two independently closed, vertically separate bowls
        if len(vv)==2:
            vv=sorted(vv,key=lambda x:x[0][1])
            if vv[0][0][3]<.53*h and vv[1][0][1]>.32*h:return '8'
        if len(vv)==1:
            z,v=vv[0]
            if z[1]<.28*h and z[3]>.72*h and v.shape[0]>.46*h:return '0'
            # Four: strong horizontal crossbar and a single near-right
            # vertical stroke continuing below the crossbar.
            bars=C[15:23].sum(1);k=int(np.argmax(bars))+15
            below=C[k+2:]
            if 12<=k<=22 and bars.max()>=11 and below.size and below[:,9:].sum()>.76*below.sum() and below.any(0).sum()<10 and z[1]>.28*h and z[3]<.82*h:return '4'
            # Six: bottom bowl with upper stem predominantly left.
            if z[1]>.32*h and z[3]>.72*h and C[6:11,:8].sum()>2*C[6:11,8:].sum():return '6'
            # Nine: upper bowl with right continuation.
            if z[1]<.22*h and z[3]<.67*h and C[17:22,8:].sum()>2*C[17:22,:8].sum():return '9'
        # Narrow straight glyph with one vertical stem; distinguish
        # from a separator by height and upper hook.
        if w/h<.37 and not vv and C[7:,:].sum() and C[7:,3:].sum()>.75*C[7:].sum() and np.max(C[8:].sum(0))>=14 and C[8:].any(1).mean()>.90 and C[:7].sum()>=9:return '1'
        # Two: upper right, lower left and horizontal foot. This must
        # have actual continuous ink in the bottom third, unlike 7/1.
        if not vv and .25<w/h<.72 and C[5:11,8:].sum()>1.75*C[5:11,:8].sum() and C[15:23,:8].sum()>1.75*C[15:23,8:].sum() and C[23:].sum(1).max()>=10 and C[0:7].sum(1).max()>=6:return '2'
        return None
    def canon(c):return np.asarray(Image.fromarray(c.astype('uint8')*255).resize((20,36),Image.Resampling.NEAREST))>0
    def similarity(a,b):
        C,R=canon(a),canon(b)
        vals=[]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                T=np.roll(R,(dy,dx),(0,1));vals.append(.65*min((C&ndi.binary_dilation(T)).sum()/max(1,C.sum()),(T&ndi.binary_dilation(C)).sum()/max(1,T.sum()))+.35*(C&T).sum()/max(1,(C|T).sum()))
        return max(vals)
    def small_digit(c,known):
        k=shape(c)
        hh,ww=c.shape
        # Small printed ovals can be solid after downsampling. Check
        # independent left/right envelopes, not just closed-hole count.
        if k is None and .28<ww/hh<.63 and c.any(1).all():
            L=np.argmax(c,axis=1)/ww;R=(ww-1-np.argmax(c[:,::-1],axis=1))/ww
            widths=R-L;centers=(R+L)/2;q=max(2,hh//4)
            if np.std(centers)<.105 and .28<centers.mean()<.67 and widths[q:-q].mean()>.55 and widths[q:-q].mean()>max(widths[:q].mean(),widths[-q:].mean())+.13:
                if any(v=='0' and similarity(c,g)>.61 for v,g in known):return '0'
        if k is not None and any(k==v and similarity(c,g)>.62 for v,g in known):return k
        sc=sorted([(similarity(c,g),v) for v,g in known if .48<(c.shape[1]/c.shape[0])/(g.shape[1]/g.shape[0])<1.95],reverse=True)
        if sc and sc[0][0]>.70 and (len(sc)==1 or sc[0][0]-next((t[0] for t in sc[1:] if t[1]!=sc[0][1]),0)>.10):
            if k is None or k==sc[0][1]:return sc[0][1]
        if k=='1':return k
        return None
    def bboxfn(Q,M,x0,y0,ang):
        co,si=math.cos(math.radians(ang)),math.sin(math.radians(ang))
        def bbox(z):
            pp=[]
            for u in (z[0],z[2]):
                for v in (z[1],z[3]):
                    x=u-(M.shape[1]-1)/2;y=v-(M.shape[0]-1)/2
                    pp.append((co*x-si*y+(Q.shape[1]-1)/2+x0,si*x+co*y+(Q.shape[0]-1)/2+y0))
            return [min(q[0] for q in pp),min(q[1] for q in pp),max(q[0] for q in pp),max(q[1] for q in pp)]
        return bbox
    def add(box,typ,val,*,qty=1,up=None,lo=None,basic=False,head=None):
        if present(box):return
        raw=(str(qty)+'x ' if qty>1 else '')+val+((up+'/'+lo) if up and lo else '')
        prefix=(txt(head).split('(')[0]+'局部放大图中') if head else '局部放大图中'
        desc=prefix+(f'{qty}处相邻轮廓之间的距离均为{val} mm，上偏差为{up} mm，下偏差为{lo} mm。' if not basic else f'所指轮廓的理论正确宽度为{val} mm。')
        reason='实际旋转字符、数量、上下偏差及独立尺寸引线互证' if not basic else '闭合基本尺寸框、真实双箭头及独立数字形态互证'
        p=dict(type=typ,value=val,display_value=raw,quantity=qty,unit='mm',reference=False,basic=basic,upper_deviation=up,lower_deviation=lo,upper_limit=None,lower_limit=None,limit_mode=None,fit=None,datums=[],modifiers=[],context='dimension',description=desc,status='review',raw_text=raw,normalized_text=raw)
        rid=f'SD-{round(box[0])}-{round(box[1])}';rows.append(dict(id=rid,source_number=None,number=None,display_number=None,number_kind=None,suggested_new_number=None,draw_new=False,review_suggestion=None,preview_warnings=[reason],inspection_role='candidate',status='review',inspection_confirmed=False,needs_human_review=True,review_state='未复核',preview_rule_status='review',errors=[],reasons=[reason],parsed=p,original_parsed=copy.deepcopy(p),description=desc,bbox_px=list(map(float,box)),bbox_scope='whole_annotation',raw_texts=[raw],evidence={'stacked_detail_finish':{'rule':reason}}));out.append([rid,reason])
    # Search one or two neighborhoods from a fragmented quantity and its
    # nearby repeated radius annotations. Radius text itself is excluded.
    h0=float(np.median([min(l['bbox_px'][2]-l['bbox_px'][0],l['bbox_px'][3]-l['bbox_px'][1]) for l in frags]))*.76
    if not 12<h0<85:return []
    seeds=frags+[l for l in lines if l.get('bbox_px') and re.fullmatch(r'[2-9]xR\d+(?:\.\d+)?',txt(l)) and float(l.get('confidence') or 0)>.82 and any(gap(l['bbox_px'],z['bbox_px'])<20*h0 for z in frags)]
    # Avoid rotating the same detail neighborhood from overlapping
    # seed crops; retain separated candidates (e.g. the opposite wall).
    distinct_seeds=[]
    for seed in seeds:
        if any(np.linalg.norm(ctr(seed['bbox_px'])-ctr(q['bbox_px']))<5.8*h0 for q in distinct_seeds):continue
        distinct_seeds.append(seed)
    allhits=[]
    for seed in distinct_seeds[:5]:
        c=ctr(seed['bbox_px']);r=round(7*h0);x0=max(0,round(c[0]-r));x1=min(W,round(c[0]+r));y0=max(0,round(c[1]-r));y1=min(H,round(c[1]+r));Q=A[y0:y1,x0:x1]
        if not Q.size:continue
        angles=list(range(0,360,5));seen=set(angles)
        for ang in angles:
            M=ndi.rotate(Q.astype('uint8'),ang,order=0)>0;bbox=bboxfn(Q,M,x0,y0,ang)
            gs=[(z,g) for z,g in comps(M) if g.sum()>2]
            tall=[(z,g) for z,g in gs if .63*h0<g.shape[0]<1.40*h0 and .14<g.shape[1]/g.shape[0]<.85]
            for a,c0 in tall:
                h=c0.shape[0];base=a[3]
                n0=shape(c0)
                if n0 is None or int(n0)<2:continue
                # A multiplication cross between quantity and nominal.
                for z,g in tall:
                    if not 1.0*h<z[0]-a[2]<2.8*h or abs(z[3]-base)>.21*h or not .85*h<g.shape[0]<1.19*h:continue
                    xx=[(v,j) for v,j in gs if a[2]<v[0]<v[2]<z[0] and .52*h<j.shape[0]<.83*h and abs(v[3]-base)<.20*h and .20<j.shape[1]/j.shape[0]<.9 and not voids(j)]
                    if len(xx)!=1:continue
                    j=xx[0][1];yy,xxx=np.where(j);u=xxx/max(1,j.shape[1]-1);v=yy/max(1,j.shape[0]-1)
                    if (np.minimum(abs(u-v),abs(u+v-1))<.33).mean()<.80:continue
                    n1=shape(g)
                    if n1 is None:continue
                    for e,k in tall:
                        if not .40*h<e[0]-z[2]<1.26*h or abs(e[3]-base)>.18*h or not .84*h<k.shape[0]<1.20*h:continue
                        if len([v for v,j in gs if z[2]<v[0]<v[2]<e[0] and .035*h<j.shape[0]<.23*h and .035*h<j.shape[1]<.23*h and abs(v[3]-base)<.18*h])!=1:continue
                        n2=shape(k)
                        if n2 is None:continue
                        # A real upper +, lower -, and two vertically
                        # arranged decimal tolerances at the nominal right.
                        small=[(v,j) for v,j in gs if e[2]<v[0]<e[2]+1.9*h and .42*h<j.shape[0]<.75*h and .12<j.shape[1]/j.shape[0]<.85]
                        signs=[(v,j) for v,j in gs if e[2]<v[0]<e[2]+.49*h and .25*h<j.shape[0]<.52*h and j[j.shape[0]//2].mean()>.54 and j[:,j.shape[1]//2].mean()>.54]
                        if len(signs)!=1:continue
                        sign=signs[0][0]
                        # Lower row is aligned with the upper, not selected
                        # by requiring a particular sign/value.
                        hi=sorted([(v,j) for v,j in small if v[0]>=sign[2]-1 and abs(v[1]-sign[1])<.28*h],key=lambda q:q[0][0])
                        lo=sorted([(v,j) for v,j in small if v[0]>=sign[2]-1 and v[1]>sign[1]+.43*h and v[3]<base+.40*h],key=lambda q:q[0][0])
                        if len(hi)!=2 or len(lo)!=2:continue
                        minus=[v for v,j in gs if e[2]<v[0]<sign[2]+.18*h and abs((v[1]+v[3])/2-(lo[0][0][1]+lo[0][0][3])/2)<.23*h and .07*h<j.shape[1]<.32*h and j.shape[0]<.17*h]
                        if len(minus)!=1:continue
                        known=[(n0,c0),(n1,g),(n2,k)]
                        def read_row(g):
                            (v,c),(z,j)=g
                            if len([p for p,f in gs if v[2]<p[0]<p[2]<z[0] and .03*h<f.shape[0]<.20*h and abs(p[3]-v[3])<.19*h])!=1:return None
                            a0=small_digit(c,known);a1=small_digit(j,known)
                            return a0+'.'+a1 if a0 is not None and a1 is not None else None
                        up,lo0=read_row(hi),read_row(lo)
                        if up is None or lo0 is None:continue
                        U=max(hi[-1][0][2],lo[-1][0][2]);V=max(e[3],lo[-1][0][3]);vv=min(a[1],hi[0][0][1]);box=bbox((a[0],vv,U,V))
                        if present(box):continue
                        band=M[V+1:min(M.shape[0],round(V+.48*h)),a[0]:U]
                        if not band.size or ndi.binary_dilation(band,structure=np.ones((5,1),bool)).sum(1).max()<.82*(U-a[0]):continue
                        allhits.append((n0,n1+'.'+n2,'+'+up,'-'+lo0,box,ang))
                        # Local angle refinement to confirm the same glyphs.
                        for a0 in range(ang-3,ang+4):
                            if a0%360 not in seen:angles.append(a0%360);seen.add(a0%360)
    distinct=[]
    for z in allhits:
        if not any(z[:4]==q[:4] and ov(z[4],q[4])>.65 for q in distinct):distinct.append(z)
    for n,val,up,lo,box,ang in distinct:
        if len({q[5] for q in allhits if q[:4]==(n,val,up,lo) and ov(q[4],box)>.65})<2:continue
        if any(q[:4]!=(n,val,up,lo) and ov(q[4],box)>.4 for q in distinct):continue
        # A scale heading must precede, not follow, its annotation;
        # a nearby heading from the next detail is not its owner.
        possible=[q for q in heads if 0<ctr(box)[1]-ctr(q['bbox_px'])[1]<.32*H and abs(ctr(box)[0]-ctr(q['bbox_px'])[0])<.19*W]
        head=min(possible,key=lambda q:math.hypot(*(ctr(box)-ctr(q['bbox_px'])))) if possible else None
        add(box,'距离',val,qty=int(n),up=up,lo=lo,head=head)
    # Closed rotated numeral boxes in other scaled views, only in views
    # containing several existing independently recognized basic dimensions.
    br=[r for r in rows if r.get('bbox_px') and r.get('parsed',{}).get('basic')]
    for hd in heads[:6]:
        hc=ctr(hd['bbox_px']);near=[r for r in br if 0<ctr(r['bbox_px'])[1]-hc[1]<.34*H and abs(ctr(r['bbox_px'])[0]-hc[0])<.13*W]
        if len(near)<3:continue
        x0=max(0,round(hc[0]-.14*W));x1=min(W,round(hc[0]+.14*W));y0=max(0,round(hc[1]+.06*H));y1=min(H,round(hc[1]+.31*H));Q=A[y0:y1,x0:x1]
        for (u,v,U,V),c in comps(Q):
            bb=[u+x0,v+y0,U+x0,V+y0]
            if present(bb) or not 1.1*h0<min(U-u,V-v)<3.3*h0 or not 1.6*h0<max(U-u,V-v)<4.5*h0:continue
            if not .40<(ndi.binary_fill_holes(c)&~c).sum()/c.size<.93:continue
            # Frame orientation determined cheaply by its own component,
            # then inspect the whole surrounding dimension line at that angle.
            wanted=[]
            for angle in range(0,180,2):
                F=ndi.rotate(c.astype('uint8'),angle,order=0)>0;ys,xs=np.where(F)
                if not len(xs):continue
                G=F[min(ys):max(ys)+1,min(xs):max(xs)+1];h,w=G.shape;pad=max(2,round(.07*h))
                if not 1.35<w/h<2.7:continue
                if min(G[:pad].any(0).mean(),G[-pad:].any(0).mean(),G[:,:pad].any(1).mean(),G[:,-pad:].any(1).mean())>.86:wanted.extend([angle,angle+180])
            if not wanted:continue
            cx,cy=ctr(bb);r=round(5.8*h0);xx0=max(0,round(cx-r));xx1=min(W,round(cx+r));yy0=max(0,round(cy-r));yy1=min(H,round(cy+r));local=A[yy0:yy1,xx0:xx1];hyp=[]
            angles=sorted(set(a+d for a in wanted for d in (-1,0,1)))
            for angle in angles:
                M=ndi.rotate(local.astype('uint8'),angle,order=0)>0;bbox=bboxfn(local,M,xx0,yy0,angle);gs=comps(M)
                for (a,b,C,D),g in gs:
                    if ov(bbox((a,b,C,D)),bb)<.70 or not 1.35<(C-a)/(D-b)<2.7 or not 1.18*h0<D-b<2.2*h0:continue
                    w=C-a;h=D-b;pad=max(2,round(.07*h))
                    if min(g[:pad].any(0).mean(),g[-pad:].any(0).mean(),g[:,:pad].any(1).mean(),g[:,-pad:].any(1).mean())<.85:continue
                    ins=sorted([(z,j) for z,j in gs if a<z[0]<z[2]<C and b<z[1]<z[3]<D and .43*h<j.shape[0]<.75*h and .10<j.shape[1]/j.shape[0]<.85],key=lambda q:q[0][0])
                    if len(ins)!=2:continue
                    (z,j),(e,k)=ins
                    if abs(z[3]-e[3])>.13*h or len([p0 for p0,f in gs if z[2]<p0[0]<p0[2]<e[0] and .025*h<f.shape[0]<.16*h and abs(p0[3]-z[3])<.13*h])!=1:continue
                    horizontal=ndi.binary_opening(ndi.binary_dilation(M,structure=np.ones((5,1),bool)),structure=np.ones((1,max(8,round(2.3*w))),bool));good=False
                    for (l,t,R,B),g0 in comps(horizontal):
                        if not D-.04*h<t<D+.35*h or R-l<2.3*w or not l<a<C<R:continue
                        yy=round((t+B-1)/2);rad=max(3,round(.18*h));s0=M[max(0,yy-rad):yy+rad+1,l:min(R,l+round(.72*h))].sum(0);s1=M[max(0,yy-rad):yy+rad+1,max(l,R-round(.72*h)):R].sum(0)
                        if not len(s0) or not len(s1) or min(s0.max(),s1.max())<.095*h:continue
                        good=True;break
                    if not good:continue
                    d1,d2=shape(j),shape(k)
                    if d1 is not None and d2 is not None:hyp.append((d1+'.'+d2,angle))
            if len({q[1] for q in hyp})>=2 and len({q[0] for q in hyp})==1:add(bb,'宽度',hyp[0][0],basic=True,head=hd)
    return out

def reference_stroke_readback(source,page,image_size,box):
    """Decode a complete parenthesized integer from nearby native strokes.
    Both bracket contours and every digit must have independent shape proof.
    """
    from pathlib import Path
    if not source or Path(source).suffix.lower()!='.pdf':return None
    import fitz
    import numpy as np
    va=_section_vector_axis()
    with fitz.open(str(source)) as doc:
        pg=doc[page-1]
        if pg.rotation:return None
        scale=np.array(image_size)/[pg.rect.width,pg.rect.height]
        if abs(scale[0]/scale[1]-1)>.02:return None
        b=np.asarray(box)/np.tile(scale,2);x,y,X,Y=b;h=min(X-x,Y-y)
        if h<.8:return None
        rr=va.extract(pg,[x-.2*h,y-.2*h,X+.2*h,Y+.2*h])
    if not 6<=len(rr)<=350:return None
    answers=[]
    transforms=(np.eye(2),-np.eye(2)) if X-x>=Y-y else (np.array([[0,1],[-1,0]]),np.array([[0,-1],[1,0]]))
    # OCR box may be near-square because of spurious neighboring strokes.
    if .65<(X-x)/(Y-y)<1.55:
        transforms=(np.eye(2),-np.eye(2),np.array([[0,1],[-1,0]]),np.array([[0,-1],[1,0]]))
    for M in transforms:
        a=(rr.reshape(-1,2,2)@M).reshape(-1,4)
        gs=[(va.bounds(g),np.asarray(g)) for g in va.comps(a,tol=.025)]
        def bracket(q,g):
            l,t,r,B=q;H=B-t;w=r-l
            if len(g)!=2 or not .22*h<H<1.45*h or not .04*H<w<.24*H:return 0
            pts=g.reshape(-1,2);top=pts[pts[:,1]<t+.15*H];bottom=pts[pts[:,1]>B-.15*H];mid=pts[abs(pts[:,1]-(t+B)/2)<.15*H]
            if not len(top) or not len(bottom) or len(mid)!=2:return 0
            if abs(top[:,0].mean()-bottom[:,0].mean())>.15*w:return 0
            delta=(top[:,0].mean()+bottom[:,0].mean())/2-mid[:,0].mean()
            return 1 if delta>.65*w else -1 if delta<-.65*w else 0
        brackets=[(q,bracket(q,g)) for q,g in gs]
        for L,ls in brackets:
            if ls!=1:continue
            H=L[3]-L[1]
            for R,rs in brackets:
                if rs!=-1 or not .65*H<R[0]-L[2]<5*H or max(abs(R[1]-L[1]),abs(R[3]-L[3]))>.09*H:continue
                interior=sorted([(q,g) for q,g in gs if L[2]<q[0] and q[2]<R[0] and abs((q[1]+q[3]-L[1]-L[3])/2)<.2*H],key=lambda z:z[0][0])
                digits=[];last=L
                for q,g in interior:
                    dh=q[3]-q[1]
                    if not .66*H<dh<.94*H or not .08*H<q[0]-last[2]<.65*H:break
                    read=va.glyph(g)
                    if not read or not read[0].isdigit() or read[1]>.028:break
                    digits.append(read[0]);last=q
                else:
                    if not 1<=len(digits)<=6 or not .08*H<R[0]-last[2]<.65*H:continue
                    corners=np.array([[L[0],L[1]],[L[0],R[3]],[R[2],L[1]],[R[2],R[3]]])@M.T
                    bb=np.r_[corners.min(0),corners.max(0)]*np.tile(scale,2)
                    intersection=np.maximum(0,np.minimum(bb[2:],box[2:])-np.maximum(bb[:2],box[:2])).prod()
                    if intersection<.86*np.prod(bb[2:]-bb[:2]):continue
                    answers.append(('('+''.join(digits)+')',bb.tolist()))
    if len(answers)==1:return answers[0]
    return None
