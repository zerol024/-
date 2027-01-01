# -*- coding: utf-8 -*-
"""Reuse exactly matching local OCR evidence; no reference answers or final results."""
import os,json,hashlib
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def enabled():
    return os.environ.get('CAD_REUSE_OCR','1').lower() not in ('0','false','no','off')

def load_previous(project, source, page, source_sha, image_sha, size, current_root):
    if not enabled():return None
    try:engine=version('rapidocr-onnxruntime')
    except PackageNotFoundError:return None
    project=Path(project);current_root=Path(current_root).resolve()
    code=sha(project/'ocr_engine.py')
    explicit=os.environ.get('CAD_OCR_REUSE_FROM')
    dirs=[Path(explicit)] if explicit else sorted((project/'batch_results').glob('*/batch_manifest.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:8]
    for entry in dirs:
        mf=entry if entry.is_file() else entry/'batch_manifest.json'
        try:
            m=read(mf)
            if m.get('mode') not in ('local','hybrid') or m.get('code_hashes',{}).get('ocr_engine.py')!=code:continue
            for job in m.get('results',[]):
                if job.get('status')!='preview_complete' or job.get('page')!=page:continue
                # Fast name rejection only; validation below is cryptographic.
                import re
                safe=lambda s:re.sub(r'[^\w.()-]+','_',str(s)).strip('._')
                if safe(job.get('source'))!=safe(Path(source).name):continue
                jid=str(job.get('job',''))
                if not re.fullmatch(r'[0-9a-f]{32}',jid):continue
                for sm in (mf.parent/'jobs'/jid/'pipeline').glob('*/summary.json'):
                    root=sm.parent.resolve()
                    if root==current_root:continue
                    old=read(sm)
                    if (old.get('status')!='preview_complete' or old.get('source_sha256')!=source_sha or old.get('image_sha256')!=image_sha or old.get('page')!=page or old.get('image_size_px')!=list(size)):continue
                    if not (root/'page.png').is_file() or sha(root/'page.png')!=image_sha:continue
                    files=list(root.glob('ocr/*/ocr_result.json'))
                    if len(files)!=1:continue
                    data=read(files[0])
                    if data.get('ocr_scope') or old.get('selection_ocr') or (root/'selection_ocr.json').is_file():continue
                    if (data.get('engine')!='rapidocr_onnxruntime' or str(data.get('engine_version'))!=engine or data.get('image_size_px')!=list(size) or data.get('min_score')!=.3 or data.get('review_score')!=.8 or data.get('line_count')!=len(data.get('lines',[])) or not data.get('pass_stats')):continue
                    # Preserve the original OCR observations byte-for-byte; this
                    # is evidence reuse, NOT final-result/reference reuse.
                    return data,{'kind':'verified_previous_ocr','source_run':str(root),'ocr_engine_sha256':code,'engine_version':engine,'previous_ocr_seconds':data.get('elapsed_seconds'), 'ocr_evidence_sha256':sha(files[0])}
        except (OSError,ValueError,TypeError,KeyError):continue
    return None
