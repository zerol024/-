# -*- coding: utf-8 -*-
"""CAD 纯本地批量测试、失败页重试、历史评测及压缩包生成。"""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import webbrowser
from datetime import datetime
from uuid import uuid4
import zipfile

ROOT = Path(__file__).resolve().parent
EXT = {'.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
OK = {'preview_complete', 'preview_partial'}
WEB_FILES = ('bubble.png', 'check.png', 'result.json', 'table.md', 'table.csv')
MODE_LABEL = {'local': '纯本地（OCR，历史）','hybrid':'本地OCR＋按需大模型辅助'}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def choose():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    w=tk.Tk(); w.withdraw(); w.attributes('-topmost',True)
    try:
        answer=messagebox.askyesnocancel('CAD 批量测试','选择方式：\n是：多选图纸（5张、10张或任意数量）\n否：选择整个文件夹\n取消：退出',parent=w)
        if answer is None: return []
        if answer:
            return [Path(x) for x in filedialog.askopenfilenames(parent=w,title='按 Ctrl 或 Shift 多选图纸',filetypes=[('CAD 图纸','*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp'),('全部文件','*.*')])]
        p=filedialog.askdirectory(parent=w,title='选择图纸所在文件夹')
        return [Path(p)] if p else []
    finally: w.destroy()

def collect(paths):
    seen={};
    for path in paths:
        p=Path(path).expanduser().resolve()
        if not p.exists(): raise ValueError('路径不存在：'+str(p))
        for f in (p.iterdir() if p.is_dir() else [p]):
            if f.is_file() and f.suffix.lower() in EXT:
                seen[str(f.resolve())]=f.resolve()
    def key(p): return (tuple((0,int(s)) if s.isdigit() else (1,s.casefold()) for s in re.split(r'(\d+)',p.name)),str(p))
    return sorted(seen.values(),key=key)

def interpreter(explicit):
    if explicit:
        p=Path(explicit).expanduser().resolve()
        if not p.is_file(): raise ValueError('OCR Python 不存在：'+str(p))
        return p
    env=Path(sys.executable).resolve()
    if env.parent.name.lower()=='task1_ocr' or env.parent.parent.name.lower()=='task1_ocr': return env
    # Same default as current web.py (C11.x integration).
    p=env.parent.parent/'task1_ocr'/'python.exe' if os.name=='nt' else env.parent.parent.parent/'task1_ocr'/'bin'/'python'
    if p.is_file(): return p
    return env

def preflight(exe):
    for name in ('pipeline.py','web.py','recover.py','batch_eval.py'):
        if not (ROOT/name).is_file(): raise ValueError('项目缺少 '+name+'，请将本脚本放在原项目根目录并先完成补丁安装。')
    # Run in the actual OCR interpreter; don't import a different project's recover.
    source="import sys, pathlib, cv2, numpy, rapidocr_onnxruntime, pymupdf, recover; print('Python:',sys.executable); print('OpenCV:',cv2.__version__); print('recover:',recover.__file__); print('VERSION:',getattr(recover,'VERSION','未知')); print('综合恢复代码:',recover._section_accuracy_finish().apply.__qualname__); assert pathlib.Path(recover.__file__).resolve()==pathlib.Path('recover.py').resolve()"
    out=subprocess.run([str(exe),'-c',source],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    print(out.stdout,flush=True)
    if out.returncode: raise ValueError('OCR 环境检查失败，未启动批量检测。请先解决上面的依赖或模块路径问题。')
    if 'C12.35' not in (ROOT/'pipeline.py').read_text(encoding='utf-8-sig') or 'VERSION: C12.35' not in out.stdout:
        raise ValueError('pipeline.py 与 recover.py 版本不一致，请确认正在运行本精简版。')
    return out.stdout.strip()

def choose_mode():
    print('\n请选择：\n  1. 本地OCR＋按需大模型辅助（授权局部图像传输）\n  2. 历史结果评测及重新打包\n  0. 退出', flush=True)
    while True:
        try: v=input('请输入 1、2 或 0：').strip()
        except (EOFError, KeyboardInterrupt): return None
        if v in ('1','2','0'):return {'1':'hybrid','2':'history','0':None}[v]
        print('请输入有效选项。',flush=True)

def choose_history():
    options=sorted((ROOT/'batch_results').glob('*/batch_manifest.json'), key=lambda p:p.parent.name,reverse=True)
    if not options:raise ValueError('未找到历史批次')
    for i,p in enumerate(options[:20],1):
        m=read(p); print(f'{i}. {p.parent.name} | {m.get("mode","未知")} | {len(m.get("results",[]))} 页')
    v=input('选择历史批次编号（0退出）：').strip()
    if v=='0':return None
    if not v.isdigit() or not 1<=int(v)<=min(len(options),20):raise ValueError('历史批次编号无效')
    return options[int(v)-1].parent

def one(source, folder, exe, reference, page_no=1, page_count=1):
    folder.mkdir(parents=True,exist_ok=False)
    rec={'version':'batch-1','requested_mode':'hybrid','scope':'whole','model':None,'input_name':source.name,'source_sha256':sha(source),'start_number':None,'include_reference':reference,'profile':None,'page':page_no,'page_count':page_count}
    write(folder/'request.json',rec)
    inp=folder/'input'; inp.mkdir(); safe=re.sub(r'[^\w.()-]+','_',source.name).strip('._') or ('drawing'+source.suffix)
    if Path(safe).suffix.lower()!=source.suffix.lower(): safe='drawing'+source.suffix
    dest=inp/safe; shutil.copyfile(source,dest)
    out=folder/'pipeline'
    cmd=[str(exe),str(ROOT/'pipeline.py'),str(dest),'--output',str(out),'--page',str(page_no),'--hybrid']
    cmd.append('--include-reference' if reference else '--no-include-reference')
    begin=time.perf_counter()
    with (folder/'run.log').open('wb') as log:
        rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8',CAD_AI_LEDGER=str(folder.parent.parent/'hybrid_budget.sqlite')),check=False).returncode
    paths=list(out.glob('*/summary.json'))
    if len(paths)!=1 or rc not in (0,2): raise RuntimeError(f'pipeline 未正常完成（退出码 {rc}），查看 run.log')
    m=read(paths[0]); runroot=paths[0].parent.resolve()
    if int(m.get('page',1))!=page_no: raise RuntimeError('实际输出页码不符')
    if m.get('status') not in OK or m.get('mode')!='hybrid': raise RuntimeError('实际运行状态或模式与请求不一致')
    final=Path(m['final_dir']).resolve()
    if not final.is_relative_to(runroot/'final') or not final.is_dir(): raise RuntimeError('最终结果路径不合法')
    for name in WEB_FILES: shutil.copyfile(final/name,folder/name)
    d=read(folder/'result.json')
    if int(m.get('page_count',0))!=page_count: raise RuntimeError('实际总页数与预检不同')
    if m.get('recover_version')!='C12.35' or (d.get('c1225_scope') or {}).get('version')!='C12.25' or (d.get('c1226_numbered') or {}).get('version')!='C12.26' or (d.get('c1227_vector') or {}).get('version')!='C12.27' or (d.get('c1228_finish') or {}).get('version')!='C12.28' or (d.get('c1229_numbered') or {}).get('version')!='C12.29' or (d.get('c1230_finish') or {}).get('version')!='C12.30' or (d.get('c1230_finish') or {}).get('error') or (d.get('c1231_axis') or {}).get('version')!='C12.31' or (d.get('c1231_axis') or {}).get('error') or (d.get('c1232_evidence') or {}).get('version')!='C12.32' or (d.get('c1232_evidence') or {}).get('error') or (d.get('c1233_angles') or {}).get('version')!='C12.33' or (d.get('c1233_angles') or {}).get('error') or (d.get('c1234_final') or {}).get('version')!='C12.34' or (d.get('c1234_final') or {}).get('error') or (d.get('c1235_accuracy') or {}).get('version')!='C12.35' or (d.get('c1235_accuracy') or {}).get('error'): raise RuntimeError('C12.27 矢量补充或累计校验未执行，不能计为通过')
    m.update(requested_mode='hybrid',scope='whole',job_id=folder.name,batch_source=source.name)
    write(folder/'summary.json',m)
    # The same response mapper as the live web service, without starting Flask.
    # If the web-side environment cannot import it, retain final CSV and flag the report.
    warnings=[]; result=None
    if (d.get('c1228_finish') or {}).get('fallback'):warnings.append('区域分类异常后使用保守恢复，本页需复核；原异常堆栈见运行日志。')
    try:
        import web
        result=web.response_data(d,m)
        if not isinstance(result,dict) or not isinstance(result.get('items'),list): raise ValueError('response_data 接口不兼容')
        write(folder/'web_view.json',result)
    except Exception as exc:
        warnings.append('网页映射未生成，使用最终CSV：'+str(exc))
    try:
        compact_job(folder,runroot,m)
    except Exception as exc: warnings.append('自动精简未完成：'+str(exc))
    logtext=(folder/'run.log').read_text(encoding='utf-8',errors='replace')
    if 'No module named \'recover\'' in logtext or '未执行恢复' in logtext or '局部漏检恢复未执行' in logtext:
        warnings.append('恢复模块未正常执行，请检查日志；不要作为正式版本测试成绩。')
    c=m.get('final_counts') or d.get('counts') or {}
    return dict(job=folder.name,source=source.name,status=m['status'],page=page_no,page_count=page_count,total=c.get('total'),bubble=c.get('new_preview',0),original=c.get('original',0),pending=c.get('pending',0)+c.get('original_conflict',0),review=result.get('review_count') if result else None,seconds=m.get('elapsed_seconds',round(time.perf_counter()-begin,2)),tokens=m.get('api_tokens'),known_tokens=(m.get('hybrid_assist') or {}).get('known_tokens'),unknown_usage_calls=(m.get('hybrid_assist') or {}).get('unknown_usage_calls'),ai_calls=(m.get('hybrid_assist') or {}).get('call_count'),ai_accepted=(m.get('hybrid_assist') or {}).get('accepted_count'),ai_status=(m.get('hybrid_assist') or {}).get('status'),recover=m.get('recover_version'),warnings=warnings+list(m.get('warnings') or []))

def safe_one(source, folder, exe, reference, page_no=1, page_count=1):
    try: return one(source,folder,exe,reference,page_no,page_count)
    except Exception as exc:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'batch_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        return dict(job=folder.name,source=source.name,page=page_no,page_count=page_count,status='failed',error=str(exc),warnings=[])

def esc(v): return html.escape('—' if v is None else str(v),quote=True)
CSS='''*{box-sizing:border-box}body{font:15px/1.65 "Microsoft YaHei",Arial,sans-serif;color:#243347;background:#f5f7fa;margin:0}main{max-width:1450px;margin:auto;padding:28px}h1,h2{line-height:1.3}a{color:#1259a7}section{background:white;padding:20px;margin:14px 0;border:1px solid #e0e5ec;border-radius:10px;overflow:auto}table{border-collapse:collapse;width:100%;min-width:650px}th,td{padding:9px 12px;text-align:left;border-bottom:1px solid #e6eaf0;vertical-align:top}th{background:#edf2f8;white-space:nowrap}tbody tr,tbody td,tr.review,tr.failed{background:#fff}img{display:block;max-width:100%;height:auto;margin:0 auto 20px}small,.muted{color:#64748b}.warn{color:#93591a;overflow-wrap:anywhere}nav a{margin-right:18px}'''

def page(title,body): return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+esc(title)+'</title><style>'+CSS+'</style><main>'+body+'</main></html>'

def detail(base,r):
    folder=base/'jobs'/r['job']; parts=['<nav><a href="../../index.html">返回批量总览</a>']
    for f,label in [('run.log','运行日志'),('table.csv','CSV表格'),('result.json','JSON结果'),('batch_error.txt','错误详情')]:
        if (folder/f).exists(): parts.append(f'<a href="{f}">{label}</a>')
    audits=sorted(folder.glob('pipeline/*/hybrid_assist.json'))
    if len(audits)==1:parts.append('<a href="'+esc(audits[0].relative_to(folder).as_posix())+'">模型辅助记录</a>')
    debug=sorted(folder.glob('pipeline/*/debug/index.html'))
    if len(debug)==1:parts.append('<a href="'+esc(debug[0].relative_to(folder).as_posix())+'">中间识别过程（OCR / OpenCV / 过滤 / 融合）</a>')
    parts.append('</nav><h1>'+esc(r['source'])+' · 第 '+esc(r.get('page'))+' 页</h1>')
    parts.append('<p>状态：'+esc(r['status'])+' ｜ 候选：'+esc(r.get('total'))+' ｜ 新增气泡：'+esc(r.get('bubble'))+' ｜ 耗时：'+esc(r.get('seconds'))+' s ｜ Token：'+esc(r.get('tokens'))+' ｜ 模型调用：'+esc(r.get('ai_calls'))+' ｜ 描述优化：'+esc(r.get('ai_accepted'))+'</p>')
    for w in r.get('warnings',[]): parts.append('<p class="warn">'+esc(w)+'</p>')
    if r.get('error'): parts.append('<p class="warn">'+esc(r['error'])+'</p>')
    if (folder/'bubble.png').is_file(): parts.append('<section><a href="bubble.png"><img src="bubble.png" alt="最终气泡图"></a></section>')
    if (folder/'web_view.json').exists():
        items=read(folder/'web_view.json')['items']; keys=['display_number','type','value','upper_tolerance','lower_tolerance','quantity','description']
        headers=['序号','类型','值','上公差','下公差','数量','描述']; rows=[]
        for i in items:
            cls='review' if i.get('needs_review') else ''
            rows.append('<tr class="'+cls+'" title="'+esc(i.get('review_reason',''))+'">'+''.join('<td>'+esc(i.get(k))+'</td>' for k in keys)+'</tr>')
        parts.append('<section><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></section>')
    elif (folder/'table.csv').exists():
        with (folder/'table.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.reader(f))
        parts.append('<section><p class="warn">最终CSV（未获得网页复核映射，不用行颜色推断规则状态）</p><table>'+''.join('<tr>'+''.join(('<th>' if j==0 else '<td>')+esc(x)+('</th>' if j==0 else '</td>') for x in row)+'</tr>' for j,row in enumerate(rows))+'</table></section>')
    (folder/'index.html').write_text(page(r['source'],''.join(parts)),encoding='utf-8')

def overview(base, rows, meta):
    headings=['图纸','状态','页码','候选','新增气泡','继承编号','暂不编号','需复核','耗时(s)','Token','模型调用','描述优化','恢复版本']
    keys=['status','page','total','bubble','original','pending','review','seconds','tokens','ai_calls','ai_accepted','recover']
    body=[]
    for r in rows:
        cls='failed' if r['status']=='failed' else ('review' if r.get('review') or r.get('warnings') else '')
        cells=[f'<td><a href="jobs/{r["job"]}/index.html">{esc(r["source"])}</a></td>']
        for k in keys:
            v=f'{r.get("page", "—")}/{r.get("page_count") or "?"}' if k=='page' else r.get(k)
            cells.append('<td>'+esc(v)+'</td>')
        body.append('<tr class="'+cls+'">'+''.join(cells)+'</tr>')
    good=sum(r['status'] in OK for r in rows); total=meta['selected']
    info=f'已完成 {len(rows)}/{total} 个任务 ｜ 有效输出 {good} ｜ 失败 {len(rows)-good} ｜ {MODE_LABEL.get(meta.get("mode"),meta.get("mode","未知"))}、逐页整图识别'
    if meta.get('mode')=='hybrid':
        calls=[r.get('ai_calls') for r in rows];tokens=[r.get('tokens') for r in rows];accepted=[r.get('ai_accepted') for r in rows]
        info+=' ｜ 模型调用 '+str(sum(v for v in calls if isinstance(v,int)))+' ｜ 已知Token '+str(sum(v for v in tokens if isinstance(v,int)))+' ｜ 未知Token页 '+str(sum(v is None for v in tokens))+' ｜ 描述优化 '+str(sum(v for v in accepted if isinstance(v,int)))
    links='<a href="summary.csv">汇总CSV</a> ｜ <a href="batch_manifest.json">批次记录</a>'
    if (base/'batch_light.zip').exists(): links+=' ｜ <a href="batch_light.zip">下载本批精简ZIP</a>'
    if (base/'batch_share.zip').exists(): links+=' ｜ <a href="batch_share.zip">完整证据包</a>'
    if (base/'batch_feedback.zip').exists(): links+=' ｜ <a href="batch_feedback.zip">优先上传反馈包</a>'
    htmlbody='<h1>CAD 批量测试总览</h1><p>'+info+'</p><p>'+links+'</p><p class="muted">点击图纸名称查看编号图和识别表。所有数据行统一白色；复核信息仍保存在JSON及单元格提示中，候选数量不等于准确率。多页PDF逐页列出；失败页保留日志，不计为通过。</p><section><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headings)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></section>'
    (base/'index.html').write_text(page('CAD 批量测试总览',htmlbody),encoding='utf-8')
    with (base/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['图纸','状态','页码','总页数','候选','新增气泡','继承编号','暂不编号','黄色','耗时(s)','Token','模型调用','描述优化','恢复版本','错误/提示','任务目录'])
        for r in rows: w.writerow([r['source'],r['status'],r.get('page'),r.get('page_count'),*[r.get(k) for k in keys[2:]],'；'.join([r.get('error','')]+r.get('warnings',[])).strip('；'),r['job']])
    write(base/'batch_manifest.json',dict(meta,results=rows))

def _pack_full_batch(base,rows):
    dest=base/'batch_light.zip'; success=[r for r in rows if r['status'] in OK]
    if success:
        # Only this batch's jobs; no deduplication and no historical jobs.
        pack(base/'jobs',dest,mode=None,scope='whole')
    else:
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED): pass
    with zipfile.ZipFile(dest,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in ('summary.csv','batch_manifest.json'): z.write(base/name,name)
        for r in rows:
            if r['status'] in OK: continue
            folder=base/'jobs'/r['job']
            for p in folder.rglob('*'):
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in {'.json','.log','.txt','.md','.csv'} and 'input' not in p.relative_to(folder).parts:
                    z.write(p,'failed/'+folder.name+'/'+p.relative_to(folder).as_posix())
    with zipfile.ZipFile(dest) as z:
        if z.testzip(): raise RuntimeError('批量ZIP校验失败')
    # C12.21 share archive
    full=make_share(dest,base/'batch_share.zip')
    return full  # compact_report already ran in pack_batch; do not recompress twice

def pack_batch(base,rows):
    dest=compact_report(base,rows,ROOT)
    print('轻量反馈包已生成：',dest,flush=True)
    if os.environ.get('CAD_FULL_EVIDENCE')=='1':
        try:_pack_full_batch(base,rows)
        except Exception:
            (base/'pack_full_error.log').write_text(traceback.format_exc(),encoding='utf-8')
            print('完整证据包失败；轻量反馈包已保存。',flush=True)
    return dest


def whiten_existing_html(base):
    base=Path(base).resolve()
    if base.is_file():base=base.parent
    m=read(base/'batch_manifest.json')
    paths=[base/'index.html']
    for r in m['results']:
        job=str(r['job'])
        if not re.fullmatch(r'[0-9a-f]{32}',job):raise ValueError('历史任务目录无效：'+job)
        paths.append(base/'jobs'/job/'index.html')
    css='<style id="cad-demo-white">tbody tr,tbody td,tr.review,tr.failed{background:#fff !important}</style>'
    changed=0
    for p in paths:
        if not p.is_file():continue
        text=p.read_text(encoding='utf-8-sig')
        fixed=text.replace('<th>黄色</th>','<th>需复核</th>').replace('黄色表示需关注，不等于尺寸错误；','所有数据行统一白色；复核信息保存在JSON及单元格提示中，')
        if 'id="cad-demo-white"' not in fixed:fixed=fixed.replace('</style>','</style>'+css,1)
        if fixed!=text:p.write_text(fixed,encoding='utf-8');changed+=1
    return changed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='*',help='多个文件或一个文件夹；不填则弹窗选择')
    p.add_argument('--mode',choices=('hybrid',),help='指定混合识别并授权局部图像传输；不填则显示操作菜单')
    p.add_argument('--ocr-python',help='网页实际使用的OCR解释器路径')
    p.add_argument('--workers',type=int,choices=[1,2],default=1,help='默认1；内存充足时可选2')
    p.add_argument('--no-reference',action='store_true',help='不为参考尺寸补号（默认补号）')
    p.add_argument('--plan-only',action='store_true',help='只检查文件和页数，不运行OCR')
    p.add_argument('--first-page',action='store_true',help='仅第1页，用于快速旧版回归')
    p.add_argument('--no-browser',action='store_true',help='不自动打开结果网页')
    p.add_argument('--retry-failed',nargs='?',const='latest',help='只重试历史批次失败页；默认最近有失败页的批次，也可指定manifest路径')
    p.add_argument('--pack-existing',help='只打包已有批次文件夹或其 batch_manifest.json，不执行OCR')
    p.add_argument('--white-existing',help='只将已有批次的HTML表格改为白色；不修改JSON、CSV，不重新识别')
    a=p.parse_args()
    try:
        if a.white_existing:
            print('历史HTML已更新：',whiten_existing_html(a.white_existing),'个页面；识别数据不变。',flush=True);return
        if a.pack_existing:
            b=Path(a.pack_existing).resolve();b=b.parent if b.is_file() else b
            m=read(b/'batch_manifest.json');dest=pack_batch(b,m['results']);overview(b,m['results'],m);print('上传用ZIP：',dest,flush=True);return
        mode=a.mode or choose_mode()
        if not mode:return
        if mode=='history':
            if a.paths or a.retry_failed:raise ValueError('历史评测请选择已有批次；或使用 --pack-existing 路径')
            b=choose_history()
            if b is not None:
                m=read(b/'batch_manifest.json');dest=pack_batch(b,m['results']);overview(b,m['results'],m); print('上传用ZIP：',dest,flush=True)
                if not a.no_browser and (b/'index.html').is_file():webbrowser.open((b/'index.html').as_uri())
            return
        # C12.28 retry failed pages
        chosen=None; retry_manifest=None
        if a.retry_failed:
            if a.first_page:raise ValueError('--retry-failed 与 --first-page 不可同时使用')
            files,chosen,retry_manifest=select(ROOT,a.retry_failed,a.paths)
            old_mode=read(retry_manifest).get('mode')
            if old_mode!=mode:raise ValueError('重试必须选择与历史批次一致的识别模式')
        else:
            paths=a.paths or choose(); files=collect(paths)
        if not files: print('未选择图纸，退出。'); return
        exe=interpreter(a.ocr_python); env=preflight(exe)
        # C12.25 all-page batch: count pages in the real OCR interpreter.
        pdfs=[str(f) for f in files if f.suffix.lower()=='.pdf']
        code="import fitz,json,sys; print(json.dumps([len(fitz.open(p)) for p in json.load(sys.stdin)]))"
        if pdfs:
            q=subprocess.run([str(exe),'-c',code],input=json.dumps(pdfs,ensure_ascii=False),encoding='utf-8',capture_output=True,env=dict(os.environ,PYTHONIOENCODING='utf-8'),cwd=ROOT)
            if q.returncode: raise ValueError('PDF页数读取失败：'+q.stderr)
            counts=dict(zip(pdfs,json.loads(q.stdout)))
            if len(counts)!=len(pdfs) or any(not isinstance(n,int) or n<1 for n in counts.values()):raise ValueError('PDF页数不完整')
        else:counts={}
        tasks=[(f,i,counts.get(str(f),1)) for f in files for i in range(1,(1 if a.first_page else counts.get(str(f),1))+1)]
        if chosen is not None:tasks=tasks_for(files,counts,chosen)
        print(f'批测入口：{MODE_LABEL[mode]} | {Path(__file__).resolve()} | {len(files)} 个文件 / {len(tasks)} 页任务',flush=True)
        if a.plan_only:
            for f,i,n in tasks: print(f'{f.name}  第{i}/{n}页')
            return
        if len({f.name.casefold() for f in files})!=len(files):raise ValueError('图纸文件名重复，无法可靠匹配参考答案，请分批运行。')
        base=ROOT/'batch_results'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6]); (base/'jobs').mkdir(parents=True)
        from hybrid_assist import settings as ai_settings
        ai_config=ai_settings()
        print('模型配置：'+(ai_config['model'] or '未配置')+' ｜ 批次预约Token上限：'+str(ai_config['budget'])+' ｜ 调用上限：'+str(ai_config['calls_batch']),flush=True)
        meta={'version':'batch-hybrid-H005','selected':len(tasks),'selected_files':len(files),'page_policy':'first' if a.first_page else 'all_pdf_pages','mode':'hybrid','model':ai_config['model'] or None,'scope':'whole','page':None,'include_reference':not a.no_reference,'workers':a.workers,'ocr_python':str(exe),'cloud_python':None,'preflight':env,'code_hashes':{p.name:sha(p) for p in sorted(ROOT.glob('*.py'))},'files':[str(f) for f in files]}
        if retry_manifest:meta.update(page_policy='failed_pages_only',retry_manifest=str(retry_manifest))
        batch_started=time.perf_counter()
        rows=[]; overview(base,rows,meta)
        print(f'共 {len(files)} 个文件、{len(tasks)} 页任务，{a.workers} 路识别。结果目录：{base}',flush=True)
        # Schedule the historically longest pages first to avoid leaving one
        # huge PDF page alone at the end. Final report retains original order.
        previous_times={}
        for mf in sorted((ROOT/'batch_results').glob('*/batch_manifest.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:8]:
            if mf.parent==base:continue
            try:
                for rr in read(mf).get('results',[]):
                    if rr.get('status')=='preview_complete' and isinstance(rr.get('seconds'),(int,float)):
                        previous_times.setdefault((rr.get('source'),rr.get('page')),rr['seconds'])
            except (OSError,ValueError,TypeError):continue
        scheduled=sorted(tasks,key=lambda t:(previous_times.get((t[0].name,t[1]),0),t[0].stat().st_size/max(t[2],1)),reverse=True) if a.workers>1 else tasks
        with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
            runner=safe_one
            futures={pool.submit(runner,s,base/'jobs'/uuid4().hex,exe,not a.no_reference,i,n):(s,i) for s,i,n in scheduled}
            for f in cf.as_completed(futures):
                r=f.result(); rows.append(r); detail(base,r); overview(base,rows,meta)
                print(f'[{len(rows)}/{len(tasks)}] {r["source"]} 第{r.get("page")}页 | {r["status"]} | 候选 {r.get("total","—")} | 气泡 {r.get("bubble","—")} | Token {r.get("tokens") if r.get("tokens") is not None else ("已知"+str(r.get("known_tokens") or 0)+"+未知"+str(r.get("unknown_usage_calls") or 0)+"次")} | 模型 {r.get("ai_calls")}次',flush=True)
        order={str(f.name):i for i,f in enumerate(files)}; rows.sort(key=lambda r:(order.get(r['source'],0),r.get('page') or 0)); overview(base,rows,meta)
        if len(rows)!=len(tasks): raise RuntimeError('批次任务数不完整')
        # H019: once all pages finish, fill smallest unoccupied document numbers.
        # No OCR/model retry; preserve original labels and existing bubble endpoints.
        try:
            from document_numbering import reconcile
            meta['document_numbering']=reconcile(base,rows)
        except Exception:
            meta['document_numbering_error']=traceback.format_exc()
            (base/'numbering_error.log').write_text(meta['document_numbering_error'],encoding='utf-8')
            print('整份图纸编号统一失败，检查 numbering_error.log；本批仅为预览。',flush=True)
        # C12.26 cross-page number audit
        try:
            meta['cross_page_number_conflicts']=audit_batch(base,rows)
        except Exception:
            meta['cross_page_number_conflicts']=[]
            meta['number_audit_error']=traceback.format_exc()
            (base/'number_audit_error.log').write_text(meta['number_audit_error'],encoding='utf-8')
            print('跨页编号检查未完成；保留检测结果及轻量包。',flush=True)
        for r in rows: detail(base,r)
        overview(base,rows,meta)
        meta['recognition_wall_seconds']=round(time.perf_counter()-batch_started,2)
        overview(base,rows,meta)
        dest=pack_batch(base,rows)
        meta['total_wall_seconds']=round(time.perf_counter()-batch_started,2)
        overview(base,rows,meta)
        if meta['cross_page_number_conflicts']:
            print('存在跨页新增编号冲突，请查阅汇总警告；本次仍为预览。',flush=True)
        print(f'\n批量结束。总览：{base/"index.html"}\n上传用ZIP：{dest}（{dest.stat().st_size/1048576:.2f} MiB）',flush=True)
        if not a.no_browser: webbrowser.open((base/'index.html').as_uri())
        if any(r['status'] not in OK for r in rows): print('有失败页，请看总览；上传包保留失败日志。',flush=True)
    except (OSError,ValueError,RuntimeError,ImportError,zipfile.BadZipFile) as exc:
        p.exit(1,'批量测试失败：'+str(exc)+'\n')

# CAD_BATCH_EVAL_1_0
# Evaluation reads completed results only. Original OCR/LLM pipeline is unchanged.
_pack_batch_before_eval = pack_batch
_overview_before_eval = overview

def pack_batch(base, rows):
    import os as _os
    import traceback as _tb
    import time as _time
    from pathlib import Path as _P
    _base = _P(base)
    _eval = _base / 'evaluation'
    # Preserve old evaluation on re-pack so a failed re-evaluation cannot masquerade as a current result.
    try:
        if _eval.exists():
            _eval.rename(_base / ('evaluation_previous_' + str(_time.time_ns())))
        from batch_eval import run as _evaluate
        _evaluate(_base, rows=rows, root=ROOT)
    except Exception:
        _eval.mkdir(parents=True, exist_ok=True)
        (_eval / 'evaluation_error.log').write_text(_tb.format_exc(), encoding='utf-8')
        print('自动评测失败；保留原识别结果，继续生成压缩包。', flush=True)
    # C12.34/35 originally gate the full evidence packet here. Enable BOTH packets
    # only during packing; no change to OCR environment/parameters during recognition.
    _old_full = _os.environ.get('CAD_FULL_EVIDENCE')
    _os.environ['CAD_FULL_EVIDENCE'] = '1'
    try:
        manifest_mode=read(_base/'batch_manifest.json').get('mode')
        if manifest_mode not in ('local','hybrid'):raise ValueError('仅支持本地及混合历史批次')
        _dest = _pack_batch_before_eval(base, rows)
    finally:
        if _old_full is None:
            _os.environ.pop('CAD_FULL_EVIDENCE', None)
        else:
            _os.environ['CAD_FULL_EVIDENCE'] = _old_full
    try:
        from batch_eval import attach as _attach, link_overview as _link
        _attach(_base)
        _link(_base)
    except Exception:
        (_eval / 'evaluation_pack_error.log').write_text(_tb.format_exc(), encoding='utf-8')
        print('评测附加包失败；原有压缩包仍保存。', flush=True)
    return _dest

def overview(base, rows, meta):
    _r = _overview_before_eval(base, rows, meta)
    try:
        from batch_eval import link_overview as _link
        _link(base)
    except Exception:
        pass
    return _r



# ===== 批次精简与证据打包（原 compact_results/share_results/batch_feedback） =====
import argparse


import ast


import codecs


import json


import os


import re


import shutil


import tempfile


import zipfile


from datetime import datetime


from pathlib import Path


JOB = re.compile(r'[0-9a-f]{32}\Z')


ROOT_WEB_FILES = {'bubble.png','check.png','result.json','table.md','table.csv','summary.json','request.json','run.log'}


DEBUG_IMAGES = {
    'ocr': {'page.png', 'ocr_bbox.png'},
    'pdf': {'text_bbox.png'},
    'geometry': {'page.png', 'geometry_bbox.png'},
    'region': {'check.png'},
    'number': {'check.png'},
    'review': {'overview.png'},
    'bubble': {'bubble.png','check.png'},
    'final': {'bubble.png','check.png'},
}


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def atomic_text(path, text, *, bom=False):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'.', delete=False) as f:
            tmp = Path(f.name)
            f.write((codecs.BOM_UTF8 if bom else b'') + text.encode('utf-8'))
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def generated_image(rel):
    parts = rel.parts
    if len(parts) < 2:
        return False
    stage, name = parts[0], parts[-1]
    return (name in DEBUG_IMAGES.get(stage, set()) or
            (stage == 'review' and bool(re.fullmatch(r'batch_\d+\.png', name))))


def compact_job(folder, runroot, manifest):
    """Called only after the web-facing files have been copied. Fail-safe, local only.
    Keep original input, canonical pipeline/page.png and all web files and text evidence.
    Partial/failed jobs and CAD_KEEP_DEBUG=1 are never pruned.
    """
    if os.environ.get('CAD_KEEP_DEBUG','').lower() in {'1','true','yes','on'}:
        return {'removed': 0, 'saved': 0, 'reason': 'debug enabled'}
    folder, runroot = Path(folder).resolve(), Path(runroot).resolve()
    if (manifest.get('status') != 'preview_complete' or manifest.get('mode') not in {'local','hybrid'} or
            runroot.parent != folder/'pipeline' or not (runroot/'page.png').is_file() or
            not all((folder/n).is_file() for n in ROOT_WEB_FILES)):
        return {'removed': 0, 'saved': 0, 'reason': 'not a complete compatible job'}
    # Retain a manifest of pruned debug views so offline diagnostics are not misleading.
    removed, total = [], 0
    for p in sorted(runroot.rglob('*.png')):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(runroot):
            continue
        if not generated_image(p.relative_to(runroot)):
            continue
        try:
            n = p.stat().st_size
            p.unlink()
        except OSError:
            continue
        removed.append(p.relative_to(folder).as_posix())
        total += n
    atomic_text(folder/'compact.json', json.dumps({'version':1,'removed_debug_images':removed,
        'saved_bytes':total,'note':'中间可视化图已精简，原始输入、全分辨率page.png、网页结果和全部文本证据保留。需要完整调试图时设置CAD_KEEP_DEBUG=1后重测。'}, ensure_ascii=False, indent=2)+'\n')
    return {'removed':len(removed),'saved':total}


def get_jobs(root,mode=None,latest_per_source=False,latest=None,scope=None):
    jobs=[]
    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink() or not JOB.fullmatch(folder.name):
            continue
        try:
            m=read_json(folder/'summary.json')
            if m.get('status') not in OK or not (folder/'result.json').is_file():
                continue
            if mode and m.get('mode')!=mode:
                continue
            req=read_json(folder/'request.json') if (folder/'request.json').is_file() else {}
            if scope and (m.get('scope') or req.get('scope'))!=scope:continue
            stamp=(folder/'summary.json').stat().st_mtime_ns
        except (OSError,ValueError,TypeError):
            continue
        jobs.append((stamp,folder,m,req))
    jobs.sort(key=lambda j:(j[0],j[1].name),reverse=True)
    if latest_per_source:
        seen=set(); unique=[]
        for j in jobs:
            _,folder,m,req=j
            digest=m.get('source_sha256') or req.get('source_sha256') or folder.name
            key=(digest,m.get('mode'),m.get('scope') or req.get('scope'),m.get('page') or req.get('page') or 1)
            if key not in seen:
                seen.add(key);unique.append(j)
        jobs=unique
    return jobs[:latest] if latest is not None else jobs


def pack(root, output, *, mode=None, latest_per_source=False, latest=None, with_source=False, with_check=False, with_bubble=False, scope=None):
    root=Path(root).resolve();output=Path(output).resolve()
    if not root.is_dir():raise ValueError('找不到 web_results 目录：'+str(root))
    if output.is_relative_to(root):raise ValueError('压缩包请保存在 web_results 目录外。')
    jobs=get_jobs(root,mode,latest_per_source,latest,scope)
    if not jobs:raise ValueError('没有已完成的匹配任务。')
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+output.name+'.',suffix='.tmp',dir=output.parent);os.close(fd)
    stats=[]
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for _,folder,m,req in jobs:
                files=[p for p in folder.rglob('*') if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(folder)]
                pages={p for p in files if len(p.relative_to(folder).parts)==3 and p.relative_to(folder).parts[0]=='pipeline' and p.name=='page.png'}
                before=after=0; kept=[]; omitted=[]
                for p in sorted(files):
                    rel=p.relative_to(folder); parts=rel.parts; name=p.name
                    size=p.stat().st_size; before+=size
                    # Text evidence retains all stage JSON/MD/TXT/CSV/LOG files, not just the final output.
                    if rel.as_posix()=='share_manifest.json':
                        keep=False  # regenerated below
                    elif parts[0]=='input':
                        keep=with_source or not pages
                    elif p in pages:
                        keep=True
                    elif rel.as_posix()=='bubble.png':
                        keep=with_bubble or not pages
                    elif rel.as_posix()=='check.png':
                        keep=with_check or not pages
                    elif len(parts)>=4 and parts[0]=='pipeline' and generated_image(Path(*parts[2:])):
                        keep=False
                    elif p.suffix.lower() in {'.json','.csv','.md','.txt','.log','.jsonl'}:
                        keep=True
                    else:
                        # Retain unknown-format files rather than silently removing valuable evidence.
                        keep=True
                    if keep:
                        z.write(p,folder.name+'/'+rel.as_posix());after+=size;kept.append(rel.as_posix())
                    else:omitted.append(rel.as_posix())
                rec={'job_id':folder.name,'source':req.get('input_name') or m.get('source') or m.get('source_name'),
                     'mode':m.get('mode'),'scope':m.get('scope') or req.get('scope'),'status':m.get('status'),
                     'file_count':len(kept),'original_bytes':before,'included_bytes':after,'omitted':omitted}
                stats.append(rec)
                z.writestr(folder.name+'/share_manifest.json',json.dumps(rec,ensure_ascii=False,indent=2))
            z.writestr('pack_index.json',json.dumps({'version':1,'jobs':stats,'note':'精简共享包：默认保留原始渲染页（若有）、全部文字证据及气泡坐标；可通过 --with-bubble 保留气泡图。原始上传文件默认不复制（无渲染页时保留）；如需PDF原生文字层重新提取，请使用 --with-source。非完整可重放调试目录。'},ensure_ascii=False,indent=2))
        with zipfile.ZipFile(tmp) as z:
            bad=z.testzip()
            if bad:raise ValueError('压缩包校验失败：'+bad)
        os.replace(tmp,output)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return stats


from pathlib import Path


import os, tempfile, zipfile


def make_share(source,dest):
    source=Path(source);dest=Path(dest)
    fd,tmp=tempfile.mkstemp(prefix='.share-',suffix='.zip',dir=dest.parent);os.close(fd)
    try:
        with zipfile.ZipFile(source) as a,zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as b:
            names=set()
            for info in a.infolist():
                if info.is_dir() or info.filename in names:continue
                p=Path(info.filename)
                # C12.28 include failed traceback
                if p.suffix.lower() not in ('.json','.log','.csv') and not (p.parts and p.parts[0]=='failed' and p.name=='batch_error.txt'):continue
                if p.is_absolute() or '..' in p.parts:raise ValueError('archive member path invalid')
                b.writestr(info.filename,a.read(info));names.add(info.filename)
            b.writestr('SHARE_README.txt','Evidence-only archive: JSON, CSV, and logs. Original drawings and image previews remain in the local batch.\n')
        with zipfile.ZipFile(tmp) as b:
            if b.testzip():raise RuntimeError('精简证据包校验失败')
        os.replace(tmp,dest);return dest
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


import json,zipfile,os,traceback,ast


from pathlib import Path


def compact_report(base,rows,project=None):
    base=Path(base);dest=base/'batch_feedback.zip';tmp=base/'batch_feedback.tmp';report=[]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in ('summary.csv','batch_manifest.json'):
            if (base/name).is_file():z.write(base/name,name)
        for r in rows:
            folder=base/'jobs'/r['job'];prefix=r['job']+'/';f=folder/'result.json'
            if f.is_file():
                try:
                    d=json.loads(f.read_text(encoding='utf-8-sig'))
                    keys=('id','number','source_number','display_number','number_kind','raw_texts','parsed','bbox_px','bbox_scope','description','needs_human_review','preview_rule_status','review_state','preview_warnings','errors','reasons')
                    o={k:d.get(k) for k in ('image_name','image_size_px','counts','original_source_name','original_source_sha256','api_tokens')}
                    o['items']=[{k:a[k] for k in keys if k in a} for a in d.get('items',[])]
                    o['audits']={k:d[k] for k in ('c1225_scope','c1226_numbered','c1227_vector','c1228_finish','c1229_numbered','c1230_finish','c1231_axis','c1232_evidence','c1233_angles','c1234_final','c1235_accuracy') if k in d}
                    # Drop bulky per-item evidence already retained in the full batch archive.
                    def trim(x):
                        if isinstance(x,dict):return {k:trim(v) for k,v in x.items() if k not in ('evidence','item','before','after','previous','parse_alternatives','fusion_group')}
                        if isinstance(x,list):return [trim(a) for a in x]
                        return x
                    o['audits']=trim(o['audits']);z.writestr(prefix+'result.json',json.dumps(o,ensure_ascii=False,separators=(',',':')))
                except (OSError,ValueError,TypeError,KeyError) as e:report.append({'job':r['job'],'error':str(e)})
            elif r.get('status') in ('preview_complete','preview_partial'):
                report.append({'job':r['job'],'error':'成功页缺少 result.json'})
            for name in ('request.json','summary.json'):
                if (folder/name).is_file():z.write(folder/name,prefix+name)
            if r['status'] not in ('preview_complete','ok','success') or r.get('error'):
                p=folder/'run.log'
                if p.is_file():z.writestr(prefix+'run_tail.log',p.read_bytes()[-200000:])
            for audit in folder.glob('pipeline/*/hybrid_assist.json'):
                z.write(audit,prefix+audit.relative_to(folder).as_posix())
            # Keep only fallback diagnostics from intermediate pipeline JSONs.
            for p in folder.glob('pipeline/*/region/**/*fallback*.json'):
                if p.is_file():z.write(p,prefix+p.relative_to(folder).as_posix())
        z.writestr('FEEDBACK_README.txt','C12.35: Compact review packet, no drawing images. Full evidence remains in local jobs; optionally package it separately.\n'+json.dumps(report,ensure_ascii=False))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():raise RuntimeError('反馈ZIP校验失败')
    os.replace(tmp,dest)
    if report:print('反馈包包含结果缺失/读取错误：',report,flush=True)
    return dest


# ===== 失败页重试及跨页编号检查 =====
import json


from pathlib import Path


def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def select(root,selector,paths=()):
    root=Path(root)
    if selector=='latest':
        options=sorted((root/'batch_results').glob('*/batch_manifest.json'),key=lambda p:p.parent.name,reverse=True)
        options=[p for p in options if any(r.get('status')=='failed' for r in load(p).get('results',[]))]
        if not options:raise ValueError('未找到存在失败页的历史批次')
        manifest=options[0]
    else:
        manifest=Path(selector).expanduser().resolve()
        if manifest.is_dir():manifest=manifest/'batch_manifest.json'
    data=load(manifest);bad=[r for r in data.get('results',[]) if r.get('status')=='failed']
    if not bad:raise ValueError('所选批次没有失败页')
    supplied=[Path(p).expanduser().resolve() for p in paths]
    candidates=[]
    if supplied:
        for p in supplied:candidates.extend(p.iterdir() if p.is_dir() else [p])
    else:candidates=[Path(x) for x in data.get('files',[])]
    chosen={};missing=[]
    for r in bad:
        n=r['source'];page=int(r['page']);matches=list(dict.fromkeys(p.resolve() for p in candidates if p.name==n and p.is_file()))
        if len(matches)!=1:
            # A local job has its own input copy; prefer original names and reject ambiguous matches.
            # Do not substitute a differently named file, to keep page and report identity stable.
            if len(matches)>1:raise ValueError('重复文件名，无法确定原始图纸：'+n)
            missing.append(n);continue
        p=matches[0];req=manifest.parent/'jobs'/r['job']/'request.json'
        if req.is_file():
            import hashlib
            sha=load(req).get('source_sha256')
            if sha and hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError('原始文件已变化，不能作为原失败页重试：'+n)
        chosen[(str(p),page)]=int(r['page_count'])
    if missing:raise ValueError('未找到原图：'+', '.join(dict.fromkeys(missing))+'。可在 --retry-failed 前指定原图文件夹。')
    files=list(dict.fromkeys(Path(p) for p,_ in chosen));print('重试来源：',manifest,'| 失败页',len(chosen),flush=True)
    return files,chosen,manifest


def tasks_for(files,counts,chosen):
    result=[]
    for f in files:
        n=counts.get(str(f),1)
        for (p,i),oldn in chosen.items():
            if p!=str(f):continue
            if n!=oldn or not 1<=i<=n:raise ValueError('原始页数发生变化：'+f.name)
            result.append((f,i,n))
    if len(result)!=len(chosen):raise ValueError('重试任务数量不完整')
    return result


from collections import Counter
def audit_batch(base,rows):
    from collections import defaultdict
    base=Path(base); docs=defaultdict(list); reserved=defaultdict(set)
    for r in rows:
        if r.get('status') not in ('preview_complete','preview_partial'):continue
        folder=base/'jobs'/r['job']; req=read(folder/'request.json'); key=req.get('source_sha256') or r['source']; d=read(folder/'result.json')
        for p in folder.glob('pipeline/*/number/result.json'):
            reserved[key].update(str(int(x)) for x in read(p).get('reserved_numbers',[]) if str(x).isdigit())
        for i in d.get('items',[]):
            v=i.get('display_number');k=i.get('number_kind')
            if v is not None and str(v).isdigit():docs[key].append((str(int(v)),k,r))
    issues=[]
    for key,items in docs.items():
        orig={v for v,k,r in items if k in ('original','original_conflict')}|reserved[key];new=Counter(v for v,k,r in items if k=='new_preview')
        for v,k,r in items:
            if k=='new_preview' and (v in orig or new[v]>1):
                message='跨页新增编号冲突：'+v+'；保留原检验编号，暂不作为最终编号验收'
                if message not in r.setdefault('warnings',[]):r['warnings'].append(message)
                issues.append({'source':r['source'],'page':r.get('page'),'number':v})
    return issues


if __name__=='__main__': main()
