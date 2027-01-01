# -*- coding: utf-8 -*-
"""C12.46 单一混合识别网页：复用 app.py 的上传、预览、裁剪服务。
调用本地 pipeline.py；仅监听 127.0.0.1:5001。"""
import argparse
import csv
import hashlib
import time
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4, uuid5, UUID
import threading
from engineering_rules import display_fields

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'web_results'
FILES = {'bubble.png', 'check.png', 'result.json', 'table.md', 'table.csv', 'summary.json', 'request.json', 'run.log'}
MODES = {'hybrid'}
MARK = re.compile(r'[0-9a-f]{32}\.png\Z')
JOB = re.compile(r'[0-9a-f]{32}\Z')

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('网页接口与 V1.3.2 不一致，未改动原文件：' + old[:80])
    return text.replace(old, new, 1)


def assets(template, js):
    # Keep the existing yellow review-row class and tooltip; no appended status words.
    js = replace_once(js, "                cell.textContent += ' 【待复核】';", "                // Review state is indicated by the row color and tooltip.")
    template = replace_once(template, 'Demo V1.3.2</small>', '</small>')
    template = replace_once(template, '<label for="aiModel">识别模型</label>', '''<label for="recognitionMode">识别方式</label>
        <select id="recognitionMode"><option value="hybrid" selected>本地OCR＋按需大模型辅助</option></select>
        <label for="recognitionScope">范围</label><select id="recognitionScope" autocomplete="off"><option value="selection">当前选区</option><option value="whole" selected>整页（第1页）</option></select>
        <label for="aiModel">识别模型</label>''')
    template = replace_once(template, '>识别选区</button>', '>开始识别</button>')
    template = replace_once(template, '<label for="numberStart">新增编号起点（可选）</label>', '<label for="numberStart" hidden>新增编号起点（可选）</label>')
    template = replace_once(template, 'id="numberStart" type="number"', 'id="numberStart" type="number" hidden')
    template = replace_once(template, '<p><label for="historyJob">历史任务ID</label>', '<p id="historyReplayControls" hidden><label for="historyJob">历史任务ID</label>')
    template = replace_once(template, '<p class="tips">识别会将裁剪区域发送至已配置的云端模型；请仅上传已获授权的图纸。已有编号优先继承，无编号自动生成；识别结果须人工复核。</p>', '''<div hidden aria-hidden="true">
    <input type="checkbox" id="cloudAuthorized" checked>
    <input type="checkbox" id="includeReference" checked>
    </div><p class="tips">本地OCR优先，必要时将存疑标注的局部图像发送至已配置模型，可能产生费用。请仅处理获授权图纸；无模型配置时保留本地结果。</p>''')
    template = replace_once(template, '<a id="tableDownload">下载表格</a>', '<a id="tableDownload">下载表格</a> <a id="csvDownload" hidden>下载 CSV</a>')
    template = template.replace('<p class="tips">原图编号保留，不重复绘制；新增编号使用数字，Q为待确认编号。自动识别并非检验合格判定；请核对原始图纸。</p>', '')
    template = replace_once(template, '<div class="result-actions">\n                <label for="fixItem">', '<div class="result-actions" id="legacyFixActions" hidden>\n                <label for="fixItem">')
    # Bust the old V1.3.2 CSS cache so the canvas fill-size fix is actually loaded.
    template = replace_once(template, "{{ url_for('static', filename='style.css', v='demo132') }}", "{{ url_for('static', filename='style.css', v='c118') }}")
    template = replace_once(template, "{{ url_for('static', filename='drawing.js', v='demo132') }}", "{{ url_for('integrated_js', v='c118') }}")
    # Check the new launcher rather than accepting an old app on another port.
    template = replace_once(template, "v.service_version !== 'Demo V1.3.2'", "v.integration_version !== 'C11.8'")
    template = template.replace('请停止旧服务并启动新版 app.py。', '请检查是否已启动 web.py（5001端口）。')
    js = replace_once(js, "result.service_version !== 'Demo V1.3.2'", "result.integration_version !== 'C11.8'")
    # The canvas element must fill the workspace; otherwise its default intrinsic
    # 300x150 CSS size makes a high-resolution drawing appear tiny in the page.
    old_canvas_size = "    viewWidth = canvas.clientWidth;\n    viewHeight = canvas.clientHeight;"
    new_canvas_size = '''    canvas.style.width = "100%";
    canvas.style.height = "100%";
    viewWidth = Math.max(1, Math.round(workspace.clientWidth));
    viewHeight = Math.max(1, Math.round(workspace.clientHeight));'''
    if old_canvas_size in js:
        js = replace_once(js, old_canvas_size, new_canvas_size)
    elif 'canvas.style.width = "100%"' not in js or 'workspace.clientWidth' not in js:
        raise RuntimeError('drawing.js画布尺寸代码不兼容，未继续启动')
    old_smoothing = "    ctx.clearRect(0, 0, viewWidth, viewHeight);"
    new_smoothing = '''    ctx.imageSmoothingEnabled = true;
    if ("imageSmoothingQuality" in ctx) ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, viewWidth, viewHeight);'''
    if old_smoothing in js:
        js = replace_once(js, old_smoothing, new_smoothing)
    elif 'imageSmoothingQuality = "high"' not in js:
        raise RuntimeError('drawing.js图像平滑代码不兼容，未继续启动')
    js = js.replace('请停止旧服务器并运行新版 app.py', '请启动 web.py（5001端口）')
    js = replace_once(js, "    document.getElementById('historyJob').value = result.job_id;", """    document.getElementById('legacyFixActions').hidden = true;
    document.getElementById('legacyFixActions').style.display = 'none';
    const csv = document.getElementById('csvDownload'); csv.hidden = !result.csv_url;
    if (result.csv_url) csv.href = result.csv_url; else csv.removeAttribute('href');
    document.getElementById('historyJob').value = '';
    document.getElementById('historyReplayControls').hidden = true;""")
    js = replace_once(js, "    jsonDownload.href = result.json_url;", """    if (result.pipeline) aiStats.textContent = '方式：' + (result.mode === 'local' ? '纯本地' : '混合增强') + ' ｜ 候选：' + result.items.length + ' ｜ 继承编号：' + result.inherited_count + ' ｜ 新增气泡：' + result.drawn + ' ｜ 暂不编号：' + result.pending_count + ' ｜ 全流程耗时：' + info.elapsed_seconds + ' s ｜ Token：' + (info.total_tokens ?? '未知');
    else aiStats.textContent = '历史结果 ｜ ' + aiStats.textContent;
    let debugLink=document.getElementById('cadStageDebug');
    if(!debugLink){debugLink=document.createElement('a');debugLink.id='cadStageDebug';debugLink.textContent='中间识别过程';debugLink.target='_blank';debugLink.rel='noopener';debugLink.style.marginLeft='12px';jsonDownload.insertAdjacentElement('afterend',debugLink);}
    debugLink.hidden=!result.stage_debug_url;
    if(result.stage_debug_url)debugLink.href=result.stage_debug_url;else debugLink.removeAttribute('href');
    jsonDownload.href = result.json_url;""")
    js = replace_once(js, "    aiOutput.hidden = false;\n    aiResult.scrollIntoView", """    aiStatus.textContent = (result.partial ? '识别结束，结果不完整，' : '识别完成，') + '共识别 ' + result.items.length + ' 项。';
    aiWarnings.hidden = !aiWarnings.childElementCount;
    aiOutput.hidden = false;
    aiResult.scrollIntoView""")
    js = replace_once(js, '    modelSelect.disabled = value;', '''    modelSelect.disabled = value || document.getElementById('recognitionMode').value === 'local';
    for (const id of ['recognitionMode','recognitionScope','cloudAuthorized','includeReference']) document.getElementById(id).disabled = value;
    clearButton.disabled = value;
    if (!value) syncModes();''')
    start = js.index('async function runSelection(recognize) {')
    end = js.index("cropButton.addEventListener('click', () => runSelection(false));", start)
    js = js[:start] + r'''const modeControl = document.getElementById('recognitionMode');
const scopeControl = document.getElementById('recognitionScope');
const authControl = document.getElementById('cloudAuthorized');
const refControl = document.getElementById('includeReference');
function syncModes() {
    if (busy) return;
    const local = modeControl.value === 'local', cloud = modeControl.value === 'cloud';
    modelSelect.disabled = true;
    authControl.checked = true;
    authControl.disabled = false;
    refControl.disabled = cloud;
}
modeControl.addEventListener('change', () => syncModes());
scopeControl.addEventListener('change', () => {
    if (busy) return;
    // Explicitly choosing the whole sheet must remove the old selection.
    if (scopeControl.value === 'whole' && (selection || freeSelection)) clearButton.click();
    syncModes();
});
function invalidateCrop() {
    cropResult.hidden = true;
    cropImage.hidden = true;
    cropImage.removeAttribute('src');
    authControl.checked = true;
}
function selectScope(value) {
    scopeControl.value = value;
    invalidateCrop();
    syncModes();
}
// Do not allow a new selection during a pending crop or recognition.
canvas.addEventListener('pointerdown', event => {
    if (busy) { event.stopImmediatePropagation(); event.preventDefault(); }
}, true);
// Never keep a cloud authorization after model or region changes.
modelSelect.addEventListener('change', () => { authControl.checked = true; });
scopeControl.value = 'whole';
authControl.checked = true;
syncModes();
async function runSelection(recognize) {
    if (busy) return;
    if (isDragging) { alert('请先完成区域框选'); return; }
    if (recognize && (selection || freeSelection) && scopeControl.value !== 'selection') {
        selectScope('selection');
        alert('已纠正识别范围为当前选区，请确认后重新开始识别。'); return;
    }
    if (recognize) {
        try { await verifyRecognitionService(); } catch (error) { alert(error.message); return; }
        if (busy || isDragging) return;
        if ((selection || freeSelection) && scopeControl.value !== 'selection') { selectScope('selection'); alert('识别范围已纠正，请重新确认。'); return; }
    }
    const mode = modeControl.value, scope = scopeControl.value;
    const whole = recognize && scope === 'whole';
    let data, options;
    try {
        if (!whole) data = selectedData();
        else if (!imageReady) throw new Error('请先上传图纸');
        if (recognize) {
            // Cloud transfer is enabled by the user's project-level default setting.
            options = {mode, scope, authorized: true, model: modelSelect.value,
                start_number: getNumberStart(), include_reference: mode !== 'cloud',
                profile: null,
                preview_name: canvas.dataset.previewName};
            authControl.checked = true;
        }
    } catch (error) { alert(error.message); return; }
    if (!recognize) authControl.checked = true;
    setBusy(true);
    resetRecognition();
    let stage = whole ? 'recognize' : 'crop';
    let statusTimer = null;
    try {
        if (!whole) {
            cropResult.hidden = false; cropImage.hidden = true;
            cropInfo.textContent = '正在裁剪图纸……';
            data.page = window.__cadPage || 1;
            const crop = await postJSON('/crop', data);
            showCrop(crop, data.type);
            if (!recognize) {
                scopeControl.value = 'selection';
                authControl.checked = true;
                cropInfo.textContent += '；识别范围已切换为当前选区';
                return;
            }
            options.crop_name = crop.crop_name;
        } else { cropResult.hidden = true; }
        stage = 'recognize';
        aiResult.hidden = false;
        const modeLabel = {local:'纯本地', cloud:'纯大模型', hybrid:'本地OCR＋模型辅助'};
        const startedAt = Date.now();
        const showElapsed = () => { aiStatus.textContent = (whole ? '正在识别，已用时 ' : '正在识别原页并筛选选区，已用时 ') + Math.floor((Date.now()-startedAt)/1000) + ' 秒，请保持页面打开。'; };
        showElapsed();
        statusTimer = setInterval(showElapsed, 1000);
        aiResult.scrollIntoView({behavior: 'smooth', block: 'start'});
        const result = await postJSON('/recognize', options);
        if (result.mode !== options.mode || result.scope !== options.scope) throw new Error('请求与实际返回的识别模式或范围不一致，已停止显示本次结果。请检查任务日志。');
        if (statusTimer) { clearInterval(statusTimer); statusTimer = null; }
        renderRecognition(result);
    } catch (error) {
        if (stage === 'crop') cropInfo.textContent = '裁剪失败：' + error.message;
        else { aiResult.hidden = false; aiStatus.textContent = '识别失败：' + error.message; }
    } finally { if (statusTimer) clearInterval(statusTimer); setBusy(false); }
}
''' + js[end:]
    # Bind scope to the actual selection lifecycle, not to an extra listener's timing.
    js = replace_once(js, '    isDragging = true;\n    activePointer = event.pointerId;',
                      '    if (mode === "rect" || mode === "free") selectScope("selection");\n    isDragging = true;\n    activePointer = event.pointerId;')
    js = replace_once(js, '    draw();\n});\n\n\n// 鼠标操作意外中断',
                      '    if (mode === "rect" || mode === "free") selectScope("selection");\n    draw();\n});\n\n\n// 鼠标操作意外中断')
    js = replace_once(js, '    selectionInfo.textContent = "当前未选择区域";\n\n    draw();\n});\n\nfitButton',
                      '    selectionInfo.textContent = "当前未选择区域";\n    selectScope("whole");\n\n    draw();\n});\n\nfitButton')
    js = replace_once(js, 'if (busy || !currentRecognition || !currentRecognition.items.length) return;', 'if (busy || !currentRecognition || currentRecognition.pipeline || !currentRecognition.items.length) return;')
    return template, js


# C12.46-S5: presentation UI, no cloud/model options and PDF page navigation.
_original_assets = assets

def assets(template, js):
    template, js = _original_assets(template, js)
    template = template.replace('C11.8', 'C12.46-H005')
    template = template.replace('查看原尺寸编号图','查看编号结果图')
    js = js.replace('C11.8', 'C12.46-H005')
    js = js.replace(" + ' s ｜ Token：' + (info.total_tokens ?? '未知');", " + ' s ｜ Token：' + (info.total_tokens ?? '未知') + ' ｜ 模型调用：' + (info.call_count ?? '未知') + ' ｜ 描述优化：' + (info.accepted_count ?? '未知');")
    # Underlying mode controls stay in DOM for backward-compatible JS but are never visible.
    template = template.replace('<label for="recognitionMode">', '<label for="recognitionMode" hidden>')
    template = template.replace('<select id="recognitionMode">', '<select id="recognitionMode" hidden style="display:none">')
    template = template.replace('<label for="aiModel">', '<label for="aiModel" hidden>')
    template = template.replace('<select id="aiModel">', '<select id="aiModel" hidden style="display:none">')
    template = template.replace('<label for="recognitionScope">', '<label for="recognitionScope">')
    template = template.replace('<option value="whole" selected>整页（第1页）</option>', '<option value="whole" selected>当前整页</option>')
    template = template.replace('<label for="recognitionScope">范围</label>', '<label for="recognitionScope">识别范围</label>')
    template = template.replace('<p>文件名称：{{ original_name }}</p>', '''<p>文件名称：{{ original_name }}</p>
    <div id="pageControls" hidden style="display:flex;align-items:center;gap:10px;margin:12px 0;flex-wrap:wrap">
      <button type="button" id="pagePrev">上一页</button>
      <label for="pageNumber">PDF页码</label>
      <select id="pageNumber" aria-label="选择PDF页码"></select>
      <button type="button" id="pageNext">下一页</button>
      <span id="pageIndicator"></span>
      <span id="pageError" role="status" style="color:#b42318"></span>
    </div>''')
    template = template.replace('已获授权的图纸。已有编号', '已获授权的图纸。已有编号')
    js = js.replace('preview_name: canvas.dataset.previewName};',
                    'preview_name: canvas.dataset.previewName, page: window.__cadPage || 1};')
    if 'page: window.__cadPage || 1' not in js:
        raise RuntimeError('无法插入页码传递，请检查drawing.js版本')
    js += r'''
// C12.46-S5 PDF page navigation; image, minimap and crop all use the selected page.
window.__cadPage = 1;
const pageControls = document.getElementById('pageControls');
const pageNumber = document.getElementById('pageNumber');
const pagePrev = document.getElementById('pagePrev');
const pageNext = document.getElementById('pageNext');
const pageIndicator = document.getElementById('pageIndicator');
const pageError = document.getElementById('pageError');
modeControl.value = 'hybrid';
syncModes();
let pdfPageCount = 1;
let pageLoading = false;
function loadPageImage(url) {
  return new Promise((resolve,reject) => {
    const done = () => { image.removeEventListener('load',ok); image.removeEventListener('error',bad); };
    const ok = () => { done(); resolve(); };
    const bad = () => { done(); reject(Error('预览图片加载失败')); };
    image.addEventListener('load',ok); image.addEventListener('error',bad);
    image.src = url;
  });
}
const pageSaved = new Map();
function pageUI() {
  pagePrev.disabled = busy || window.__cadPage <= 1;
  pageNext.disabled = busy || window.__cadPage >= pdfPageCount;
  pageNumber.disabled = busy;
  pageIndicator.textContent = '第 ' + window.__cadPage + ' / ' + pdfPageCount + ' 页';
}
async function switchPage(to) {
  if (pageLoading || busy || isDragging || to < 1 || to > pdfPageCount || to === window.__cadPage) return;
  pageLoading = true;
  setBusy(true);
  const last = window.__cadPage;
  if (!aiResult.hidden && currentRecognition && currentRecognition.scope === 'whole') pageSaved.set(last, currentRecognition);
  pagePrev.disabled = pageNext.disabled = pageNumber.disabled = true;
  pageError.textContent = '正在加载页面……';
  try {
    const response = await fetch('/page-preview?preview_name=' + encodeURIComponent(canvas.dataset.previewName) + '&page=' + to, {cache:'no-store'});
    const data = await response.json();
    if (!response.ok || !data.success) throw Error(data.message || '页面加载失败');
    await loadPageImage(data.url);
    window.__cadPage = to;
    selection = null; freeSelection = null; startPoint = null; endPoint = null; freePoints = [];
    cropResult.hidden = true;
    document.getElementById('selectionInfo').textContent = '当前未选择区域';
    scopeControl.value = 'whole';
    resetRecognition();
    // Original preview ID remains constant: it identifies the uploaded PDF, not a page.

    pageNumber.value = String(to);
    pageError.textContent = '';
    if (pageSaved.has(to)) renderRecognition(pageSaved.get(to));
  } catch (error) { window.__cadPage = last; pageNumber.value = String(last); pageError.textContent = error.message; }
  finally { pageLoading = false; setBusy(false); pageUI(); }
}
(async function initPages() {
  if (!canvas || !canvas.dataset.previewName) return;
  try {
    const response = await fetch('/page-info?preview_name=' + encodeURIComponent(canvas.dataset.previewName), {cache:'no-store'});
    const data = await response.json();
    if (!response.ok || !data.success) throw Error(data.message || '无法读取页数');
    pdfPageCount = data.page_count;
    // On refresh the shared preview may show a previously visited page; reset to page 1.
    if (data.is_pdf && pdfPageCount > 1) {
      const r0 = await fetch('/page-preview?preview_name=' + encodeURIComponent(canvas.dataset.previewName) + '&page=1', {cache:'no-store'});
      const j0 = await r0.json();
      if (!r0.ok || !j0.success) throw Error(j0.message || '第一页预览失败');
      await loadPageImage(j0.url);
    }
    for (let i=1;i<=pdfPageCount;i++) { const o=document.createElement('option');o.value=String(i);o.textContent='第 '+i+' 页';pageNumber.appendChild(o); }
    pageControls.hidden = !data.is_pdf || pdfPageCount <= 1;
    pageControls.style.display = pageControls.hidden ? 'none' : 'flex';
    pageUI();
  } catch(e) { pageError.textContent=e.message; }
})();
pageNumber.addEventListener('change', () => switchPage(Number(pageNumber.value)));
pagePrev.addEventListener('click', () => switchPage(window.__cadPage - 1));
pageNext.addEventListener('click', () => switchPage(window.__cadPage + 1));
'''
    template = template.replace('</head>', '<style>#dimensionTable tbody tr, #dimensionTable tbody tr.review-row, #dimensionTable tbody tr.needs-review { background-color: #fff; }</style></head>', 1)
    return template, js

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_options(data, models):
    if not isinstance(data, dict):
        raise ValueError('请求数据无效')
    mode = data.get('mode')
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError('本版本仅支持本地OCR＋按需大模型辅助')
    scope = data.get('scope')
    if scope not in ('whole', 'selection'):
        raise ValueError('识别范围无效')
    start = data.get('start_number')
    if start is not None and (type(start) is not int or not 1 <= start <= 99999999):
        raise ValueError('新增编号起点无效')
    reference = data.get('include_reference', mode != 'cloud')
    if type(reference) is not bool:
        raise ValueError('参考尺寸选项无效')
    profile = data.get('profile')
    if profile is not None:
        raise ValueError('图纸专用模板已移除，请使用通用识别')
    if mode == 'cloud' and reference:
        raise ValueError('纯大模型沿用旧版参考尺寸规则，不支持此开关')
    # Local/hybrid always number detected reference dimensions as well.
    reference = mode != 'cloud'
    if data.get('authorized') is not True:raise ValueError('须授权按需局部图像传输')
    from hybrid_assist import settings
    model = settings()['model'] or None
    name = data.get('preview_name' if scope == 'whole' else 'crop_name')
    if not isinstance(name, str) or not MARK.fullmatch(name):
        raise ValueError('图纸或裁剪标识无效')
    return mode, scope, start, reference, profile, model, name


def default_single_quantities(items):
    """Display a single recognized feature as quantity 1; preserve explicit grouped counts."""
    changed = 0
    for item in items or []:
        if not isinstance(item, dict):
            continue
        if item.get('quantity') is None and item.get('type') not in (None, '待确认', '焊接符号'):
            item['quantity'] = 1
            changed += 1
    return changed


def response_data(d, m):
    items = []
    from bubble import reset_confirmation_state
    reset_confirmation_state(d)
    for i in d['items']:
        kind = i['number_kind']
        if kind == 'excluded':
            continue
        p = i['parsed']
        desc = (i.get('description') or p.get('description') or '').replace('【待复核】','').strip()
        display_type, display_value = display_fields(p)
        desc = desc.removeprefix('【参考】').strip()
        manually_confirmed = i.get('inspection_confirmed') is True
        needs_review = (not manually_confirmed) and bool(
            i.get('preview_rule_status') == 'review'
            or kind in ('pending', 'original_conflict')
            or i.get('preview_warnings')
        )
        items.append(dict(id=i['id'], display_number=i.get('display_number') or '—',
                          number_source={'original':'original','new_preview':'generated'}.get(kind,'uncertain'),
                          type=display_type, value=display_value, upper_tolerance=p.get('upper_deviation'),
                          lower_tolerance=p.get('lower_deviation'), quantity=(p.get('quantity') if p.get('quantity') is not None else (1 if p.get('type') not in (None, '待确认', '焊接符号') else None)),
                          description=desc, needs_review=needs_review,
                          confirmed_by_user=manually_confirmed,
                          review_status='人工已确认' if manually_confirmed else ('待复核' if needs_review else '规则通过'),
                          review_reason='' if manually_confirmed else ('；'.join(i.get('preview_warnings') or i.get('reasons') or []) or '仍需人工核对'),
                          raw_text=' '.join(i.get('raw_texts') or []), sortnum=int(i['display_number']) if str(i.get('display_number') or '').isdigit() else 10**12))
    items.sort(key=lambda i:i.pop('sortnum'))
    c = d['counts']
    warnings = []
    if m.get('status') == 'preview_partial':
        warnings.append('本次结果不完整，请检查图纸和任务日志，再核对识别结果。')
    if not items:
        warnings.append('本页或选区没有识别到尺寸，请检查页码、选区与图纸清晰度。')
    if not m.get('selection') and int(m.get('page_count') or 1)>1 and (m.get('new_number_allocation') or {}).get('policy')not in ('document_after_original','document_fill_gaps'):
        warnings.append('当前独立单页预览从最小空闲号补齐；整份PDF编号由全页批测统一分配。')
    ai=m.get('hybrid_assist') or {}
    if ai.get('status') not in (None,'completed','no_candidates'):warnings.append('模型辅助状态：'+str(ai.get('status'))+'；已保留本地结果。')
    pending_review = sum(x['needs_review'] for x in items)
    return dict(success=True, pipeline=True, mode=m['mode'], partial=m['status']=='preview_partial',
                items=items, info=dict(model=ai.get('model'),elapsed_seconds=m.get('elapsed_seconds'),total_tokens=m.get('api_tokens'),input_tokens=ai.get('input_tokens'),output_tokens=ai.get('output_tokens'),call_count=ai.get('call_count'),accepted_count=ai.get('accepted_count'),assist_status=ai.get('status')),
                valid_bbox=sum(bool(i.get('bbox_px')) for i in d['items']), inherited_count=c.get('original',0),
                drawn=c.get('new_preview',0), generated_count=c.get('new_preview',0),
                pending_count=c.get('pending',0)+c.get('original_conflict',0),
                review_count=pending_review, visual_ok=True, warnings=warnings)


def pipeline_command(exe, source, output, mode, start, reference, profile, model):
    cmd = [str(exe), str(ROOT/'pipeline.py'), str(source), '--output', str(output)]
    if start is not None: cmd += ['--start', str(start)]
    if reference: cmd += ['--include-reference']
    if mode != 'hybrid': raise ValueError('本版本仅支持本地OCR＋按需大模型辅助')
    cmd += ['--hybrid']
    return cmd


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def request_record(mode, scope, model, source, name, start, reference, profile):
    return dict(version='C11.8', requested_mode=mode, scope=scope,
                model=model if mode != 'local' else None, input_name=name,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                start_number=start, include_reference=reference, profile=profile)





def create_app(ocr_python=None):
    from flask import jsonify, request, send_from_directory, url_for, Response
    from jinja2 import ChoiceLoader, DictLoader
    import app as old
    app = old.app
    if getattr(app, '_c11_ready', False): raise RuntimeError('请在新进程启动网页')
    t,j = assets((ROOT/'templates/index.html').read_text(encoding='utf-8-sig'), (ROOT/'static/drawing.js').read_text(encoding='utf-8-sig'))
    app.jinja_loader = ChoiceLoader([DictLoader({'index.html':t}),app.jinja_loader])
    OUTPUT.mkdir(exist_ok=True)
    env = Path(sys.executable).absolute()
    if ocr_python:
        candidates=[Path(ocr_python).expanduser().absolute()]
    else:
        rel=Path('Scripts/python.exe') if os.name=='nt' else Path('bin/python')
        bare=Path('python.exe') if os.name=='nt' else Path('bin/python')
        candidates=[env,ROOT/'task1_ocr'/rel,ROOT/'task1_ocr'/bare,
                    ROOT.parent/'task1_ocr'/rel,ROOT.parent/'task1_ocr'/bare,
                    env.parent.parent/'task1_ocr'/bare,env.parent.parent/'task1_ocr'/rel]
    exe=candidates[0];ocr_ready=False
    for candidate in dict.fromkeys(candidates):
        if not candidate.is_file():continue
        try:
            probe=subprocess.run([str(candidate),'-c','import rapidocr_onnxruntime, pymupdf, numpy'],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20)
            if probe.returncode==0:
                exe=candidate;ocr_ready=True;break
        except (OSError,subprocess.TimeoutExpired):continue
    uploads = {}  # current process only; re-upload after restarting
    old_upload = app.view_functions['upload']
    def upload():
        f = request.files.get('drawing')
        filename = f.filename if f else ''
        result = app.make_response(old_upload())
        if result.status_code==303:
            from urllib.parse import urlsplit,parse_qs
            name = parse_qs(urlsplit(result.headers['Location']).query).get('preview_name',[''])[0]
            if MARK.fullmatch(name):
                uploads[name] = Path(filename.replace('\\','/')).name
        return result
    app.view_functions['upload'] = upload


    def uploaded_file(preview_name):
        if not isinstance(preview_name,str) or not MARK.fullmatch(preview_name):
            raise ValueError('无效的图纸ID')
        # Match the original random upload ID, never a client-supplied filesystem path.
        token=preview_name[:-4]
        matches=[p for p in old.UPLOAD_FOLDER.glob(token+'.*') if p.is_file() and p.suffix.lower() in old.ALLOWED_EXTENSIONS]
        if len(matches)!=1:raise ValueError('未找到上传图纸')
        return matches[0]

    @app.route('/page-info')
    def page_info():
        try:
            p=uploaded_file(request.args.get('preview_name'))
            if p.suffix.lower()=='.pdf':
                import pymupdf
                with pymupdf.open(p) as doc:count=len(doc)
            else:count=1
            return jsonify(success=True,page_count=count,is_pdf=p.suffix.lower()=='.pdf')
        except Exception as exc:return jsonify(success=False,message=str(exc)),400

    preview_lock = threading.Lock()
    def page_file(name, page):
        source=uploaded_file(name)
        if page<1:raise ValueError('页码必须大于零')
        if source.suffix.lower()!='.pdf':
            if page!=1:raise ValueError('图片仅有一页')
            if not (old.PREVIEW_FOLDER/name).is_file():raise ValueError('预览不存在')
            return name
        import pymupdf
        with pymupdf.open(source) as doc:
            if doc.needs_pass:raise ValueError('PDF 已加密，请先解密')
            if page>len(doc):raise ValueError('PDF页码超出范围')
            # Each page has its own immutable file. Browser readers can keep
            # the previous page open on Windows without blocking navigation.
            cache=uuid5(UUID(hex=name[:-4]),'cad-page-'+str(page)).hex+'.png'
            dest=old.PREVIEW_FOLDER/cache
            with preview_lock:
                if not dest.is_file():
                    tmp=old.PREVIEW_FOLDER/('page_'+uuid4().hex+'.tmp.png')
                    try:
                        doc[page-1].get_pixmap(dpi=200,alpha=False).save(str(tmp))
                        try:os.rename(tmp,dest)
                        except FileExistsError:pass
                    finally:tmp.unlink(missing_ok=True)
            return cache

    @app.route('/page-preview')
    def page_preview():
        try:
            name=request.args.get('preview_name')
            page=int(request.args.get('page',1))
            cached=page_file(name,page)
            return jsonify(success=True,page=page,url=url_for('preview',filename=cached))
        except Exception as exc:return jsonify(success=False,message='预览失败：'+str(exc)),400

    old_crop=app.view_functions['crop']
    def crop_page():
        data=request.get_json(silent=True)
        if not isinstance(data,dict):return old_crop()
        try:
            from PIL import Image
            from pipeline import selection_polygon
            original_id=data.get('preview_name')
            page=int(data.get('page',1))
            source=uploaded_file(original_id)
            cached=page_file(original_id,page)
            with Image.open(old.PREVIEW_FOLDER/cached) as im:
                size=list(im.size)
            meta=dict(preview_name=original_id,page=page,image_size_px=size,
                      source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      type=data.get('type'))
            if meta['type']=='rect':meta['selection']=data.get('selection')
            elif meta['type']=='free':meta['points']=data.get('points')
            selection_polygon(meta,size)
            data=dict(data,preview_name=cached)
            request._cached_json=(data,data)
            response=app.make_response(old_crop())
            result=response.get_json(silent=True)
            if response.status_code==200 and result and result.get('success'):
                crop_name=result['crop_name']
                if not MARK.fullmatch(crop_name):raise ValueError('裁剪编号无效')
                write_json(old.CROP_FOLDER/(crop_name+'.selection.json'),meta)
            return response
        except Exception as exc:return jsonify(success=False,message='裁剪预览失败：'+str(exc)),400
    app.view_functions['crop']=crop_page

    @app.before_request
    def only_local():
        if request.remote_addr not in ('127.0.0.1','::1') or request.host.split(':')[0] not in ('127.0.0.1','localhost'):
            return '仅本机访问',403
        if request.method == 'POST' and request.headers.get('Origin') not in (None, 'http://'+request.host):
            return '禁止跨站提交',403

    @app.route('/integrated-js')
    def integrated_js():
        return Response(j,mimetype='application/javascript',headers={'Cache-Control':'no-store'})

    def version():
        return jsonify(service_version=old.SERVICE_VERSION, integration_version='C12.46-H005', structure_version='local-merged-1-selection-3', selection_version='roi-ocr-selection-fill-gaps-H028', ocr_python_available=ocr_ready)
    app.view_functions['service_version'] = version

    @app.route('/web-results/<job>/<filename>')
    def web_file(job,filename):
        if not JOB.fullmatch(job) or filename not in FILES: return '结果不存在',404
        return send_from_directory(OUTPUT/job,filename,as_attachment=not filename.endswith('.png'))

    @app.route('/web-debug/<job>/<path:filename>')
    def stage_debug_file(job,filename):
        if not JOB.fullmatch(job) or (filename not in {'page.png','debug/index.html','debug/stages.json','debug/stage_counts.csv','debug/ocr_passes.csv','debug/review_crops.json','debug/model_review.html'} and not re.fullmatch(r'debug/model_crops/call_[0-9]{2}\.png',filename)):
            return '结果不存在',404
        roots=list((OUTPUT/job/'pipeline').glob('*/summary.json'))
        if len(roots)!=1:return '结果不存在',404
        runroot=roots[0].parent.resolve()
        if not runroot.is_relative_to((OUTPUT/job/'pipeline').resolve()):return '结果不存在',404
        return send_from_directory(runroot,filename)

    def recognize():
        try:
            mode,scope,start,reference,profile,model,name = validate_options(request.get_json(silent=True),old.MODELS)
        except ValueError as exc:
            return jsonify(success=False,message=str(exc)),400
        if mode != 'hybrid':
            return jsonify(success=False,message='识别方式无效'),400
        try:
            page_no=int((request.get_json(silent=True) or {}).get('page',1))
            if page_no<1:raise ValueError()
        except (ValueError,TypeError):
            return jsonify(success=False,message='PDF页码无效'),400
        if not old.recognition_lock.acquire(blocking=False):
            return jsonify(success=False,message='已有识别任务运行，请勿重复提交'),409
        try:
            selection=None
            original_id=name
            if scope=='selection':
                meta_file=old.CROP_FOLDER/(name+'.selection.json')
                if not meta_file.is_file():raise ValueError('旧选区没有原页坐标，请重新框选')
                selection=read_json(meta_file)
                original_id=selection.get('preview_name')
                if selection.get('page')!=page_no or original_id!=(request.get_json() or {}).get('preview_name'):
                    raise ValueError('选区与当前图纸或页码不一致，请重新框选')
            source=uploaded_file(original_id)
            page_file(original_id,page_no)
            record=request_record(mode,scope,model,source,uploads.get(original_id,source.name),start,reference,profile)
            record['page']=page_no
            if selection is not None:
                if record['source_sha256']!=selection.get('source_sha256'):
                    raise ValueError('原始图纸已改变，请重新上传并框选')
                record['selection_type']=selection['type']
                record['recognition_input']='original_page_then_spatial_filter'

            print(f'[识别请求] mode={mode} scope={scope}',flush=True)
            if not ocr_ready: raise ValueError('本地 OCR 环境不可用；请使用 --ocr-python 指定已安装 rapidocr_onnxruntime、pymupdf 和 numpy 的 Python')
            job=uuid4().hex
            folder=OUTPUT/job; folder.mkdir(parents=True)
            write_json(folder/'request.json',record)
            print(f'[实际执行] {mode} -> pipeline.py | job={job}',flush=True)
            # Both modes run the same source bytes, filename and page.
            safe=re.sub(r'[^\w.()-]+','_',uploads.get(original_id,source.name)).strip('._') or ('drawing'+source.suffix)
            if Path(safe).suffix.lower()!=source.suffix.lower(): safe='drawing'+source.suffix
            inp=folder/'input';inp.mkdir();dest=inp/safe
            shutil.copyfile(source,dest);source=dest
            out=folder/'pipeline'
            cmd=pipeline_command(exe,source,out,mode,start,reference,profile,model)
            cmd.extend(['--page',str(page_no)])
            if selection is not None:
                meta_path=folder/'selection.json'
                write_json(meta_path,selection)
                cmd.extend(['--selection-json',str(meta_path)])

            with (folder/'run.log').open('wb') as log:
                envvars=dict(os.environ,PYTHONIOENCODING='utf-8')
                rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=envvars,check=False).returncode
            records=list(out.glob('*/summary.json'))
            if len(records)!=1 or rc not in (0,2):
                raise ValueError('识别未完成，未自动重试；检查 web_results/'+job+'/run.log')
            m=read_json(records[0]); runroot=records[0].parent.resolve()
            if m.get('status') not in ('preview_complete','preview_partial') or m.get('mode')!=mode:
                raise ValueError('运行状态不一致，请检查任务日志')
            final=Path(m['final_dir']).resolve()
            if not final.is_relative_to(runroot/'final') or not final.is_dir(): raise ValueError('最终结果路径无效')
            d=read_json(final/'result.json')
            result=response_data(d,m)
            result['scope']=scope
            result['page']=page_no

            for n in ('bubble.png','check.png','result.json','table.md','table.csv'): shutil.copyfile(final/n,folder/n)
            m.update(requested_mode=mode,scope=scope,job_id=job)
            write_json(folder/'summary.json',m)
            result.update(job_id=job,json_url=url_for('web_file',job=job,filename='result.json'),
                          table_url=url_for('web_file',job=job,filename='table.md'),csv_url=url_for('web_file',job=job,filename='table.csv'),
                          bbox_url=url_for('web_file',job=job,filename='check.png'),bubble_url=url_for('web_file',job=job,filename='bubble.png'))
            if (runroot/'debug'/'index.html').is_file():
                result['stage_debug_url']=url_for('stage_debug_file',job=job,filename='debug/index.html')
            return jsonify(result)
        except ValueError as exc:
            return jsonify(success=False,message=str(exc)),400
        except Exception:
            app.logger.exception('C11 识别失败')
            return jsonify(success=False,message='识别异常；请查看终端及任务日志。未自动重试。'),500
        finally: old.recognition_lock.release()
    app.view_functions['recognize']=recognize
    app._c11_ready=True
    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ocr-python');p.add_argument('--check',action='store_true')
    args=p.parse_args(); app=create_app(args.ocr_python)
    if args.check:
        import app as old
        with app.test_client() as c:
            r=c.get('/service-version');print(r.get_json())
            if not r.get_json().get('ocr_python_available'):raise SystemExit('找不到 task1_ocr；请指定 --ocr-python')
            probe = '0' * 32 + '.png'
            assert validate_options({'mode':'hybrid','scope':'whole','preview_name':probe,'authorized':True}, old.MODELS)[0] == 'hybrid'
            assert '--hybrid' in pipeline_command(sys.executable,'input','out','hybrid',None,False,None,None)
            print('网页接口与模式分流检查通过；未调用OCR或API。')
        return
    print('C12.46-H005 本地OCR＋大模型辅助： http://127.0.0.1:5001 （仅本机；原 app.py 不变）',flush=True)
    app.run(host='127.0.0.1',port=5001,debug=False,use_reloader=False,threaded=True)

if __name__=='__main__':main()
