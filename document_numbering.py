# -*- coding: utf-8 -*-
"""H018 deterministic document-wide numbering; only final preview labels change."""
from pathlib import Path
import copy, json, hashlib, shutil, tempfile
from PIL import Image, ImageDraw
import bubble

FILES=('bubble.png','check.png','result.json','table.md','table.csv')
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,data):
    from pipeline import dump
    dump(path,data)
def integer(v):
    return int(v) if str(v).isdigit() else None

def allocate(pages,minimum=1,policy="document_fill_gaps"):
    """pages: (page, final, reserved). Preserve original/uncertain and pending labels.
    Include existing numbered reference records in the same continuous sequence.
    """
    reserved=set()
    for page,d,rs in pages:
        reserved.update(n for v in rs if (n:=integer(v)) is not None)
        for r in d['items']:
            for v in (r.get('source_number'),r.get('display_number') if r.get('number_kind') in ('original','original_conflict') else None):
                if (n:=integer(v)) is not None:reserved.add(n)
    original_max=max(reserved,default=0); occupied=set(reserved); nxt=max(1,int(minimum or 1)); output=[]
    while nxt in occupied:nxt+=1
    for page,d,rs in sorted(pages,key=lambda p:p[0]):
        d=copy.deepcopy(d);changes=[]
        new=[r for r in d['items'] if r.get('number_kind') in ('new_preview','reference_only') and integer(r.get('display_number')) is not None]
        # Follow the page's established order; preserve all physical associations.
        new.sort(key=lambda r:(integer(r['display_number']),str(r['id'])))
        before=nxt
        for r in new:
            old=r['display_number'];r['display_number']=str(nxt);occupied.add(nxt);nxt+=1
            while nxt in occupied:nxt+=1
            if str(old)!=r['display_number']:changes.append({'id':r['id'],'before':old,'after':r['display_number']})
        d['document_number_changes']=changes
        d['document_numbering']={'version':'H019','policy':policy,'original_max':original_max,'start':before,'next':nxt,'page':page,'changed':len(changes),'source':'existing_final_preview'}
        output.append((page,d))
    return output

def draw_preview(d,image):
    """Reconstruct generated marks on unmodified original pixels. No relocalization."""
    canvas=image.copy();draw=ImageDraw.Draw(canvas);color=(195,28,34)
    for r in d['items']:
        if r.get('number_kind')!='new_preview':continue
        m=r.get('bubble') or {}
        x,y=m['center_px'];rad=m['radius_px'];label=str(r['display_number'])
        a,end=m['leader_start_px'],m['leader_end_px']
        stroke=max(2,round(rad*.075))
        size=max(8,round(rad*1.2));f=bubble.font(size)
        tb=draw.textbbox((0,0),label,font=f)
        while size>8 and tb[2]-tb[0]>2*rad-6:
            size-=1;f=bubble.font(size);tb=draw.textbbox((0,0),label,font=f)
        draw.line([tuple(a),tuple(end)],fill=color,width=stroke)
        draw.ellipse((x-rad,y-rad,x+rad,y+rad),fill='white',outline=color,width=stroke)
        draw.text((x-(tb[0]+tb[2])/2,y-(tb[1]+tb[3])/2),label,font=f,fill=color)
    return canvas

def page_preview(final,fp,image,reserved,page,start=None):
    """Shared single-page preview; batch later reconciles entire PDFs."""
    fp=Path(fp)
    _,d=allocate([(page,final,reserved)],minimum=start or 1,policy='page_fill_gaps' if start is None else 'explicit_start_fill_gaps')[0]
    if d['document_number_changes']:
        with tempfile.TemporaryDirectory(prefix='h019_page_',dir=fp.parent) as work:
            with Image.open(fp/'check.png') as im:check=im.copy()
            temp=bubble.write(d,draw_preview(d,image),check,Path(work))
            for name in FILES:
                if name!='check.png':shutil.copyfile(temp/name,fp/name)
    else:save(fp/'result.json',d)
    save(fp/'document_numbering.json',{'allocation':d['document_numbering'],'changes':d['document_number_changes']})
    return d

def reconcile(base,rows,*,complete_only=True):
    """Batch-only: per-document finalization after all workers stop.
    Partial documents retain explicitly page-local results, no pretend global sequence.
    """
    from collections import defaultdict
    import web
    base=Path(base);docs=defaultdict(list);reports=[]
    for r in rows:
        docs[r['source']].append(r)
    for source,rr in docs.items():
        n=int(rr[0].get('page_count') or 1)
        if n<=1:continue # already reconciled by pipeline, including web
        good=[r for r in rr if r.get('status')=='preview_complete']
        if len(good)!=n or {int(r['page']) for r in good}!=set(range(1,n+1)):
            msg='未完成全部页，当前只提供页内编号；整份图纸编号尚未统一。'
            for r in good:r.setdefault('warnings',[]).append(msg)
            reports.append({'source':source,'status':'partial_page_local','pages':len(good)})
            continue
        pages=[];paths={}
        for r in good:
            folder=base/'jobs'/r['job'];m=read(folder/'summary.json');root=Path(m['final_dir']).parent.parent
            d=read(folder/'result.json');req=read(folder/'request.json')
            if root.parent.resolve()!=(folder/'pipeline').resolve():raise ValueError('编号重绘路径不匹配')
            ip=root/'page.png'
            if not ip.is_file() or (d.get('image_sha256') and hashlib.sha256(ip.read_bytes()).hexdigest()!=d['image_sha256']):raise ValueError('原图校验失败，不能重绘')
            rs=read(root/'number'/'result.json').get('reserved_numbers',[]) if (root/'number'/'result.json').is_file() else []
            rs=list(rs)+list((m.get('number_finish_h003') or {}).get('reserved',[]))
            paths[int(r['page'])]=(r,folder,m,root,ip,req.get('source_sha256'))
            pages.append((int(r['page']),d,rs))
        if len({v[-1] for v in paths.values()})!=1:raise ValueError('跨页源图身份不一致')
        assigned=allocate(pages)
        # Prepare complete files first. Existing preview and paid output are retained
        # until every page has been successfully rendered.
        with tempfile.TemporaryDirectory(prefix='h019_',dir=base) as work:
            staged=[]
            for page,d in assigned:
                r,folder,m,root,ip,_=paths[page];final=Path(m['final_dir'])
                temp=None
                if d['document_number_changes']:
                    with Image.open(ip) as im:canvas=draw_preview(d,im.convert('RGB'))
                    with Image.open(folder/'check.png') as im:check=im.copy()
                    temp=bubble.write(d,canvas,check,Path(work)/str(page))
                m['new_number_allocation']=d['document_numbering']
                view=web.response_data(copy.deepcopy(d),m)
                staged.append((page,d,r,folder,m,root,final,temp,view))
            for page,d,r,folder,m,root,final,temp,view in staged:
                if temp is not None:
                    for name in FILES:
                        if name=='check.png':continue # unchanged location check
                        shutil.copyfile(temp/name,folder/name)
                        shutil.copyfile(temp/name,final/name)
                else:
                    save(folder/'result.json',d);save(final/'result.json',d)
                save(folder/'web_view.json',view);save(folder/'summary.json',m)
                runtime=read(root/'summary.json');runtime['new_number_allocation']=d['document_numbering'];save(root/'summary.json',runtime)
                save(root/'document_numbering.json',{'allocation':d['document_numbering'],'changes':d['document_number_changes']})
                save(final/'document_numbering.json',{'allocation':d['document_numbering'],'changes':d['document_number_changes']})
                try:
                    import stage_debug
                    if d['document_number_changes']:stage_debug.generate(root,final=d,manifest=runtime)
                except Exception as exc:r.setdefault('warnings',[]).append('统一编号后中间视图未刷新：'+type(exc).__name__)
                r['number_allocation']=d['document_numbering']
        reports.append({'source':source,'status':'completed','pages':n,'original_max':assigned[0][1]['document_numbering']['original_max'],'next':assigned[-1][1]['document_numbering']['next'],'changed':sum(len(d['document_number_changes']) for _,d in assigned)})
    return reports
