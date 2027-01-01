# -*- coding: utf-8 -*-
"""Local Qwen4-Max setup; no network unless --probe is explicitly requested."""
import argparse, getpass, os, sys, tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.error import HTTPError
ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'.env'
KEYS=('DASHSCOPE_API_KEY','AI_BASE_URL','AI_MODEL')
DEFAULT_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
DEFAULT_MODEL='qwen4-max'

def read_values():
    values={}
    try:
        for line in CONFIG.read_text(encoding='utf-8-sig').splitlines():
            k,sep,v=line.strip().partition('=')
            if sep and k.strip() in KEYS:values[k.strip()]=v.strip().strip('"').strip("'")
    except FileNotFoundError:pass
    return values

def effective():
    v=read_values()
    v.update({k:os.environ[k] for k in KEYS if k in os.environ})
    return v

def valid_url(url):
    try:
        p=urlsplit(url)
        return p.scheme=='https' and bool(p.hostname) and not (p.username or p.password or p.query or p.fragment) and not any(ch.isspace() for ch in url)
    except ValueError:return False

def check():
    v=effective()
    print('API_KEY:',bool(v.get(KEYS[0])))
    print('MODEL:', v.get(KEYS[2]) or '未配置')
    print('HTTPS 接口格式:', valid_url(v.get(KEYS[1],DEFAULT_URL)))
    print('配置文件:', '存在' if CONFIG.is_file() else '不存在')
    if any(k in os.environ for k in KEYS):
        print('提醒：当前终端的同名环境变量优先于 .env。')
    return bool(v.get(KEYS[0]) and v.get(KEYS[2]) and valid_url(v.get(KEYS[1],DEFAULT_URL)))

def write_config(v):
    # Preserve comments and unrelated settings; replace only our keys.
    old=CONFIG.read_text(encoding='utf-8-sig').splitlines() if CONFIG.exists() else []
    lines=[line for line in old if line.strip().partition('=')[0].strip() not in KEYS]
    lines.extend(k+'='+v[k] for k in KEYS)
    fd,name=tempfile.mkstemp(prefix='.env-',dir=ROOT)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
        os.replace(name,CONFIG)
    finally:
        if os.path.exists(name):os.unlink(name)

def setup():
    if CONFIG.exists() and input('已有 .env，是否修改其中这3项模型配置？(y/N): ').strip().lower()!='y':
        print('没有修改配置。')
        return
    old=read_values()
    url=input('API地址（回车使用原配置或阿里云北京默认地址）: ').strip() or old.get(KEYS[1]) or DEFAULT_URL
    if not valid_url(url):
        print('地址格式无效：请使用HTTPS兼容接口，不带凭据或查询参数。');return
    model=input('模型名（回车使用 qwen4-max）: ').strip() or DEFAULT_MODEL
    if not model or any(ch.isspace() or ch in "'\"=" for ch in model):
        print('模型名格式无效。');return
    key=getpass.getpass('粘贴自己的 API Key（输入不显示，回车保留已有密钥）: ').strip() or old.get(KEYS[0],'')
    if not key or any(ch.isspace() or ch in "'\"" for ch in key):
        print('密钥为空或格式无效，没有写入配置。');return
    write_config({KEYS[0]:key,KEYS[1]:url,KEYS[2]:model})
    print('已保存本机 .env。请勿上传该文件。未调用API。')
    check()

def probe():
    if not check():print('配置未就绪，先运行 python setup_ai.py');return 2
    if input('将发送一张程序生成的纯色小图，发起一次可能付费的API请求；不包含实际图纸。继续？(y/N): ').strip().lower()!='y':return 0
    try:
        import base64,io
        from PIL import Image
        from hybrid_assist import settings,request,completion_limits
        cfg=settings()
        b=io.BytesIO();Image.new('RGB',(128,128),(255,0,0)).save(b,'PNG')
        payload={'model':cfg['model'],**completion_limits(cfg['model'],32),'temperature':0,
                 'messages':[{'role':'user','content':[{'type':'text','text':'图片的主要颜色是什么？只回答颜色名称。'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()}}]}]}
        result=request(cfg,payload)
        answer=result['choices'][0]['message']['content']
        correct=isinstance(answer,str) and ('红' in answer or answer.strip().lower() in ('red','red.'))
        print('视觉响应验证:', '通过（识别到红色）' if correct else '未通过（响应未确认红色）')
        usage=result.get('usage') or {}
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            value=usage.get(k)
            print(k, value if type(value) is int else '未返回')
        return 0 if correct else 3
    except HTTPError as e:
        print('请求失败 HTTP',e.code,'；请确认模型权限、接口地域、API Key和账户额度。');return 4
    except Exception as e:
        print('请求失败:',type(e).__name__,'；请确认网络、依赖和接口配置。');return 4

if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--probe',action='store_true')
    a=p.parse_args()
    try:
        if a.check:sys.exit(0 if check() else 2)
        if a.probe:sys.exit(probe())
        setup()
    except (KeyboardInterrupt,EOFError):print('\n已取消。');sys.exit(1)
