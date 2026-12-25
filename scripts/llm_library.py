#!/usr/bin/env python3
"""Reproducible, resumable primary-source LLM research archive (stdlib + curl)."""
from __future__ import annotations
import argparse
import datetime as dt
import gzip
import hashlib
from html import unescape, escape
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'LLM'
CUTOFF = '2026-12-25'
NS = {'a': 'http://www.w3.org/2005/Atom'}
STATUS = {'source':'LaTeX 源码', 'pdf':'仅 PDF', 'html':'官方 HTML', 'pending':'待补'}

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

class FetchError(Exception):
    def __init__(self, message, kind='network_error', status=0):
        super().__init__(message)
        self.kind, self.status = kind, status

class Client:
    def __init__(self, delay=3.1):
        self.delay = delay
        self.last = {}
        self.events = []

    def get(self, url):
        host = urllib.parse.urlsplit(url).hostname or ''
        if not url.startswith('https://'):
            raise FetchError('Only HTTPS primary-source URLs are supported', 'invalid_url')
        # arXiv API / source hosts share a rate limit.
        key = 'arxiv' if host.endswith('arxiv.org') else host
        time.sleep(max(0, self.delay - (time.monotonic() - self.last.get(key, 0))))
        self.last[key] = time.monotonic()
        with tempfile.TemporaryDirectory(prefix='llm-fetch-') as td:
            out = Path(td)/'body'
            base_cmd = ['curl','-sS','-L','--retry','2','--retry-delay','3','--retry-all-errors','--retry-max-time','55',
                        '--connect-timeout','10','--max-time','40',
                        '--proto','=https','--proto-redir','=https',
                        '-o',str(out),'-w','%{http_code}\n%{url_effective}\n%{content_type}',url]
            p = subprocess.run(base_cmd, capture_output=True, text=True)
            if p.returncode == 35:
                p = subprocess.run(['curl','--http1.1']+base_cmd[1:], capture_output=True, text=True)
            fields = p.stdout.splitlines()
            code = int(fields[0]) if fields and fields[0].isdigit() else 0
            event = {'url':url,'fetched_at':now(),'http_status':code,
                     'final_url':fields[1] if len(fields)>1 else url,
                     'content_type':fields[2] if len(fields)>2 else ''}
            self.events.append(event)
            if p.returncode or code != 200:
                kind = 'network_error' if p.returncode else 'access_restricted' if code in (401,403,429) else 'not_found' if code in (404,410) else 'network_error'
                event['error'] = p.stderr.strip() or ('HTTP '+str(code))
                event['error_kind'] = kind
                raise FetchError(event['error'],kind,code)
            return out.read_bytes(), event

class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]; self.meta={}; self.times=[]; self.text=[]
        self.hidden=0; self.title=False; self.titles=[]; self.anchor=None
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag in ('script','style'):self.hidden+=1
        if tag=='title':self.title=True
        if tag=='meta':self.meta[a.get('property',a.get('name',''))]=a.get('content','')
        if tag=='time':self.times.append(a.get('datetime',''))
        if tag=='a' and a.get('href'):
            self.anchor=[a['href'],''];self.links.append(self.anchor)
    def handle_endtag(self,tag):
        if tag in ('script','style'):self.hidden=max(0,self.hidden-1)
        if tag=='title':self.title=False
        if tag=='a':self.anchor=None
    def handle_data(self,data):
        if self.title:self.titles.append(data)
        if not self.hidden:
            self.text.append(data)
            if self.anchor is not None:self.anchor[1]+=data

def parse_page(data):
    if data.startswith(b'\x1f\x8b'):
        data=gzip.decompress(data)
    s=data.decode('utf-8',errors='replace')
    if not re.search(r'<(?:!doctype\s+html|html|head|body)\b',s,re.I):
        raise FetchError('Response is not HTML','invalid_content')
    p=PageParser();p.feed(s)
    title=' '.join(p.titles).strip()
    if re.search(r'Just a moment|Access Denied|Attention Required|404.*Not Found|Page Not Found',title,re.I):
        raise FetchError('Challenge/error HTML: '+title,'access_restricted')
    body=' '.join(' '.join(p.text).split())
    if len(body)<120:
        raise FetchError('HTML contains no readable article body (possibly JS shell)','invalid_content')
    return s,p,body

def page_date(s,p,body):
    candidates=[p.meta.get(k,'') for k in ('article:published_time','date','datePublished','pubdate')]
    candidates+=re.findall(r'datePublished[^:]*:[^0-9]*(20[0-9]{2}-[0-9]{2}-[0-9]{2})',unescape(s))
    candidates+=p.times
    for value in candidates:
        m=re.match(r'(20\d{2}-\d{2}-\d{2})',value)
        if m:return m[1]
    m=re.search(r'\bPublished\s+([A-Za-z]+\s+\d{1,2},?\s+20\d{2})',body)
    if m:
        for fmt in ('%B %d, %Y','%b %d, %Y','%B %d %Y','%b %d %Y'):
            try:return dt.datetime.strptime(m[1],fmt).date().isoformat()
            except ValueError:pass
    # Visible English dates on official announcement pages.
    for pattern,fmt in [(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}, 20\d{2}\b','%b %d, %Y'),
                        (r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, 20\d{2}\b','%B %d, %Y'),
                        (r'\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) 20\d{2}\b','%d %B %Y')]:
        m=re.search(pattern,body)
        if m:return dt.datetime.strptime(m[0],fmt).date().isoformat()
    return None

def unpack_source(data,destination):
    """Extract regular files only, rejecting traversal, links and archive bombs."""
    if data.startswith(b'%PDF-'):return 'pdf'
    destination.mkdir(parents=True,exist_ok=True)
    try:
        archive=tarfile.open(fileobj=io.BytesIO(data),mode='r:*')
    except tarfile.ReadError:
        if data.startswith(b'\x1f\x8b'):
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
                plain=f.read(100*1024*1024+1)
            if len(plain)>100*1024*1024:raise ValueError('Oversized gzip source')
        else:plain=data
        if plain.startswith(b'%PDF-'):return 'pdf'
        if not re.search(rb'\\(?:documentclass|documentstyle|begin\s*\{document\})',plain):
            raise ValueError('Response does not contain a LaTeX source archive')
        (destination/'main.tex').write_bytes(plain)
        return 'source'
    with archive:
        members=archive.getmembers()
        if len(members)>20000 or sum(m.size for m in members)>2*1024**3:
            raise ValueError('Archive exceeds extraction limits')
        for m in members:
            path=PurePosixPath(m.name)
            if path.is_absolute() or '..' in path.parts or '\\' in m.name or not (m.isfile() or m.isdir()):
                raise ValueError('Unsafe archive member: '+m.name)
        for m in members:
            target=destination.joinpath(*PurePosixPath(m.name).parts)
            if m.isdir():target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(m) as src,target.open('wb') as out:shutil.copyfileobj(src,out)
    if not any(p.suffix.lower()=='.tex' for p in destination.rglob('*')):
        raise ValueError('Archive has no .tex files')
    if not any(re.search(rb'\\(?:documentclass|documentstyle|begin\s*\{document\})',p.read_bytes())
               for p in destination.rglob('*') if p.suffix.lower()=='.tex'):
        raise ValueError('Archive contains no identifiable LaTeX entrypoint')
    return 'source'

def valid_pdf(data):
    return data.startswith(b'%PDF-') and b'%%EOF' in data[-4096:]

def arxiv_entry(data):
    root=ET.fromstring(data)
    e=root.find('a:entry',NS)
    if e is None or '/abs/' not in e.findtext('a:id','',NS):raise ValueError('Invalid arXiv metadata')
    result={k:' '.join(e.findtext('a:'+k,'',NS).split()) for k in ('id','title','published','updated','summary')}
    result['authors']=[a.findtext('a:name','',NS) for a in e.findall('a:author',NS)]
    result['license']=e.findtext('{http://arxiv.org/schemas/atom}license','')
    return result

def cached_arxiv(identifier):
    for file in (LIB/'_sources').glob('arxiv-*.xml'):
        try:root=ET.parse(file).getroot()
        except ET.ParseError:continue
        for e in root.findall('a:entry',NS):
            if re.search('/'+re.escape(identifier)+r'v\d+$',e.findtext('a:id','',NS)):
                wrapper=ET.Element('{http://www.w3.org/2005/Atom}feed');wrapper.append(e)
                return arxiv_entry(ET.tostring(wrapper)),file.relative_to(LIB).as_posix()
    return None,None

def matches_file(path, record):
    if not path.is_file():
        return False
    size = path.stat().st_size
    expected = record.get('bytes', size)
    if size == expected:
        return digest(path) == record['sha256']
    # Git for Windows may expand LF to CRLF in a checkout. Only accept a
    # reconstruction that matches both the archived length and SHA-256.
    if os.linesep != '\r\n' or not expected < size <= 2 * expected:
        return False
    data = path.read_bytes()
    if b'\0' in data:
        return False
    original = data.replace(b'\r\n', b'\n')
    return len(original) == expected and hashlib.sha256(original).hexdigest() == record['sha256']

def verified(path,meta):
    return meta.get('status') in ('source','pdf','html') and bool(meta.get('files')) and all(
        matches_file(path/f['path'], f) for f in meta['files'])

def make_readme(m):
    links='\n'.join('- '+u for u in dict.fromkeys(m.get('urls',[])))
    note=m.get('availability_note','')
    if m.get('date_note'):note+='\n\n日期说明：'+m['date_note']
    if m.get('html_representation'):note+='\n\nHTML 保存方式：'+m['html_representation']
    if m.get('scope_note'):note+='\n\n报告范围：'+m['scope_note']
    if m.get('related_report'):note+='\n\n共享/关联报告：arXiv:'+m['related_report']+'（见总索引，不重复下载）。'
    errors='\n'.join('- '+e.get('error','') for e in m.get('fetch_log',[]) if e.get('error'))
    return (f"# {m['model']}\n\n{m.get('title',m['model'])}\n\n"
            f"- 系列：{m['family']}\n- 日期：{m['date']}（{m.get('date_basis','')}）\n"
            f"- 状态：{STATUS[m['status']]}\n- 修订版：{m.get('version','官方页面/报告')}\n"
            f"- 抓取时间：{m['fetched_at']}\n- 覆盖模型：{'、'.join(m.get('models',[m['model']]))}\n\n"
            f"{note}\n\n## 来源\n\n{links}\n\n"
            + (f"## 待补说明\n\n{m.get('error','')}\n\n{errors}\n" if m['status']=='pending' else '')
            + '\n文件完整性与原始 URL 见 `metadata.json`。资料版权与许可归原作者；本目录不另行授权原始资料。\n')

def refresh_verified():
    """Apply reviewed labels/dates to verified bytes without downloading again."""
    items={m['key']:m for m in json.loads((LIB/'catalog.json').read_bytes())['included']}
    transport=('arxiv','page_url','pdf_url','article_api','token_url','cached_page','cached_pdf','discover_pdf','attachments')
    refreshed=0
    for p in list(LIB.glob('*/*/metadata.json')):
        old=json.loads(p.read_bytes());item=items.get(old['key'])
        if not item or not verified(p.parent,old):continue
        definition=old.get('definition',old)
        if any(definition.get(k)!=item.get(k) for k in transport):continue
        m=dict(old);m.update(item);m['definition']=item
        target=LIB/m['family']/(m['date']+'. '+m['model'])
        if target!=p.parent:
            if target.exists():raise ValueError('Destination exists: '+str(target))
            p.parent.rename(target)
        m['directory']=target.relative_to(LIB).as_posix()
        dump(target/'metadata.json',m);(target/'README.md').write_text(make_readme(m),encoding='utf-8');refreshed+=1
    return refreshed

def download(item,client,retry=False):
    # Find stable identity before resolving dates; changing dates must not create duplicates.
    old=None; old_meta=None
    for p in (LIB/item['family']).glob('*/metadata.json'):
        m=json.loads(p.read_bytes())
        if m.get('key')==item['key']:
            old=p.parent
            old_meta=m
            if verified(old,m) and (m.get('definition')==item or all(m.get(k)==v for k,v in item.items())):return m,True
            break
    m=dict(item);m.update(status='pending',fetched_at=now(),cutoff=CUTOFF,fetch_log=[],files=[],definition=item)
    m['urls']=list(dict.fromkeys([item.get('page_url',''),item.get('pdf_url',''),
                               item.get('original_announcement_url',''),item.get('announcement_url',''),
                               'https://arxiv.org/abs/'+item['arxiv'] if item.get('arxiv') else '']))
    m['urls']=[u for u in m['urls'] if u]
    start=len(client.events)
    staging=Path(tempfile.mkdtemp(prefix='llm-stage-'))
    try:
        if item.get('arxiv'):
            aid=item['arxiv'];entry,evidence=cached_arxiv(aid)
            if entry is None:
                data,event=client.get('https://export.arxiv.org/api/query?id_list='+aid)
                (LIB/'_sources').mkdir(parents=True,exist_ok=True)
                (LIB/'_sources'/('arxiv-id-'+aid+'.xml')).write_bytes(data)
                entry=arxiv_entry(data);evidence='_sources/arxiv-id-'+aid+'.xml'
            if entry['published'][:10]>CUTOFF:raise ValueError('First publication is after cutoff')
            version=entry['id'].rsplit('/',1)[-1]
            while entry['updated'][:10]>CUTOFF:
                number=int(version.rsplit('v',1)[1])-1
                if number<1:raise ValueError('No version at cutoff')
                data,event=client.get('https://export.arxiv.org/api/query?id_list='+aid+'v'+str(number))
                previous=version
                entry=arxiv_entry(data);version=entry['id'].rsplit('/',1)[-1]
                if previous==version:raise ValueError('arXiv did not resolve requested historical version')
            m.update(title=entry['title'],date=entry['published'][:10],date_basis='论文首次提交 arXiv',
                     updated=entry['updated'],version=version,authors=entry['authors'],
                     license=entry.get('license',''),metadata_evidence=evidence)
            if item.get('first_public_date'):
                m.update(date=item['first_public_date'],date_basis=item['first_public_date_basis'])
            source=None;unavailable=False;source_error=None
            for host in ('export.arxiv.org','arxiv.org'):
                try:
                    source,event=client.get('https://'+host+'/src/'+version)
                    break
                except FetchError as exc:
                    source_error=exc
                    if exc.status in (404,410):unavailable=True;break
            if source is None and not unavailable:raise source_error
            if source is not None:
                kind=unpack_source(source,staging/'source')
                if kind=='source':
                    extension='.tar.gz' if source.startswith(b'\x1f\x8b') else '.tar' if tarfile.is_tarfile(io.BytesIO(source)) else '.tex'
                    (staging/('source'+extension)).write_bytes(source)
                    m.update(status='source',availability_note='已获取官方 LaTeX 源码及完整包内资源；不额外下载论文 PDF。')
                else:
                    pdf=gzip.decompress(source) if source.startswith(b'\x1f\x8b') else source
                    if not valid_pdf(pdf):raise ValueError('Incomplete source-endpoint PDF')
                    (staging/'paper.pdf').write_bytes(pdf)
                    shutil.rmtree(staging/'source',ignore_errors=True)
                    m.update(status='pdf',availability_note='arXiv 源码端点实际返回 PDF，未提供 LaTeX 源码。')
            else:
                data,event=client.get('https://export.arxiv.org/pdf/'+version)
                if not valid_pdf(data):raise ValueError('Invalid PDF')
                (staging/'paper.pdf').write_bytes(data)
                m.update(status='pdf',availability_note='arXiv 源码端点返回 404/410；保留官方 PDF。')
        else:
            page_data=None;pdf_url=item.get('pdf_url');page=None
            if item.get('page_url'):
                try:
                    if item.get('article_api'):
                        raw,event=client.get(item['article_api'])
                        article=json.loads(raw)['data']
                        page_data=article['content'].encode()
                        (staging/'article.json').write_bytes(raw)
                        m['urls'].append(item['article_api'])
                        m.setdefault('date',article['extra']['date'][:10])
                    elif item.get('token_url'):
                        shell,event=client.get(item['page_url'])
                        raw,event=client.get(item['token_url'])
                        tokens=json.loads(raw)
                        if not isinstance(tokens,list):raise ValueError('Invalid official article tokens')
                        markdown=''.join(t.get('raw','') for t in tokens)
                        if len(markdown)<200:raise ValueError('Article body missing')
                        (staging/'original-page.html').write_bytes(shell)
                        (staging/'article-tokens.json').write_bytes(raw)
                        (staging/'article.md').write_text(markdown,encoding='utf-8',newline='\n')
                        page_data=('<!doctype html><html><head><meta charset="utf-8"><title>'+escape(item['model'])+'</title></head><body><h1>'+escape(item['model'])+'</h1><p>官方正文的本地文本呈现；原始页面与文章 token 同目录保存。</p><pre style="white-space:pre-wrap">'+escape(markdown)+'</pre></body></html>').encode()
                        m['urls'].append(item['token_url'])
                        m['html_representation']='Local readable rendering of official article tokens; original shell preserved'
                    elif item.get('cached_page'):
                        page_data=(LIB/item['cached_page']).read_bytes()
                        event={'final_url':item['page_url'],'cache_evidence':item['cached_page']}
                    else:
                        cached_hash=next((f['sha256'] for f in (old_meta or {}).get('files',[]) if f['path']=='page.html'),None)
                        if old and (old/'page.html').exists() and old_meta.get('page_url')==item['page_url'] and cached_hash and digest(old/'page.html')==cached_hash:
                            page_data=(old/'page.html').read_bytes()
                            event={'final_url':item['page_url'],'previous_fetch':old_meta.get('fetched_at')}
                        else:page_data,event=client.get(item['page_url'])
                except FetchError:
                    if not (pdf_url and item.get('date')):raise
                    page_data=None
                if page_data is None:
                    pass
                elif valid_pdf(page_data):
                    pdf_url=item['page_url'];page_data=None
                else:
                    if page_data.startswith(b'\x1f\x8b'):
                        page_data=gzip.decompress(page_data)
                    s,page,body=parse_page(page_data)
                    m['page_title']=' '.join(page.titles)
                    detected=page_date(s,page,body)
                    if not m.get('date') and detected:m['date']=detected
                    m['detected_page_date']=detected
                    if not pdf_url and item.get('discover_pdf',True):
                        candidates=[urllib.parse.urljoin(event['final_url'],u).split('#')[0] for u,label in page.links
                                    if re.search(r'\.pdf(?:[?#]|$)',u,re.I) and re.search(r'^(?:View PDF|Read (?:the )?(?:System Card|Model Card|Paper|Report)|Paper|Technical Report|System Card|Model Card)',label.strip(),re.I)]
                        candidates=[u.replace('/blob/','/raw/') if 'github.com/' in u else u for u in candidates]
                        if candidates:pdf_url=candidates[0]
                    (staging/'page.html').write_bytes(page_data)
            if pdf_url:
                # Download explicitly to retain PDF validation and URL evidence.
                if item.get('cached_pdf'):
                    data=(LIB/item['cached_pdf']).read_bytes()
                    event={'final_url':pdf_url,'cache_evidence':item['cached_pdf']}
                else:data,event=client.get(pdf_url)
                if not valid_pdf(data):raise ValueError('Official report URL did not return a complete PDF')
                (staging/'paper.pdf').write_bytes(data)
                if pdf_url not in m['urls']:m['urls'].append(pdf_url)
                m.update(status='pdf',availability_note=item.get('availability_note','官方发布页提供 PDF 报告；在已核对的官方报告入口未发现公开 LaTeX 源码链接。'))
            elif page_data:
                m.update(status='html',availability_note=item.get('availability_note','已保存官方介绍页；在已核对的官方入口及系列论文候选中未找到对应公开论文。'))
            else:raise ValueError('No downloadable primary-source artifact')
            for attachment in item.get('attachments',[]):
                if attachment.get('cached_file'):
                    data=(LIB/attachment['cached_file']).read_bytes()
                else:data,_=client.get(attachment['url'])
                parse_page(data)
                (staging/attachment['filename']).write_bytes(data)
                m['urls'].append(attachment['url'])
            m.setdefault('title',m.get('page_title',m['model']))
            m.setdefault('date_basis','官方报告/介绍页发布日期')
        if not m.get('date'):raise ValueError('Publication date could not be verified; candidate retained for review')
        if m['date']>CUTOFF:raise ValueError('Publication date after cutoff')
    except (FetchError,ValueError,ET.ParseError,OSError) as exc:
        m.update(status='pending',error=str(exc),error_kind=getattr(exc,'kind','validation_error'))
    m['fetch_log']=client.events[start:]
    # Unknown dates remain in the candidate ledger; never invent YYYY-MM-DD.
    if not m.get('date'):
        dump(LIB/'_sources'/'unresolved'/ (item['key']+'.json'),m)
        shutil.rmtree(staging);return m,False
    path=LIB/m['family']/(m['date']+'. '+m['model'])
    path.mkdir(parents=True,exist_ok=True)
    if old and old!=path:
        if list(path.iterdir()):raise ValueError('Target directory already populated')
        path.rmdir();old.rename(path)
    if m['status']=='source':
        for stale in ('paper.pdf','page.html','article.json'):
            sp=path/stale
            if sp.is_file():sp.unlink()
    for f in staging.iterdir():
        dest=path/f.name
        if dest.is_dir():shutil.rmtree(dest)
        shutil.move(str(f),str(dest))
    shutil.rmtree(staging)
    (path/'source.url').write_text('\n'.join(dict.fromkeys(m['urls']))+'\n',encoding='utf-8',newline='\n')
    m['files']=[{'path':f.relative_to(path).as_posix(),'bytes':f.stat().st_size,'sha256':digest(f)}
                for f in sorted(path.rglob('*')) if f.is_file() and f.name not in ('metadata.json','README.md')]
    m['directory']=path.relative_to(LIB).as_posix()
    dump(path/'metadata.json',m);(path/'README.md').write_text(make_readme(m),encoding='utf-8')
    unresolved=LIB/'_sources'/'unresolved'/(item['key']+'.json')
    if unresolved.exists():unresolved.unlink()
    return m,False

def index():
    records=[json.loads(p.read_bytes()) for p in LIB.glob('*/*/metadata.json')]
    unresolved=[json.loads(p.read_bytes()) for p in (LIB/'_sources'/'unresolved').glob('*.json')]
    catalog=json.loads((LIB/'catalog.json').read_bytes())['included']
    recorded={m['key'] for m in records+unresolved}
    unresolved.extend(dict(m,status='pending',error_kind='not_attempted',error='尚未获取')
                      for m in catalog if m['key'] not in recorded)
    records.sort(key=lambda m:(m['date'],m['family'],m['model']))
    counts={s:sum(m['status']==s for m in records+unresolved) for s in STATUS}
    family_count=len({m['family'] for m in records})
    dump(LIB/'index.json',{'cutoff':CUTOFF,'generated_at':now(),'counts':counts,'entries':records,'unresolved':unresolved})
    intro=(f'# 主流 LLM 系统资料库\n\n截止日期：**{CUTOFF}**。从 GPT-2 开始，收录主流系列的通用模型主线资料，包括 MiMo、MiniMax 和 Kimi。\n\n'
           '调用量仅决定优先级，不作为硬性排除门槛。首批九家厂商占 OpenRouter 2026-09-07 至 09-13 文本请求的 91.2%；仅代表该平台。'
           '详见 [筛选依据](_sources/selection.md)、[候选清单](catalog.json)、[待补清单](MISSING.md)。\n\n'
           + f'共 **{len(records)}** 项资料、**{family_count}** 个系列。'+'；'.join(STATUS[s]+' **'+str(counts[s])+'**' for s in STATUS)+'。\n\n'
           '优先阅读各目录的 `source/`；原始源码包保留在同目录。仅 PDF 或 HTML 的资料已明确标注。'
           '源码包中的 PDF 图表属于原始资源，并非重复下载的整篇论文。\n\n'
           'HTML 为抓取时快照，未镜像外部资源；历史页面可能包含截止日之后的更新。论文修订版固定至截止日。'
           '本库不提供模型权重；原始资料沿用作者许可。\n\n')
    rows=['| 日期 | 系列 | 模型/报告 | 资料 |','|---|---|---|---|']
    for m in records:
        url=urllib.parse.quote(m['directory']+'/README.md')
        rows.append(f"| {m['date']} | {m['family']} | [{m['model']}]({url}) | {STATUS[m['status']]} |")
    (LIB/'TIMELINE.md').write_text('# 按时间阅读\n\n'+'\n'.join(rows)+'\n',encoding='utf-8')
    text=intro+'[按时间阅读](TIMELINE.md) · [机器可读索引](index.json)\n\n## 按系列阅读\n\n'
    for family in sorted({m['family'] for m in records}):
        text+='### '+family+'\n\n'
        for m in records:
            if m['family']==family:text+=f"- {m['date']} [{m['model']}]({urllib.parse.quote(m['directory']+'/README.md')}) — {STATUS[m['status']]}\n"
        text+='\n'
    text+='## 重新运行\n\n```bash\npython3 scripts/llm_library.py download\npython3 scripts/llm_library.py verify\npython3 -m unittest discover -s tests -v\n```\n\n从工作区根目录执行。已通过校验的条目自动跳过；失败条目自动重试。可用 `--key` 指定单项。\n'
    (LIB/'README.md').write_text(text,encoding='utf-8')
    missing='# 待补清单\n\n'
    pending=[m for m in records+unresolved if m['status']=='pending']
    for m in pending:missing+=f"- **{m['family']} / {m['model']}**：{m.get('error_kind','')}；{m.get('error','')}。来源：{', '.join(m.get('urls',[]))}\n"
    if not pending:missing+='已建档条目无下载失败。收录范围与排除依据见候选清单；不宣称覆盖全市场所有模型。\n'
    replacements=[m for m in records if m.get('original_announcement_url')]
    if replacements:
        missing+='\n## 官方替代页\n\n以下发布页下载受限，已保存同厂商官方技术文档；原公告仍保留链接。\n\n'
        for m in replacements:missing+=f"- **{m['model']}**：[已保存文档]({m['page_url']})；[原公告]({m['original_announcement_url']})。\n"
    provisional=[m for m in records if '未独立核实' in m.get('date_basis','')]
    if provisional:
        missing+='\n## 日期核实限制\n\n'
        for m in provisional:missing+=f"- **{m['model']}**：{m['date_basis']}，目录日期 {m['date']}。\n"
    coverage=LIB/'_sources'/'coverage-limitations.md'
    if coverage.exists():missing+='\n## 历史覆盖说明\n\n'+coverage.read_text(encoding='utf-8').strip()+'\n'
    (LIB/'MISSING.md').write_text(missing,encoding='utf-8')
    return counts

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['download','verify','index','refresh'])
    p.add_argument('--key',action='append');p.add_argument('--delay',type=float,default=3.1)
    p.add_argument('--kind',choices=['paper','page'])
    p.add_argument('--family',action='append')
    p.add_argument('--no-index',action='store_true')
    args=p.parse_args()
    if args.command=='download':
        catalog=json.loads((LIB/'catalog.json').read_bytes());client=Client(args.delay)
        for item in catalog['included']:
            if args.key and item['key'] not in args.key:continue
            if args.family and item['family'] not in args.family:continue
            if args.kind=='paper' and not item.get('arxiv'):continue
            if args.kind=='page' and item.get('arxiv'):continue
            result,skip=download(item,client)
            print(('SKIP' if skip else result['status'].upper()),item['key'],result.get('error',''),flush=True)
        if not args.no_index:print(json.dumps(index(),ensure_ascii=False))
    elif args.command=='index':print(index())
    elif args.command=='refresh':print({'refreshed':refresh_verified()})
    else:
        failures=[];total=0;keys=set();paper_ids=set();pending=[]
        catalog=json.loads((LIB/'catalog.json').read_bytes())['included']
        for path in LIB.glob('*/*/metadata.json'):
            m=json.loads(path.read_bytes());total+=1
            if m['key'] in keys:failures.append('Duplicate key: '+m['key'])
            keys.add(m['key'])
            if path.parent.name!=m['date']+'. '+m['model']:failures.append('Directory mismatch: '+str(path))
            if m['date']>CUTOFF:failures.append('After cutoff: '+str(path))
            if m.get('arxiv'):
                if m['arxiv'] in paper_ids:failures.append('Duplicate report: '+m['arxiv'])
                paper_ids.add(m['arxiv'])
            if m['status']=='pending':pending.append(m['key']);continue
            if not verified(path.parent,m):failures.append(str(path))
            if m['status']=='source' and not list((path.parent/'source').rglob('*.tex')):failures.append(str(path)+' missing tex')
            if m['status']=='pdf' and not valid_pdf((path.parent/'paper.pdf').read_bytes()):failures.append(str(path)+' invalid pdf')
            if m['status']=='html':
                try:parse_page((path.parent/'page.html').read_bytes())
                except FetchError:failures.append(str(path)+' invalid html')
        failures.extend('Missing catalog entry: '+m['key'] for m in catalog if m['key'] not in keys)
        print(json.dumps({'checked':total,'pending':pending,'failures':failures},ensure_ascii=False,indent=2))
        raise SystemExit(bool(failures or pending))

if __name__=='__main__':main()
