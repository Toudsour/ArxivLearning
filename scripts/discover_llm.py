#!/usr/bin/env python3
"""Save primary-source discovery evidence; no model inference API is used."""
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'LLM' / '_sources'
NS = {'a': 'http://www.w3.org/2005/Atom'}

def fetch(name, url):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    result = subprocess.run(['curl', '-f', '-sS', '-L', '--retry', '2',
                             '--retry-delay', '3', '--connect-timeout', '15',
                             '--max-time', '75', url], capture_output=True)
    record = {'url': url, 'fetched_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'ok': result.returncode == 0}
    if result.returncode == 0:
        path.write_bytes(result.stdout)
        record['sha256'] = hashlib.sha256(result.stdout).hexdigest()
    else:
        record['error'] = result.stderr.decode(errors='replace')[-1000:]
    path.with_name(path.name + '.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record

def entries(path):
    r = ET.parse(path).getroot()
    result = []
    for e in r.findall('a:entry', NS):
        item = {k: ' '.join(e.findtext('a:' + k, '', NS).split())
                for k in ('id', 'title', 'published', 'updated', 'summary')}
        item['authors'] = [a.findtext('a:name', '', NS) for a in e.findall('a:author', NS)]
        result.append(item)
    return result

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['arxiv', 'sites'])
    args = p.parse_args()
    if args.mode == 'arxiv':
        all_entries = {}
        for term in ['DeepSeek', 'Qwen', 'GLM', 'Hunyuan', 'Gemini', 'Gemma', 'Llama', 'Mistral', 'Mixtral', 'gpt-oss', 'MiMo', 'MiniMax', 'Kimi']:
            q = urllib.parse.urlencode({'search_query': 'ti:' + term, 'start': 0,
                                       'max_results': 100, 'sortBy': 'relevance'})
            name = 'arxiv-' + term + '.xml'
            result = fetch(name, 'https://export.arxiv.org/api/query?' + q)
            if result['ok']:
                try:
                    data = entries(OUT / name)
                    all_entries[term] = data
                    print(term, len(data), flush=True)
                except ET.ParseError as exc:
                    print(term, str(exc), flush=True)
            else:
                print(term, result.get('error'), flush=True)
            time.sleep(3.1)
        (OUT / 'arxiv-candidates.json').write_text(json.dumps(all_entries, ensure_ascii=False, indent=2))
    else:
        sites = {
            'openrouter-rankings.html': 'https://openrouter.ai/rankings',
            'openai-sitemap.xml': 'https://openai.com/sitemap.xml',
            'openai-models.html': 'https://developers.openai.com/api/docs/models',
            'anthropic-sitemap.xml': 'https://www.anthropic.com/sitemap.xml',
            'anthropic-models.html': 'https://www.anthropic.com/claude',
            'anthropic-cards.html': 'https://www.anthropic.com/system-cards',
            'google-cards.html': 'https://deepmind.google/models/model-cards/',
            'google-sitemap.xml': 'https://deepmind.google/sitemap.xml',
            'qwen-research.html': 'https://qwen.ai/research',
            'qwen-repo.md': 'https://raw.githubusercontent.com/QwenLM/Qwen3/main/README.md',
            'deepseek-repos.json': 'https://api.github.com/orgs/deepseek-ai/repos?per_page=100',
            'tencent-repos.json': 'https://api.github.com/orgs/Tencent-Hunyuan/repos?per_page=100',
            'glm-repos.json': 'https://api.github.com/orgs/zai-org/repos?per_page=100',
            'glm-blog.html': 'https://z.ai/blog',
            'meta-llama.md': 'https://raw.githubusercontent.com/meta-llama/llama-models/main/README.md',
            'meta-sitemap.xml': 'https://ai.meta.com/sitemap.xml',
            'mistral-sitemap.xml': 'https://mistral.ai/sitemap.xml',
            'mistral-news.html': 'https://mistral.ai/news',
            'moonshot-repos.json': 'https://api.github.com/orgs/MoonshotAI/repos?per_page=100',
            'kimi-blog.html': 'https://www.kimi.com/en/blog/',
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fetch, name, url): name for name, url in sites.items()}
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                print(futures[future], result['ok'], result.get('error', ''), flush=True)

if __name__ == '__main__':
    main()
