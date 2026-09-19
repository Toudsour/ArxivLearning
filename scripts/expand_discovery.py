#!/usr/bin/env python3
import concurrent.futures
import re
import sys
import time
import urllib.parse
from discover_llm import fetch, OUT

jobs = {
 'openai-research.xml':'https://openai.com/sitemap.xml/research/',
 'openai-release.xml':'https://openai.com/sitemap.xml/release/',
 'openai-publication.xml':'https://openai.com/sitemap.xml/publication/',
 'openai-product.xml':'https://openai.com/sitemap.xml/product/',
 'google-blog.xml':'https://deepmind.google/sitemap.xml',
 'glm-repos.json':'https://api.github.com/orgs/zai-org/repos?per_page=100',
 'qwen-blog.xml':'https://qwenlm.github.io/sitemap.xml',
 'qwen-research-api.json':'https://qwen.ai/api/research',
 'qwen-models.json':'https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1&limit=100',
 'meta-llama.md':'https://raw.githubusercontent.com/meta-llama/llama-models/main/README.md',
 'meta-ai-blog.html':'https://ai.meta.com/blog/',
 'mistral-sitemap.xml':'https://mistral.ai/sitemap.xml',
 'deepseek-news.html':'https://api-docs.deepseek.com/updates',
}
for name in ['Hy3-preview','Hy3','Hy4-preview','Hunyuan-A13B','Hunyuan-TurboS3']:
 jobs['repo-'+name+'.md']='https://raw.githubusercontent.com/Tencent-Hunyuan/'+name+'/main/README.md'
if len(sys.argv)>1 and sys.argv[1]=='queries':
 for term in ['DeepSeek','Gemini','Qwen2','Qwen2.5','Qwen3','Qwen3.5','Qwen3.8','Hy3','Hy4','Magistral','Gemma3n','Muse','GLM-5.3']:
  q=urllib.parse.urlencode({'search_query':'ti:'+term,'start':0,'max_results':60,'sortBy':'relevance'})
  r=fetch('arxiv-'+term+'.xml','https://export.arxiv.org/api/query?'+q)
  print(term,r['ok'],flush=True);time.sleep(3.1)
else:
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  fs={pool.submit(fetch,n,u):n for n,u in jobs.items()}
  for f in concurrent.futures.as_completed(fs):print(fs[f],f.result()['ok'],flush=True)
