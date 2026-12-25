#!/usr/bin/env python3
"""Curated primary-source inclusion manifest; stable keys permit resume."""
import json
from pathlib import Path
import re
from discover_llm import entries
from llm_library import CUTOFF

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'LLM'
items=[]
def paper(family,model,aid,models=None):
    items.append(dict(key=aid,family=family,model=model,arxiv=aid,models=models or [model],reason='入选厂商通用模型主线的独立系统报告'))
def page(family,model,url,date=None,pdf=None,**extra):
    key=re.sub('[^a-z0-9]+','-',(family+'-'+model).lower()).strip('-')
    item=dict(key=key,family=family,model=model,page_url=url,models=[model],reason='入选厂商通用主线官方发布/系统卡')
    if date:item['date']=date
    if pdf:item['pdf_url']=pdf
    item.update(extra);items.append(item)

paper('GPT','GPT-3','2005.14165')
paper('GPT','InstructGPT','2203.02155')
paper('GPT','GPT-4','2303.08774')
paper('GPT','GPT-4o','2410.21276')
paper('GPT','OpenAI o1','2412.16720')
paper('gpt-oss','gpt-oss-120b and gpt-oss-20b','2508.10925',['gpt-oss-120b','gpt-oss-20b'])
for model,aid in [('DeepSeek LLM','2401.02954'),('DeepSeekMoE','2401.06066'),('DeepSeek-V2','2405.04434'),('DeepSeek-V3','2412.19437'),('DeepSeek-R1','2501.12948'),('DeepSeek-V3.2','2512.02556'),('DeepSeek-V4','2606.19348'),('DeepSeek-V4.1-Flash','2609.19969')]:paper('DeepSeek',model,aid)
for model,aid in [('Gemini 1.0','2312.11805'),('Gemini 1.5','2403.05530'),('Gemini 2.5','2507.06261')]:paper('Gemini',model,aid)
for model,aid in [('Gemma','2403.08295'),('Gemma 2','2408.00118'),('Gemma 3','2503.19786'),('Gemma 4','2607.02770')]:paper('Gemma',model,aid)
for model,aid in [('Qwen','2309.16609'),('Qwen2','2407.10671'),('Qwen2.5','2412.15115'),('Qwen2.5-1M','2501.15383'),('Qwen3','2505.09388')]:paper('Qwen',model,aid)
for model,aid in [('GLM','2103.10360'),('GLM-130B','2210.02414'),('ChatGLM and GLM-4','2406.12793'),('GLM-4.5','2508.06471'),('GLM-5','2602.15763')]:paper('GLM',model,aid)
items[-3]['models']=['GLM-130B','ChatGLM-6B','ChatGLM2-6B','ChatGLM3-6B','GLM-4','GLM-4 All Tools']
for model,aid in [('Hunyuan-Large','2411.02265'),('Hunyuan-TurboS','2505.15431')]:paper('Hunyuan',model,aid)
for model,aid in [('LLaMA','2302.13971'),('Llama 2','2307.09288'),('Llama 3 and 3.1','2407.21783')]:paper('Llama',model,aid)
items[-1]['models']=['Llama 3','Llama 3.1']
paper('Mistral','Mistral 7B','2310.06825')
paper('Mistral','Mixtral 8x7B','2401.04088')
paper('Magistral','Magistral','2506.10910')

page('GPT','GPT-2','https://openai.com/index/better-language-models/','2019-02-14',
     'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf')
page('GPT','ChatGPT GPT-3.5','https://openai.com/index/chatgpt/','2022-11-30')
for model,slug,date in [
 ('GPT-4 Turbo','new-models-and-developer-products-announced-at-devday','2023-11-06'),
 ('GPT-4o mini','gpt-4o-mini-advancing-cost-efficient-intelligence','2024-07-18'),
 ('OpenAI o1-preview and o1-mini','introducing-openai-o1-preview','2024-09-12'),
 ('OpenAI o3-mini','o3-mini-system-card','2025-01-31'),
 ('GPT-4.5','gpt-4-5-system-card','2025-02-27'),
 ('GPT-4.1','gpt-4-1','2025-04-14'),
 ('OpenAI o3 and o4-mini','o3-o4-mini-system-card','2025-04-16'),
 ('GPT-5','gpt-5-system-card',None),
 ('GPT-5.1','gpt-5-system-card-addendum-gpt-5-1',None),
 ('GPT-5.2','gpt-5-system-card-update-gpt-5-2',None),
 ('GPT-5.3 Instant','gpt-5-3-instant-system-card',None),
 ('GPT-5.4','gpt-5-4-thinking-system-card',None),
 ('GPT-5.4 mini and nano','introducing-gpt-5-4-mini-and-nano',None),
 ('GPT-5.5','gpt-5-5-system-card',None),
 ('GPT-5.5 Instant','gpt-5-5-instant-system-card',None),
 ('GPT-5.6','gpt-5-6',None),
 ('GPT-6 Astra','gpt-6-astra',None)]:page('GPT',model,'https://openai.com/index/'+slug+'/',date)

claude=[
 ('Claude 1','introducing-claude','2023-03-14',None),
 ('Claude 2','claude-2','2023-07-11','bd2a28d2535bfb0494cc8e2a3bf135d2e7523226/Model-Card-Claude-2.pdf'),
 ('Claude 2.1','claude-2-1','2023-11-21',None),
 ('Claude 3','claude-3-family','2024-03-04','c6a80a657af445f40e31afac050f3bf76d3b1404.pdf'),
 ('Claude 3.5 Sonnet','claude-3-5-sonnet','2024-06-20','fed9cc193a14b84131812372d8d5857f8f304c52/Model_Card_Claude_3_Addendum.pdf'),
 ('Claude 3.5 Sonnet and Haiku Update','3-5-models-and-computer-use','2024-10-22','c7822cdc35ad788ec87e14b3a9d45010f1f86c38.pdf'),
 ('Claude 3.7 Sonnet','claude-3-7-sonnet','2025-02-24','9ff93dfa8f445c932415d335c88852ef47f1201e.pdf'),
 ('Claude 4','claude-4','2025-05-22','07b2a3f9902ee19fe39a36ca638e5ae987bc64dd.pdf'),
 ('Claude Opus 4.1','claude-opus-4-1','2025-08-05','9fa30625273bafdf5af82c93719d7ca606485a16.pdf'),
 ('Claude Sonnet 4.5','claude-sonnet-4-5',None,'963373e433e489a87a10c823c52a0a013e9172dd.pdf'),
 ('Claude Haiku 4.5','claude-haiku-4-5',None,'7aad69bf12627d42234e01ee7c36305dc2f6a970.pdf'),
 ('Claude Opus 4.5','claude-opus-4-5',None,'bf10f64990cfda0ba858290be7b8cc6317685f47.pdf'),
]
for model,slug,date,pdf in claude:page('Claude',model,'https://www.anthropic.com/news/'+slug,date,'https://www-cdn.anthropic.com/'+pdf if pdf else None)
for model,slug in [('Claude Opus 4.6','claude-opus-4-6'),('Claude Sonnet 4.6','claude-sonnet-4-6'),('Claude Opus 4.7','claude-opus-4-7'),('Claude Opus 4.8','claude-opus-4-8'),('Claude Fable 5 and Mythos 5','claude-fable-5-mythos-5'),('Claude Sonnet 5','claude-sonnet-5'),('Claude Opus 5','claude-opus-5')]:page('Claude',model,'https://www.anthropic.com/news/'+slug)
page('Claude','Claude Fable 5.1 and Mythos 5.1','https://www.anthropic.com/claude-fable-and-mythos-5-1')

for model,slug,date in [
 ('Mixtral 8x22B','mixtral-8x22b','2024-04-17'),('Mistral Large','mistral-large','2024-02-26'),
 ('Mistral NeMo','mistral-nemo','2024-07-18'),('Mistral Large 2','mistral-large-2407','2024-07-24'),
 ('Mistral Small 24.09','september-24-release','2024-09-17'),('Ministral 3B and 8B','ministraux','2024-10-16'),
 ('Mistral Small 3','mistral-small-3','2025-01-30'),('Mistral Small 3.1','mistral-small-3-1','2025-03-17'),
 ('Mistral Medium 3','mistral-medium-3','2025-05-07'),('Mistral 3','mistral-3','2025-12-02'),
 ('Mistral Small 4','mistral-small-4','2026-03-16'),('Mistral Medium 3.5','vibe-remote-agents-mistral-medium-3-5','2026-05-22')]:page('Mistral',model,'https://mistral.ai/news/'+slug+'/',date)

for model,path,date in [('Llama 3.2','llama3_2','2024-09-25'),('Llama 3.3','llama3_3','2024-12-04'),('Llama 4','llama4','2025-04-05')]:
 page('Llama',model,'https://github.com/meta-llama/llama-models/blob/main/models/'+path+'/MODEL_CARD.md',date,date_basis='Meta 官方 llama-models 发布表')

for model,slug,date in [('Qwen1.5','qwen1.5','2024-02-04'),('Qwen1.5-MoE','qwen-moe','2024-03-28'),('QwQ-32B','qwq-32b','2025-03-06'),('Qwen2.5-Max','qwen2.5-max','2025-01-28')]:page('Qwen',model,'https://qwenlm.github.io/blog/'+slug+'/',date)

for model,repo,date in [('Hunyuan-A13B','Hunyuan-A13B','2025-06-27'),('Hy3-preview','Hy3-preview','2026-04-23')]:
 page('Hunyuan',model,'https://github.com/Tencent-Hunyuan/'+repo,date)

def main():
    existing=LIB/'catalog.extra.json'
    extra=json.loads(existing.read_bytes()) if existing.exists() else []
    included=items+extra
    patch_file=LIB/'catalog.patches.json'
    patches=json.loads(patch_file.read_bytes()) if patch_file.exists() else {}
    for item in included:item.update(patches.get(item['key'],{}))
    ids={x.get('arxiv') for x in included if x.get('arxiv')}
    excluded=[]
    for path in sorted((LIB/'_sources').glob('arxiv-*.xml'), key=lambda p: p.name):
        try:data=entries(path)
        except Exception:continue
        for e in data:
            aid=re.sub(r'v\d+$','',e['id'].split('/abs/')[-1])
            if aid in ids:continue
            reason='非入选厂商的原始通用模型系统报告（第三方应用、评测、方法或同名领域论文）'
            if re.search(r'Coder|Math|Vision|\bVL\b|Audio|OCR|TTS|ASR|Image|Robot|Embedding|Scope|Prover|Game|Music|Drive|VLA|3D',e['title'],re.I):reason='专项分支或通用技术/应用论文，不在本次收录范围'
            if aid=='2601.11659':reason='非 Meta 官方报告；作者字段为 Redacted by arXiv，摘要说明为公开资料汇编'
            excluded.append({'arxiv':aid,'title':e['title'],'reason':reason,'evidence':path.relative_to(LIB).as_posix()})
    excluded=list({x['arxiv']:x for x in excluded}.values())
    keys=[x['key'] for x in included]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate stable keys')
    (LIB/'catalog.json').write_text(json.dumps({'cutoff':CUTOFF,'included':included,'excluded':excluded},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('included',len(included),'excluded',len(excluded))

if __name__=='__main__':main()
