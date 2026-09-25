#!/usr/bin/env python3
from __future__ import annotations
import argparse, asyncio, csv, difflib, getpass, hashlib, json, math, os, random, re, sqlite3, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
import aiohttp
import numpy as np
import pandas as pd
import tiktoken
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / "config.json").read_text())
TEMPERATURE = SETTINGS["temperature"]
TOP_P = SETTINGS["top_p"]
MAX_TOKENS = SETTINGS["max_tokens"]
EXPECTED_OUTPUT_TOKENS = 750

EMBEDDING_MODEL = "openai/text-embedding-3-small"
# OpenRouter embedding models are served by /embeddings and are not necessarily listed by /models.
# Current OpenRouter list price for text-embedding-3-small: $0.02 / 1M input tokens.
EMBEDDING_PRICE_PER_M = 0.02
EMBED_MAX_TOKENS = 8000

GEN_GLOBAL_CONCURRENCY = 32
GEN_PER_MODEL_CONCURRENCY = 4
EMBED_CONCURRENCY = 8
EMBED_BATCH_SIZE = 32
REQUEST_TIMEOUT_SECONDS = 300
MAX_RETRIES = 8
BACKOFF_BASE_SECONDS = 1.5

MODELS_URL = "https://openrouter.ai/api/v1/models"
ENDPOINTS_URL_TEMPLATE = "https://openrouter.ai/api/v1/models/{author}/{slug}/endpoints"
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
DATASETS = ["D1","D2","D3","D4"]
RETRYABLE = {408,409,429,500,502,503,504}
ENC = tiktoken.get_encoding("cl100k_base")

GEN_COLS = [
    "__prompt_id","__prompt_text","dataset","requested_model","response","status","error",
    "attempts","actual_model","prompt_tokens","completion_tokens","total_tokens",
    "reported_cost_usd","request_id","finished_at_utc","generation_origin",
    "legacy_source_file","reasoning_tokens","reasoning_policy_status","reasoning_disable_method"
]

# CSV columns that are textual but pandas may infer as float64 when every cell
# is blank. Coerce these explicitly after every reload so later string writes
# do not produce dtype warnings or future pandas errors.
TEXT_COLS = [
    "__prompt_id","__prompt_text","dataset","requested_model","response","status","error",
    "actual_model","request_id","finished_at_utc","generation_origin",
    "legacy_source_file","reasoning_policy_status","reasoning_disable_method"
]

def now():
    return datetime.now(timezone.utc).isoformat()

def model_slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+","_",s)

def text_hash(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()

def atomic_csv(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    try:
        # Be explicit about the CSV dialect. Some model outputs contain commas,
        # quotes, backslashes, CR/LF, markdown and other punctuation. QUOTE_ALL
        # plus double-quote escaping prevents pandas/csv from raising
        # "_csv.Error: need to escape, but no escapechar set".
        df.to_csv(
            tmp,
            index=False,
            quoting=csv.QUOTE_ALL,
            quotechar='"',
            doublequote=True,
            escapechar='\\',
            lineterminator='\n',
        )
        os.replace(tmp,path)
    finally:
        # A full disk can interrupt to_csv. Never leave a partial temporary file
        # consuming the last remaining bytes.
        try:
            if tmp.exists(): tmp.unlink()
        except OSError:
            pass

def atomic_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
    os.replace(tmp,path)

def run_git(repo,*args,check=True):
    p=subprocess.run(["git",*args],cwd=repo,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if check and p.returncode!=0:
        raise RuntimeError(f"git {' '.join(args)} failed\n{p.stdout}\n{p.stderr}")
    return p

def ensure_git_ready(repo):
    if run_git(repo,"rev-parse","--is-inside-work-tree",check=False).returncode!=0:
        raise RuntimeError(f"{repo} is not a git repo")
    remote=run_git(repo,"remote","get-url","origin").stdout.strip()
    if "Fingerprint-Resolution" not in remote:
        raise RuntimeError(f"Unexpected origin: {remote}")

def git_push_results(repo):
    if not run_git(repo,"config","user.name",check=False).stdout.strip() or not run_git(repo,"config","user.email",check=False).stdout.strip():
        raise RuntimeError(
            'Git identity missing. Run:\n'
            'git config --global user.name "YOUR NAME"\n'
            'git config --global user.email "YOUR EMAIL"'
        )
    add_paths=["Data/generation_outputs","Data/embeddings","Data/campaign_meta"]
    if (repo/"Code"/"api_generation").exists():
        add_paths.append("Code/api_generation")
    if (repo/".gitignore").exists():
        add_paths.append(".gitignore")
    run_git(repo,"add",*add_paths)
    if run_git(repo,"diff","--cached","--quiet",check=False).returncode==0:
        print("[git] nothing new to commit")
        return
    run_git(repo,"commit","-m","Add generation and embedding campaign results")
    run_git(repo,"pull","--rebase","origin","main")
    run_git(repo,"push","origin","main")
    print("[git] pushed results to origin/main")

def approx_tokens(s):
    return len(ENC.encode(str(s)))

def safe_price(v):
    try:
        x=float(v); return x if x>=0 else None
    except Exception:
        return None

def is_success(row):
    return str(row.get("status","")).lower()=="success" and bool(str(row.get("response","")).strip())

def load_prompts(repo):
    out={}
    for ds in DATASETS:
        p=repo/SETTINGS["prompt_datasets"][ds]
        if not p.exists(): raise FileNotFoundError(p)
        df=pd.read_csv(p)
        if "__prompt_id" not in df or "__prompt_text" not in df: raise ValueError(f"{p}: bad schema")
        if len(df)!=200: raise ValueError(f"{p}: expected 200 rows, got {len(df)}")
        df["__prompt_id"]=df["__prompt_id"].astype(str)
        if df["__prompt_id"].duplicated().any(): raise ValueError(f"{p}: duplicate prompt ids")
        out[ds]=df
    return out

def blank_output_df(prompts,ds,model):
    rows=[]
    for _,r in prompts.iterrows():
        rows.append({
            "__prompt_id":str(r["__prompt_id"]),"__prompt_text":str(r["__prompt_text"]),
            "dataset":ds,"requested_model":model,"response":"","status":"pending","error":"",
            "attempts":0,"actual_model":"","prompt_tokens":np.nan,"completion_tokens":np.nan,
            "total_tokens":np.nan,"reported_cost_usd":np.nan,"request_id":"","finished_at_utc":"",
            "generation_origin":"openrouter","legacy_source_file":"","reasoning_tokens":np.nan,
            "reasoning_policy_status":"","reasoning_disable_method":""
        })
    return pd.DataFrame(rows,columns=GEN_COLS)

def normalize_existing_df(df,prompts,ds,model,origin,source_file):
    df=df.copy()
    if "__prompt_id" not in df or "__prompt_text" not in df: raise ValueError("missing canonical prompt cols")
    df["__prompt_id"]=df["__prompt_id"].astype(str)
    pmap=dict(zip(prompts["__prompt_id"].astype(str),prompts["__prompt_text"].astype(str)))
    if len(df)!=len(prompts): raise ValueError(f"{ds}/{model}: expected {len(prompts)} rows, got {len(df)}")
    for _,r in df.iterrows():
        pid=str(r["__prompt_id"])
        if pid not in pmap or str(r["__prompt_text"])!=pmap[pid]:
            raise ValueError(f"{ds}/{model}: prompt mismatch {pid}")
    defaults={
        "dataset":ds,"requested_model":model,"response":"","status":"pending","error":"","attempts":0,
        "actual_model":"","prompt_tokens":np.nan,"completion_tokens":np.nan,"total_tokens":np.nan,
        "reported_cost_usd":np.nan,"request_id":"","finished_at_utc":"","generation_origin":origin,
        "legacy_source_file":source_file,"reasoning_tokens":np.nan,
        "reasoning_policy_status":"legacy_unknown" if origin=="legacy" else "",
        "reasoning_disable_method":""
    }
    for c,v in defaults.items():
        if c not in df: df[c]=v

    # Empty CSV string columns are otherwise commonly reloaded as float64/NaN.
    # Normalize them back to object/string before any in-place updates.
    for c in TEXT_COLS:
        if c in df.columns:
            df[c]=df[c].fillna("").astype(object)

    df["dataset"]=ds; df["requested_model"]=model
    if origin=="legacy":
        df["generation_origin"]="legacy"; df["legacy_source_file"]=source_file
        good=df.apply(is_success,axis=1)
        df.loc[good,"reasoning_policy_status"]="legacy_unknown"
    return df[GEN_COLS]

def bootstrap_generation_files(repo,models,aliases,prompts):
    states={}; logs=[]
    base=repo/"Data"/"generation_outputs"
    for ds in DATASETS:
        for model in models:
            target=base/ds/f"{ds}__{model_slug(model)}.csv"
            needs_initial_write=False
            if target.exists():
                # Existing canonical files are only read/normalized in memory.
                # Rewriting all 64 CSVs on every repair run needlessly requires
                # duplicate temporary disk space and can fail on nearly-full
                # servers even when no generation repair is needed.
                df=normalize_existing_df(pd.read_csv(target),prompts[ds],ds,model,"openrouter","")
            else:
                alias=aliases.get(model)
                legacy=base/ds/f"{ds}__{alias}.csv" if alias else None
                if legacy and legacy.exists():
                    df=normalize_existing_df(pd.read_csv(legacy),prompts[ds],ds,model,"legacy",str(legacy.relative_to(repo)))
                    needs_initial_write=True
                    logs.append({
                        "dataset":ds,"model":model,"legacy_alias":alias,
                        "legacy_source":str(legacy.relative_to(repo)),
                        "canonical_target":str(target.relative_to(repo)),
                        "success_rows":int(df.apply(is_success,axis=1).sum()),
                        "error_or_missing_rows":int((~df.apply(is_success,axis=1)).sum())
                    })
                else:
                    df=blank_output_df(prompts[ds],ds,model)
                    needs_initial_write=True
            if needs_initial_write:
                atomic_csv(df,target)
            states[(ds,model)]={"df":df,"path":target}
    return states,pd.DataFrame(logs)

async def fetch_metadata(api_key):
    async with aiohttp.ClientSession(headers={"Authorization":f"Bearer {api_key}"},trust_env=True) as s:
        async with s.get(MODELS_URL,timeout=60) as r:
            data=await r.json(content_type=None)
            if r.status!=200: raise RuntimeError(f"/models failed {r.status}: {data}")
            return {x["id"]:x for x in data.get("data",[])}

def validate_slugs(models,metadata):
    missing=[m for m in models if m not in metadata]
    if not missing: return
    ids=list(metadata)
    lines=[]
    for m in missing:
        lines.append(f"{m}\n  close matches: {difflib.get_close_matches(m,ids,n=5,cutoff=.45)}")
    raise RuntimeError("Unavailable OpenRouter slugs; no paid calls made:\n"+"\n".join(lines))

def reasoning_policy(model,meta):
    supported=set(meta.get("supported_parameters") or [])
    rmeta=meta.get("reasoning")
    if rmeta is None and "reasoning" not in supported:
        return {
            "capable":False,"request":None,"method":"not_applicable",
            "qwen_no_think":False,"selected_provider_tag":None
        }
    if rmeta is not None and bool(rmeta.get("mandatory",False)):
        raise RuntimeError(f"{model}: reasoning is mandatory; refusing to run")

    if model.startswith("google/gemini-2.5"):
        return {
            "capable":True,"request":{"max_tokens":0},
            "method":"reasoning.max_tokens=0","qwen_no_think":False,
            "selected_provider_tag":None
        }

    # Qwen3 hybrid models have an official non-thinking soft switch: /no_think.
    # OpenRouter's normalized effort='none' is not sufficient on every Qwen3
    # provider (we empirically observed Qwen3-14B still returning reasoning).
    # Send BOTH controls and verify the actual response has zero reasoning tokens.
    if model.startswith("qwen/qwen3-"):
        return {
            "capable":True,"request":{"effort":"none"},
            "method":'Qwen /no_think + reasoning.effort="none"',
            "qwen_no_think":True,"selected_provider_tag":None
        }

    return {
        "capable":True,"request":{"effort":"none"},
        "method":'reasoning.effort="none"',"qwen_no_think":False,
        "selected_provider_tag":None
    }

def controlled_messages(prompt,policy):
    msgs=[]
    if policy.get("qwen_no_think",False):
        # Qwen documents /no_think as a per-turn switch and permits it in
        # a system or user message. Keeping it in a separate system message
        # preserves the canonical user prompt text exactly.
        msgs.append({"role":"system","content":"/no_think"})
    msgs.append({"role":"user","content":prompt})
    return msgs

def inspect_reasoning(data):
    choices=data.get("choices") or []
    msg=(choices[0].get("message") or {}) if choices else {}
    usage=data.get("usage") or {}
    details=usage.get("completion_tokens_details") or {}
    rt=details.get("reasoning_tokens",None)
    visible=bool(msg.get("reasoning") or msg.get("reasoning_content") or msg.get("reasoning_details"))
    return rt,visible

def build_jobs(states):
    jobs=[]
    for (ds,m),st in states.items():
        for i,row in st["df"].iterrows():
            if not is_success(row):
                jobs.append({"dataset":ds,"model":m,"row_idx":int(i),
                             "prompt_id":str(row["__prompt_id"]),"prompt":str(row["__prompt_text"])})
    return jobs

def generation_cost(models,metadata,jobs):
    by={m:[] for m in models}
    for j in jobs: by[j["model"]].append(j)
    rows=[]; tp=tm=0.0
    for m in models:
        js=by[m]; pr=metadata[m].get("pricing") or {}
        pin,pout=safe_price(pr.get("prompt")),safe_price(pr.get("completion"))
        tin=sum(approx_tokens(j["prompt"])+8 for j in js)
        proj=(tin*pin+len(js)*EXPECTED_OUTPUT_TOKENS*pout) if js and pin is not None and pout is not None else (0.0 if not js else math.nan)
        mx=(tin*pin+len(js)*MAX_TOKENS*pout) if js and pin is not None and pout is not None else (0.0 if not js else math.nan)
        if np.isfinite(proj): tp+=proj
        if np.isfinite(mx): tm+=mx
        rows.append({"model":m,"pending_requests":len(js),"approx_input_tokens":tin,
                     "input_price_per_M":None if pin is None else pin*1e6,
                     "output_price_per_M":None if pout is None else pout*1e6,
                     "projected_usd":proj,"upper_bound_usd":mx})
    return pd.DataFrame(rows),tp,tm

def projected_embedding_cost(states,embed_meta,jobs):
    # /api/v1/models is the chat-generation catalog and may omit embedding-only models.
    # Prefer live metadata if present; otherwise use the configured OpenRouter list price.
    pin=None
    if embed_meta is not None:
        pin=safe_price((embed_meta.get("pricing") or {}).get("prompt"))
    if pin is None:
        pin=EMBEDDING_PRICE_PER_M/1e6
    seenp=set(); seenr=set(); tokens=0
    for st in states.values():
        for _,row in st["df"].iterrows():
            p=str(row["__prompt_text"]); h=text_hash(p)
            if h not in seenp:
                seenp.add(h); tokens+=min(approx_tokens(p),EMBED_MAX_TOKENS)
            if is_success(row):
                r=str(row["response"]); h=text_hash(r)
                if h not in seenr:
                    seenr.add(h); tokens+=min(approx_tokens(r),EMBED_MAX_TOKENS)
    tokens+=len(jobs)*EXPECTED_OUTPUT_TOKENS
    return tokens*pin,tokens

async def fetch_model_endpoints(api_key,model):
    author,slug=model.split('/',1)
    url=ENDPOINTS_URL_TEMPLATE.format(author=author,slug=slug)
    headers={'Authorization':f'Bearer {api_key}'}
    async with aiohttp.ClientSession(headers=headers,trust_env=True) as s:
        async with s.get(url,timeout=60) as r:
            txt=await r.text()
            try:data=json.loads(txt)
            except Exception:data={'raw':txt}
            if r.status!=200:
                raise RuntimeError(f'{model}: endpoint listing HTTP {r.status}: {str(data)[:1200]}')
            eps=(data.get('data') or {}).get('endpoints') or []
            if not eps: raise RuntimeError(f'{model}: no provider endpoints returned')
            return eps

def endpoint_candidate_tag(ep):
    return ep.get('tag') or ep.get('provider_slug') or ep.get('provider_name')

def endpoint_sort_key(ep):
    healthy=0 if ep.get('status',0)==0 else 1
    try: uptime=-float(ep.get('uptime_last_30m') or 0)
    except Exception: uptime=0
    try: price=float((ep.get('pricing') or {}).get('completion') or 1e9)
    except Exception: price=1e9
    return (healthy,uptime,price)

async def verify_embedding_endpoint(api_key):
    """Tiny post-consent call that verifies the dedicated embeddings endpoint/model."""
    headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","X-Title":"LLM Fingerprint Campaign"}
    payload={"model":EMBEDDING_MODEL,"input":"embedding preflight","encoding_format":"float"}
    async with aiohttp.ClientSession(headers=headers,trust_env=True) as s:
        async with s.post(EMBED_URL,json=payload,timeout=REQUEST_TIMEOUT_SECONDS) as r:
            txt=await r.text()
            try:data=json.loads(txt)
            except Exception:data={"raw":txt}
            if r.status!=200:
                raise RuntimeError(
                    f"Embedding preflight failed for {EMBEDDING_MODEL} via /embeddings "
                    f"HTTP {r.status}: {str(data)[:1200]}"
                )
            items=data.get("data") or []
            if len(items)!=1 or not items[0].get("embedding"):
                raise RuntimeError(
                    f"Embedding preflight returned no vector for {EMBEDDING_MODEL}: {str(data)[:1200]}"
                )
            return len(items[0]["embedding"])

async def verify_reasoning_off(api_key,model,policy,provider_tag=None):
    if not policy['capable']:
        return {'model':model,'status':'PASS_NON_REASONING','reasoning_tokens':0,'provider_tag':provider_tag or ''}

    payload={
        'model':model,
        'messages':controlled_messages('Reply exactly with OK',policy),
        'max_tokens':8,
        'temperature':TEMPERATURE,
        'top_p':TOP_P,
        'reasoning':policy['request'],
    }
    if provider_tag:
        payload['provider']={
            'only':[provider_tag],
            'allow_fallbacks':False,
            'require_parameters':True,
        }
    else:
        payload['provider']={'require_parameters':True}

    headers={'Authorization':f'Bearer {api_key}','Content-Type':'application/json','X-Title':'LLM Fingerprint Campaign'}
    async with aiohttp.ClientSession(headers=headers,trust_env=True) as s:
        async with s.post(CHAT_URL,json=payload,timeout=REQUEST_TIMEOUT_SECONDS) as r:
            txt=await r.text()
            try:data=json.loads(txt)
            except Exception:data={'raw':txt}
            if r.status!=200:
                where=f' on provider {provider_tag}' if provider_tag else ''
                raise RuntimeError(f'{model}: reasoning-off preflight{where} HTTP {r.status}: {str(data)[:1200]}')
            rt,visible=inspect_reasoning(data)
            if visible or rt not in (0,0.0):
                where=f' on provider {provider_tag}' if provider_tag else ''
                raise RuntimeError(f'{model}: zero reasoning not verified{where} (reasoning_tokens={rt}, visible={visible})')
            return {'model':model,'status':'PASS','reasoning_tokens':rt,'provider_tag':provider_tag or ''}

async def find_no_reasoning_provider(api_key,model,policy):
    endpoints=await fetch_model_endpoints(api_key,model)
    candidates=[]
    skipped=[]
    for ep in sorted(endpoints,key=endpoint_sort_key):
        tag=endpoint_candidate_tag(ep)
        params=set(ep.get('supported_parameters') or [])
        if not tag:
            skipped.append({'provider':'<missing-tag>','reason':'missing provider tag'})
            continue
        if ep.get('status',0) not in (0,None):
            skipped.append({'provider':tag,'reason':f"endpoint status={ep.get('status')}"})
            continue
        if 'reasoning' not in params:
            skipped.append({'provider':tag,'reason':'does not advertise reasoning parameter'})
            continue
        candidates.append((tag,ep))
    if not candidates:
        raise RuntimeError(f'{model}: no healthy provider endpoint advertises reasoning. skipped={skipped}')

    attempts=[]
    print(f'[provider search] {model}: testing {len(candidates)} provider endpoint(s) for strict non-thinking...')
    for tag,ep in candidates:
        try:
            res=await verify_reasoning_off(api_key,model,policy,provider_tag=tag)
            policy['selected_provider_tag']=tag
            print(f'[provider search] {model}: PASS on {tag}; pinning it for full generation.')
            selected={
                'model':model,
                'selected_provider_tag':tag,
                'provider_name':ep.get('provider_name',''),
                'quantization':ep.get('quantization',''),
                'status':'SELECTED',
                'reasoning_tokens':res.get('reasoning_tokens',0),
                'error':'',
            }
            return res,selected,attempts
        except Exception as e:
            attempts.append({
                'model':model,
                'provider_tag':tag,
                'provider_name':ep.get('provider_name',''),
                'quantization':ep.get('quantization',''),
                'status':'FAIL',
                'error':str(e),
            })
            print(f'[provider search] {model}: FAIL on {tag}: {e}')
    raise RuntimeError(f'{model}: all {len(candidates)} eligible provider endpoints failed strict zero-reasoning verification')

async def verify_generation_provider_health(api_key,model,provider_tag):
    """Verify one provider returns a normal, non-truncated completion and sane usage."""
    payload={
        'model':model,
        'messages':[{'role':'user','content':(
            'Write one coherent paragraph of at least 80 words explaining why rainbows form. '
            'Do not use bullet points.'
        )}],
        'max_tokens':220,
        'temperature':0.0,
        'top_p':1.0,
        'usage':{'include':True},
        'provider':{
            'only':[provider_tag],
            'allow_fallbacks':False,
        },
    }
    headers={'Authorization':f'Bearer {api_key}','Content-Type':'application/json','X-Title':'LLM Fingerprint Campaign'}
    async with aiohttp.ClientSession(headers=headers,trust_env=True) as session:
        async with session.post(CHAT_URL,json=payload,timeout=REQUEST_TIMEOUT_SECONDS) as r:
            txt=await r.text()
            try:data=json.loads(txt)
            except Exception:data={'raw':txt}
            if r.status!=200:
                raise RuntimeError(f'{model}/{provider_tag}: HTTP {r.status}: {str(data)[:800]}')
            content=str((data.get('choices') or [{}])[0].get('message',{}).get('content') or '')
            usage=data.get('usage') or {}
            pt=usage.get('prompt_tokens')
            ct=usage.get('completion_tokens')
            tt=usage.get('total_tokens')
            try: pt=float(pt); ct=float(ct); tt=float(tt)
            except Exception:
                raise RuntimeError(f'{model}/{provider_tag}: missing/non-numeric token usage: {usage}')
            if pt <= 0:
                raise RuntimeError(f'{model}/{provider_tag}: invalid prompt_tokens={pt}')
            if ct < 40:
                raise RuntimeError(f'{model}/{provider_tag}: suspicious completion_tokens={ct}')
            if tt < pt + ct - 1:
                raise RuntimeError(f'{model}/{provider_tag}: inconsistent total_tokens={tt}, prompt={pt}, completion={ct}')
            if len(content.strip()) < 250:
                raise RuntimeError(f'{model}/{provider_tag}: suspiciously short content ({len(content.strip())} chars)')
            return {
                'model':model,'status':'PASS_PROVIDER_SANITY','provider_tag':provider_tag,
                'prompt_tokens':pt,'completion_tokens':ct,'total_tokens':tt,
                'response_chars':len(content),
            }

async def find_sane_generation_provider(api_key,model,policy):
    endpoints=await fetch_model_endpoints(api_key,model)
    attempts=[]
    candidates=[]
    for ep in sorted(endpoints,key=endpoint_sort_key):
        tag=endpoint_candidate_tag(ep)
        if not tag: continue
        if ep.get('status',0) not in (0,None): continue
        candidates.append((tag,ep))
    if not candidates:
        raise RuntimeError(f'{model}: no healthy provider endpoints available')
    print(f'[provider health search] {model}: testing {len(candidates)} provider endpoint(s)...')
    for tag,ep in candidates:
        try:
            res=await verify_generation_provider_health(api_key,model,tag)
            policy['selected_provider_tag']=tag
            policy['require_sane_usage']=True
            print(f'[provider health search] {model}: PASS on {tag}; pinning it for full regeneration.')
            selected={
                'model':model,'selected_provider_tag':tag,
                'provider_name':ep.get('provider_name',''),
                'quantization':ep.get('quantization',''),
                'status':'SELECTED_HEALTHY','error':'',
                'prompt_tokens':res['prompt_tokens'],
                'completion_tokens':res['completion_tokens'],
                'response_chars':res['response_chars'],
            }
            return res,selected,attempts
        except Exception as e:
            attempts.append({
                'model':model,'provider_tag':tag,
                'provider_name':ep.get('provider_name',''),
                'quantization':ep.get('quantization',''),
                'status':'FAIL_HEALTH','error':str(e),
            })
            print(f'[provider health search] {model}: FAIL on {tag}: {e}')
    raise RuntimeError(f'{model}: no provider passed generation-health validation')

async def generate_all(api_key,states,jobs,policies):
    gsem=asyncio.Semaphore(GEN_GLOBAL_CONCURRENCY)
    msems={m:asyncio.Semaphore(GEN_PER_MODEL_CONCURRENCY) for m in {j["model"] for j in jobs}}
    headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","X-Title":"LLM Fingerprint Campaign"}
    async def one(session,j):
        pol=policies[j["model"]]
        payload={"model":j["model"],"messages":controlled_messages(j["prompt"],pol),
                 "temperature":TEMPERATURE,"top_p":TOP_P,"max_tokens":MAX_TOKENS,
                 "usage":{"include":True}}
        selected=pol.get("selected_provider_tag")
        if pol["capable"]:
            payload["reasoning"]=pol["request"]
        if selected:
            payload["provider"]={"only":[selected],"allow_fallbacks":False}
            if pol["capable"]:
                payload["provider"]["require_parameters"]=True
        elif pol["capable"]:
            payload["provider"]={"require_parameters":True}
        last=""
        for attempt in range(1,MAX_RETRIES+1):
            try:
                async with gsem,msems[j["model"]]:
                    async with session.post(CHAT_URL,json=payload,timeout=REQUEST_TIMEOUT_SECONDS) as r:
                        txt=await r.text()
                        try:data=json.loads(txt)
                        except Exception:data={"raw":txt}
                        if r.status==200:
                            rt,visible=inspect_reasoning(data)
                            if pol["capable"] and (visible or rt not in (0,0.0)):
                                return {**j,"ok":False,"fatal_reasoning":True,"attempts":attempt,
                                        "error":f"reasoning violation tokens={rt}, visible={visible}","reasoning_tokens":rt}
                            content=str((data.get("choices") or [{}])[0].get("message",{}).get("content") or "")
                            if not content.strip(): raise RuntimeError("empty completion")
                            u=data.get("usage") or {}

                            if pol.get("require_sane_usage",False):
                                try:
                                    pt=float(u.get("prompt_tokens"))
                                    ct=float(u.get("completion_tokens"))
                                    tt=float(u.get("total_tokens"))
                                except Exception:
                                    return {**j,"ok":False,"fatal_reasoning":False,"attempts":attempt,
                                            "error":f"usage sanity violation: non-numeric usage {u}",
                                            "reasoning_tokens":0 if rt is None else rt}
                                if pt <= 0 or tt < pt + ct - 1 or (ct <= 1 and len(content.strip()) > 12):
                                    return {**j,"ok":False,"fatal_reasoning":False,"attempts":attempt,
                                            "error":f"usage sanity violation: prompt={pt}, completion={ct}, total={tt}, chars={len(content.strip())}",
                                            "reasoning_tokens":0 if rt is None else rt}

                            return {**j,"ok":True,"fatal_reasoning":False,"attempts":attempt,"response":content,
                                    "actual_model":str(data.get("model","")),"prompt_tokens":u.get("prompt_tokens",np.nan),
                                    "completion_tokens":u.get("completion_tokens",np.nan),"total_tokens":u.get("total_tokens",np.nan),
                                    "cost":u.get("cost",np.nan),"request_id":str(data.get("id","")),
                                    "reasoning_tokens":0 if rt is None else rt}
                        last=f"HTTP {r.status}: {str(data)[:1200]}"
                        if r.status not in RETRYABLE: break
            except Exception as e:
                last=f"{type(e).__name__}: {e}"
            if attempt<MAX_RETRIES:
                await asyncio.sleep(min(BACKOFF_BASE_SECONDS*(2**(attempt-1)),60)+random.random())
        return {**j,"ok":False,"fatal_reasoning":False,"attempts":MAX_RETRIES,
                "error":last,"reasoning_tokens":np.nan}
    connector=aiohttp.TCPConnector(limit=GEN_GLOBAL_CONCURRENCY*2)
    ok=err=0; cost=0.0
    async with aiohttp.ClientSession(headers=headers,connector=connector,timeout=aiohttp.ClientTimeout(total=None),trust_env=True) as session:
        tasks=[asyncio.create_task(one(session,j)) for j in jobs]
        bar=tqdm(total=len(tasks),desc="Generation",unit="response")
        try:
            for fut in asyncio.as_completed(tasks):
                r=await fut; st=states[(r["dataset"],r["model"])]; df=st["df"]; i=r["row_idx"]; pol=policies[r["model"]]
                df.at[i,"attempts"]=r["attempts"]; df.at[i,"finished_at_utc"]=now()
                df.at[i,"generation_origin"]="openrouter"; df.at[i,"legacy_source_file"]=""
                df.at[i,"reasoning_tokens"]=r.get("reasoning_tokens",np.nan)
                df.at[i,"reasoning_disable_method"]=pol["method"]
                if r["ok"]:
                    ok+=1; df.at[i,"response"]=r["response"]; df.at[i,"status"]="success"; df.at[i,"error"]=""
                    df.at[i,"actual_model"]=r["actual_model"]; df.at[i,"prompt_tokens"]=r["prompt_tokens"]
                    df.at[i,"completion_tokens"]=r["completion_tokens"]; df.at[i,"total_tokens"]=r["total_tokens"]
                    df.at[i,"reported_cost_usd"]=r["cost"]; df.at[i,"request_id"]=r["request_id"]
                    df.at[i,"reasoning_policy_status"]="verified_zero" if pol["capable"] else "not_applicable"
                    try:
                        c=float(r["cost"])
                        if np.isfinite(c): cost+=c
                    except Exception: pass
                else:
                    err+=1; df.at[i,"status"]="error"; df.at[i,"error"]=r["error"]
                    df.at[i,"reasoning_policy_status"]="violation" if r.get("fatal_reasoning") else "request_error"
                atomic_csv(df,st["path"])
                bar.update(1); bar.set_postfix(ok=ok,err=err,cost=f"${cost:.3f}")
                if r.get("fatal_reasoning"):
                    # The contaminated response is already rejected above and saved
                    # as status=error. Do NOT abort unrelated models. Each response
                    # is independently checked, so only zero-reasoning successes are
                    # retained. The failed row will be retried on the next resume.
                    print(
                        f"\n[runtime reasoning violation] {r['model']} "
                        f"prompt={r['prompt_id']}: response rejected; campaign continues."
                    )
        finally: bar.close()
    return {"new_success":ok,"new_error":err,"reported_cost_usd":cost}

def init_cache(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS embeddings(
      model TEXT NOT NULL, text_hash TEXT NOT NULL, dim INTEGER NOT NULL,
      vector BLOB NOT NULL, created_at_utc TEXT NOT NULL, PRIMARY KEY(model,text_hash))""")
    con.commit(); return con

def prepare_embed_text(text):
    toks=ENC.encode(str(text))
    if len(toks)<=EMBED_MAX_TOKENS: sent=str(text); trunc=False
    else: sent=ENC.decode(toks[:EMBED_MAX_TOKENS]); trunc=True
    return sent,text_hash(sent),len(toks),trunc

def cache_has(con,h):
    return con.execute("SELECT 1 FROM embeddings WHERE model=? AND text_hash=?",(EMBEDDING_MODEL,h)).fetchone() is not None

def cache_put(con,h,vec):
    a=np.asarray(vec,dtype=np.float32)
    con.execute("INSERT OR REPLACE INTO embeddings(model,text_hash,dim,vector,created_at_utc) VALUES(?,?,?,?,?)",
                (EMBEDDING_MODEL,h,int(a.size),a.tobytes(),now()))

def cache_get(con,h):
    row=con.execute("SELECT dim,vector FROM embeddings WHERE model=? AND text_hash=?",(EMBEDDING_MODEL,h)).fetchone()
    if row is None:return None
    return np.frombuffer(row[1],dtype=np.float32,count=row[0]).copy()

def import_npz_cache(repo,con):
    base=repo/"Data"/"embeddings"/model_slug(EMBEDDING_MODEL); n=0
    if not base.exists(): return 0
    for fp in base.rglob("*.npz"):
        try:
            z=np.load(fp,allow_pickle=False)
            if "embeddings" in z and "text_hashes" in z:
                for h,v in zip(z["text_hashes"].astype(str),z["embeddings"]):
                    if h and not cache_has(con,h): cache_put(con,h,v); n+=1
            elif "response_embeddings" in z and "text_hashes" in z:
                mask=z["success_mask"].astype(bool)
                for h,v,ok in zip(z["text_hashes"].astype(str),z["response_embeddings"],mask):
                    if ok and h and not cache_has(con,h): cache_put(con,h,v); n+=1
        except Exception: pass
    con.commit(); return n

def collect_embed_texts(states):
    unique={}
    for st in states.values():
        for _,row in st["df"].iterrows():
            sent,h,n,tr=prepare_embed_text(str(row["__prompt_text"]))
            unique.setdefault(h,{"hash":h,"text":sent,"orig_tokens":n,"truncated":tr})
            if is_success(row):
                sent,h,n,tr=prepare_embed_text(str(row["response"]))
                unique.setdefault(h,{"hash":h,"text":sent,"orig_tokens":n,"truncated":tr})
    return unique

async def embed_missing(api_key,con,unique):
    pending=[x for h,x in unique.items() if not cache_has(con,h)]
    if not pending: return {"new_embeddings":0,"errors":0}
    batches=[pending[i:i+EMBED_BATCH_SIZE] for i in range(0,len(pending),EMBED_BATCH_SIZE)]
    sem=asyncio.Semaphore(EMBED_CONCURRENCY)
    headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","X-Title":"LLM Fingerprint Campaign"}
    async def one(session,batch):
        payload={"model":EMBEDDING_MODEL,"input":[x["text"] for x in batch],"encoding_format":"float"}
        last=""
        for attempt in range(1,MAX_RETRIES+1):
            try:
                async with sem:
                    async with session.post(EMBED_URL,json=payload,timeout=REQUEST_TIMEOUT_SECONDS) as r:
                        txt=await r.text()
                        try:data=json.loads(txt)
                        except Exception:data={"raw":txt}
                        if r.status==200:
                            items=sorted(data.get("data",[]),key=lambda x:x.get("index",0))
                            if len(items)!=len(batch): raise RuntimeError(f"expected {len(batch)} vectors got {len(items)}")
                            return {"ok":True,"vectors":[x["embedding"] for x in items]}
                        last=f"HTTP {r.status}: {str(data)[:1200]}"
                        if r.status not in RETRYABLE: break
            except Exception as e:last=f"{type(e).__name__}: {e}"
            if attempt<MAX_RETRIES:
                await asyncio.sleep(min(BACKOFF_BASE_SECONDS*(2**(attempt-1)),60)+random.random())
        return {"ok":False,"error":last}
    async def wrapped(session,i,b): return i,b,await one(session,b)
    ok=err=0
    async with aiohttp.ClientSession(headers=headers,connector=aiohttp.TCPConnector(limit=EMBED_CONCURRENCY*2),trust_env=True) as session:
        tasks=[asyncio.create_task(wrapped(session,i,b)) for i,b in enumerate(batches)]
        bar=tqdm(total=len(pending),desc="Embedding",unit="text")
        try:
            for fut in asyncio.as_completed(tasks):
                idx,b,res=await fut
                if res["ok"]:
                    dims={len(v) for v in res["vectors"]}
                    if len(dims)!=1: raise RuntimeError(f"batch {idx} dims {dims}")
                    for item,vec in zip(b,res["vectors"]): cache_put(con,item["hash"],vec)
                    con.commit(); ok+=len(b)
                else:
                    for item in b:
                        s=await one(session,[item])
                        if s["ok"]: cache_put(con,item["hash"],s["vectors"][0]); con.commit(); ok+=1
                        else: err+=1; print(f"\n[embedding error] {item['hash'][:10]} {s['error']}")
                bar.update(len(b)); bar.set_postfix(ok=ok,err=err)
        finally: bar.close()
    return {"new_embeddings":ok,"errors":err}

def write_npz(repo,states,prompts,con):
    base=repo/"Data"/"embeddings"/model_slug(EMBEDDING_MODEL)
    pdir=base/"prompts"; rdir=base/"responses"; pdir.mkdir(parents=True,exist_ok=True); rdir.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for ds in DATASETS:
        ids=[]; hashes=[]; vecs=[]; truncs=0
        for _,r in prompts[ds].iterrows():
            _,h,_,tr=prepare_embed_text(str(r["__prompt_text"])); v=cache_get(con,h)
            if v is None: raise RuntimeError(f"missing prompt embedding {ds}/{r['__prompt_id']}")
            ids.append(str(r["__prompt_id"])); hashes.append(h); vecs.append(v); truncs+=int(tr)
        P=np.stack(vecs).astype(np.float32)
        np.savez_compressed(pdir/f"{ds}.npz",prompt_ids=np.asarray(ids,dtype=str),text_hashes=np.asarray(hashes,dtype=str),embeddings=P)
        manifest.append({"kind":"prompt","dataset":ds,"model":"","rows":len(P),"successful_embeddings":len(P),
                         "embedding_dim":P.shape[1],"truncated_texts":truncs,"file":str((pdir/f'{ds}.npz').relative_to(repo))})
    for (ds,m),st in states.items():
        df=st["df"]; n=len(df)
        # Force a Unicode ndarray. pandas Series.to_numpy() may return dtype=object,
        # which makes an otherwise ordinary NPZ require allow_pickle=True.
        pids=np.asarray(df["__prompt_id"].astype(str).tolist(),dtype=str)
        hashes=np.asarray([""]*n,dtype="<U64"); mask=np.zeros(n,dtype=bool); vecs=[None]*n; dim=None; truncs=0
        for i,row in df.iterrows():
            if not is_success(row): continue
            _,h,_,tr=prepare_embed_text(str(row["response"])); v=cache_get(con,h)
            if v is None: continue
            dim=len(v) if dim is None else dim
            if len(v)!=dim: raise RuntimeError("embedding dimension changed")
            hashes[int(i)]=h; mask[int(i)]=True; vecs[int(i)]=v; truncs+=int(tr)
        if dim is None: dim=1536
        R=np.full((n,dim),np.nan,dtype=np.float32)
        for i,v in enumerate(vecs):
            if v is not None: R[i]=v
        out=rdir/ds/f"{ds}__{model_slug(m)}.npz"; out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out,prompt_ids=pids,text_hashes=hashes,response_embeddings=R,success_mask=mask)
        manifest.append({"kind":"response","dataset":ds,"model":m,"rows":n,"successful_embeddings":int(mask.sum()),
                         "embedding_dim":dim,"truncated_texts":truncs,"file":str(out.relative_to(repo))})
    mdf=pd.DataFrame(manifest); atomic_csv(mdf,base/"embedding_manifest.csv")
    atomic_json({"embedding_model":EMBEDDING_MODEL,"embed_max_tokens":EMBED_MAX_TOKENS,"created_at_utc":now()},base/"embedding_config.json")
    return mdf

def generation_audit(states):
    rows=[]
    for (ds,m),st in states.items():
        df=st["df"]; good=df.apply(is_success,axis=1)
        rows.append({"dataset":ds,"model":m,"rows":len(df),"success":int(good.sum()),
                     "error_or_missing":int((~good).sum()),
                     "legacy_rows":int((df["generation_origin"].astype(str)=="legacy").sum()),
                     "openrouter_rows":int((df["generation_origin"].astype(str)=="openrouter").sum()),
                     "reported_cost_usd":pd.to_numeric(df["reported_cost_usd"],errors="coerce").sum(),
                     "file":str(st["path"])})
    return pd.DataFrame(rows).sort_values(["dataset","model"])

MISTRAL30_REPLACEMENT_MODEL = 'mistralai/mistral-small-24b-instruct-2501'

def initialize_mistral30_replacement(repo,states,prompts,models):
    if models != [MISTRAL30_REPLACEMENT_MODEL]:
        raise RuntimeError(
            f'--replace-mistral30 requires models file to contain only {MISTRAL30_REPLACEMENT_MODEL}; got {models}'
        )

    meta=repo/'Data'/'campaign_meta'
    meta.mkdir(parents=True,exist_ok=True)
    marker=meta/'mistral30_replacement_initialized.json'
    if marker.exists():
        print('[mistral30 replacement] initialization marker exists; resuming without resetting successful repaired rows.')
        return

    backup=repo/'.fingerprint_cache'/'mistral30_pre_replacement_backup'
    backup.mkdir(parents=True,exist_ok=True)
    reset_rows=0
    for ds in DATASETS:
        st=states[(ds,MISTRAL30_REPLACEMENT_MODEL)]
        if st['path'].exists():
            (backup/st['path'].name).write_bytes(st['path'].read_bytes())

        fresh=blank_output_df(prompts[ds],ds,MISTRAL30_REPLACEMENT_MODEL)
        atomic_csv(fresh,st['path'])
        st['df']=fresh
        reset_rows+=len(fresh)

    atomic_json({
        'model':MISTRAL30_REPLACEMENT_MODEL,
        'reset_rows':reset_rows,
        'reason':'Generate all Mistral Small 3 (2501) outputs from one provider that passes response/token-accounting sanity checks.',
        'backup_dir':str(backup.relative_to(repo)),
        'created_at_utc':now(),
    },marker)
    print(f'[mistral30 replacement] initialized {reset_rows} rows for clean replacement generation; old canonical CSVs backed up under {backup}.')

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--repo-root",required=True); p.add_argument("--models-file",required=True)
    p.add_argument("--legacy-aliases",required=True); p.add_argument("--no-push",action="store_true")
    p.add_argument("--replace-mistral30",action="store_true",
                   help="Generate only Mistral Small 3 (2501) as the replacement for Mistral Small 3.1, using a provider that passes sanity checks.")
    return p.parse_args()

async def amain():
    args=parse_args(); repo=Path(args.repo_root).expanduser().resolve()
    models=SETTINGS["models"]; aliases=json.loads(Path(args.legacy_aliases).read_text())
    key=os.environ.get("OPENROUTER_API_KEY","").strip() or getpass.getpass("OpenRouter API key (hidden): ").strip()
    if not key: raise RuntimeError("OpenRouter API key required")
    prompts=load_prompts(repo); states,blog=bootstrap_generation_files(repo,models,aliases,prompts)
    meta=repo/"Data"/"campaign_meta"; meta.mkdir(parents=True,exist_ok=True)
    if len(blog): atomic_csv(blog,meta/"legacy_bootstrap.csv")
    if args.replace_mistral30:
        initialize_mistral30_replacement(repo,states,prompts,models)
    jobs=build_jobs(states)
    print(f"\nAlready complete: {4*200*len(models)-len(jobs):,}")
    print(f"Pending/error generation rows: {len(jobs):,}")
    md=await fetch_metadata(key); validate_slugs(models,md)
    pending_models=sorted({j["model"] for j in jobs})

    # Build reasoning policies fail-closed but model-locally. A model whose
    # metadata says reasoning is mandatory must be skipped, not crash the
    # entire campaign.
    policies={}
    policy_init_errors={}
    for m in models:
        if m not in pending_models:
            policies[m]={
                "capable":False,"request":None,
                "method":"not_called_existing_output","qwen_no_think":False,
                "selected_provider_tag":None
            }
            continue
        try:
            policies[m]=reasoning_policy(m,md[m])
        except Exception as e:
            policy_init_errors[m]=str(e)
            policies[m]={
                "capable":True,"request":None,
                "method":"reasoning_not_disableable","qwen_no_think":False,
                "selected_provider_tag":None
            }

    cdf,proj,mx=generation_cost(models,md,jobs); atomic_csv(cdf,meta/"pre_run_generation_cost.csv")
    ecost,etoks=projected_embedding_cost(states,md.get(EMBEDDING_MODEL),jobs)
    print("\n=== COST ESTIMATE ==="); print(cdf.to_string(index=False))
    print(f"\nProjected generation (~{EXPECTED_OUTPUT_TOKENS} output tokens/request): ${proj:,.4f}")
    print(f"Generation upper bound (all hit {MAX_TOKENS}): ${mx:,.4f}")
    if np.isfinite(ecost):
        print(f"Projected embeddings: ${ecost:,.4f} (~{etoks:,} tokens)")
        print(f"Projected combined: ${proj+ecost:,.4f}")
    print("\nLegacy aliases being reused:")
    for m,a in aliases.items(): print(f"  {a:22s} -> {m}")
    print("Legacy successes are preserved; their old reasoning state is recorded as legacy_unknown.")
    if input("\nType YES to proceed with paid API calls: ").strip()!="YES":
        print("Cancelled."); return

    # Embedding-only models are not guaranteed to appear in OpenRouter's /models chat catalog.
    # Verify the requested embedding model directly on the dedicated endpoint after consent,
    # before spending on the large generation campaign.
    embed_dim=await verify_embedding_endpoint(key)
    print(f"[embedding preflight] {EMBEDDING_MODEL}: PASS (dim={embed_dim})")

    verification=[]
    provider_search_rows=[]
    provider_attempt_rows=[]
    blocked_reasoning_models=set()
    for m in pending_models:
        try:
            if m in policy_init_errors:
                raise RuntimeError(policy_init_errors[m])

            if args.replace_mistral30 and m==MISTRAL30_REPLACEMENT_MODEL:
                # Mistral Small 3 previously returned truncated text with impossible
                # usage (e.g. long text but prompt_tokens=0/completion_tokens=1).
                # Probe providers with a real generation sanity test and pin one
                # healthy endpoint for all 800 repair requests.
                res,selected_row,attempt_rows=await find_sane_generation_provider(
                    key,m,policies[m]
                )
                provider_search_rows.append(selected_row)
                provider_attempt_rows.extend(attempt_rows)
            elif policies[m].get('capable',False):
                # For every reasoning-capable model, do not trust default provider
                # load-balancing. Probe healthy provider endpoints individually,
                # require actual zero reasoning, then pin the passing provider for
                # every full request so OpenRouter cannot switch providers mid-run.
                res,selected_row,attempt_rows=await find_no_reasoning_provider(
                    key,m,policies[m]
                )
                provider_search_rows.append(selected_row)
                provider_attempt_rows.extend(attempt_rows)
            else:
                res=await verify_reasoning_off(key,m,policies[m])

            verification.append({
                **res,
                'disable_method':policies[m]['method'],
                'selected_provider_tag':policies[m].get('selected_provider_tag') or '',
                'error':''
            })
            selected=policies[m].get('selected_provider_tag')
            if selected:
                print(f"[reasoning preflight] {m}: {res['status']} ({policies[m]['method']}; pinned={selected})")
            else:
                print(f"[reasoning preflight] {m}: {res['status']} ({policies[m]['method']})")
        except Exception as e:
            blocked_reasoning_models.add(m)
            verification.append({
                'model':m,'status':'FAIL_BLOCKED','reasoning_tokens':np.nan,
                'provider_tag':'',
                'disable_method':policies[m]['method'],
                'selected_provider_tag':'',
                'error':str(e)
            })
            print(f'[reasoning preflight] {m}: FAIL_BLOCKED')
            print(f'  {e}')
            print('  No provider demonstrated strict non-thinking. This model will NOT receive full generation requests; the rest will continue.')

    if provider_search_rows:
        atomic_csv(pd.DataFrame(provider_search_rows),meta/'selected_reasoning_off_providers.csv')
    if provider_attempt_rows:
        atomic_csv(pd.DataFrame(provider_attempt_rows),meta/'reasoning_provider_search_attempts.csv')
    if verification:
        atomic_csv(pd.DataFrame(verification),meta/"reasoning_disable_preflight.csv")

    active_jobs=[j for j in jobs if j["model"] not in blocked_reasoning_models]

    # Record blocked rows explicitly, but do not treat them as successful. A future
    # rerun will preflight them again, allowing a provider/API fix to unblock them.
    if blocked_reasoning_models:
        for m in sorted(blocked_reasoning_models):
            for ds in DATASETS:
                st=states[(ds,m)]
                df=st["df"]
                for i,row in df.iterrows():
                    if not is_success(row):
                        df.at[i,"status"]="blocked_reasoning"
                        df.at[i,"error"]="Reasoning could not be verified OFF in preflight; no full generation request was sent."
                        df.at[i,"reasoning_policy_status"]="blocked_preflight"
                        df.at[i,"reasoning_disable_method"]=policies[m]["method"]
                atomic_csv(df,st["path"])
        atomic_json(
            {"blocked_models":sorted(blocked_reasoning_models),"created_at_utc":now()},
            meta/"blocked_reasoning_models.json"
        )

    print(f"\nFull-generation requests allowed after reasoning preflight: {len(active_jobs):,}")
    print(f"Blocked by reasoning policy: {len(jobs)-len(active_jobs):,}")

    # In targeted Mistral 3.1 repair mode, a failed provider-health search means
    # there is no trustworthy upstream to use. Stop before embeddings or Git push;
    # otherwise we'd publish empty response NPZs/CSVs as though the repair completed.
    if args.replace_mistral30 and not active_jobs:
        raise RuntimeError(
            "Mistral Small 3 replacement stopped: no OpenRouter provider passed "
            "generation-health validation. No embeddings or automatic Git push will run."
        )

    gres=await generate_all(key,states,active_jobs,policies) if active_jobs else {"new_success":0,"new_error":0,"reported_cost_usd":0.0}
    aud=generation_audit(states); atomic_csv(aud,meta/"generation_audit.csv"); print("\n=== GENERATION AUDIT ==="); print(aud.to_string(index=False)); print(gres)
    con=init_cache(repo/".fingerprint_cache"/"embeddings.sqlite3")
    imported=import_npz_cache(repo,con)
    if imported: print(f"[embedding] restored {imported:,} vectors from existing NPZ files")
    unique=collect_embed_texts(states); print(f"[embedding] unique required texts: {len(unique):,}")
    eres=await embed_missing(key,con,unique); manifest=write_npz(repo,states,prompts,con); con.close()
    print("\n=== EMBEDDING MANIFEST ==="); print(manifest.to_string(index=False)); print(eres)
    atomic_json({"temperature":TEMPERATURE,"top_p":TOP_P,"max_tokens":MAX_TOKENS,
                 "expected_output_tokens":EXPECTED_OUTPUT_TOKENS,"models":models,
                 "embedding_model":EMBEDDING_MODEL,"generation_concurrency":{"global":GEN_GLOBAL_CONCURRENCY,"per_model":GEN_PER_MODEL_CONCURRENCY},
                 "embedding_concurrency":EMBED_CONCURRENCY,"created_at_utc":now()},meta/"campaign_config.json")
    # Results are left on disk for review and an explicit commit.
    print("\nCampaign complete.")

def main():
    try: asyncio.run(amain())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed response CSV updates and embedding cache batches are already on disk. Re-run the same command to resume.")
        raise SystemExit(130)

if __name__=="__main__": main()
