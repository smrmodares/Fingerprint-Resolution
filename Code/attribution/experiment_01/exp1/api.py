from __future__ import annotations
import asyncio, aiohttp, json, math, random, re, sqlite3, time
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz.fuzz import ratio as fuzz_ratio
from tqdm import tqdm
import tiktoken
from .common import text_hash, now_iso, atomic_csv, model_slug
from .transforms import selected_sentence_indices, apply_sentence_rewrites

CHAT_URL="https://openrouter.ai/api/v1/chat/completions"
EMBED_URL="https://openrouter.ai/api/v1/embeddings"
MODELS_URL="https://openrouter.ai/api/v1/models"
RETRYABLE={408,409,425,429,500,502,503,504}
_ENC=None

def enc():
    global _ENC
    if _ENC is None: _ENC=tiktoken.get_encoding("cl100k_base")
    return _ENC

def approx_tokens(text):
    try: return len(enc().encode(str(text)))
    except Exception: return max(1,len(str(text))//4)

def init_cache(path:Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS embeddings(
        hash TEXT PRIMARY KEY, dim INTEGER NOT NULL, vector BLOB NOT NULL, updated TEXT NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS paraphrases(
        row_key TEXT NOT NULL, kind TEXT NOT NULL, raw_hash TEXT NOT NULL, text TEXT,
        status TEXT NOT NULL, attempt INTEGER NOT NULL, selected_json TEXT, qc_json TEXT,
        api_json TEXT, updated TEXT NOT NULL, PRIMARY KEY(row_key,kind))""")
    con.commit(); return con

LEGACY_PARAPHRASER="cohere/command-r-08-2024"

def ensure_active_paraphraser(cache_path:Path,cfg):
    """Keep the active paraphrase cache scientifically single-model.

    Experiment 1 originally used Cohere Command-R.  If the configured
    paraphraser changes, archive every active paraphrase row before clearing the
    active table.  Embedding cache entries are left untouched because they are
    content-addressed and harmless; new paraphrases will simply create new
    hashes/vectors.
    """
    target=str(cfg["paraphrase_model"])
    con=init_cache(cache_path)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS experiment_meta(
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS paraphrases_archive(
            row_key TEXT NOT NULL, kind TEXT NOT NULL, raw_hash TEXT NOT NULL, text TEXT,
            status TEXT NOT NULL, attempt INTEGER NOT NULL, selected_json TEXT, qc_json TEXT,
            api_json TEXT, updated TEXT NOT NULL, paraphrase_model TEXT NOT NULL,
            archived_at TEXT NOT NULL)""")

        row=con.execute("SELECT value FROM experiment_meta WHERE key='active_paraphrase_model'").fetchone()
        current=str(row[0]) if row else ""
        n=int(con.execute("SELECT COUNT(*) FROM paraphrases").fetchone()[0])

        # Older caches predate the metadata table. They are known to have been
        # produced by the original frozen Cohere paraphraser.
        if not current and n:
            current=LEGACY_PARAPHRASER

        if current and current!=target and n:
            ts=now_iso()
            con.execute("""INSERT INTO paraphrases_archive
                (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated,paraphrase_model,archived_at)
                SELECT row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated,?,?
                FROM paraphrases""",(current,ts))
            con.execute("DELETE FROM paraphrases")
            print(f"[paraphrase model switch] archived {n:,} active rows from {current}; "
                  f"starting a clean paraphrase set with {target}.")
        elif current and current!=target:
            print(f"[paraphrase model switch] active cache was {current} but contained no rows; switching to {target}.")

        con.execute("""INSERT OR REPLACE INTO experiment_meta(key,value,updated)
            VALUES ('active_paraphrase_model',?,?)""",(target,now_iso()))
        con.commit()
        return {"previous_model":current or None,"active_model":target,"archived_rows":n if current and current!=target else 0}
    finally:
        con.close()

def prepare_paraphraser_cache(cache_path:Path,cfg,archive_dir:Path):
    """Keep the active paraphrase cache homogeneous in model *and prompt version*.

    Any previous-model rows or rows produced by an older paraphrase-prompt
    version are exported to a verified CSV before the active table is cleared.
    Embeddings remain content-addressed and untouched.
    """
    target=str(cfg["paraphrase_model"])
    target_version=str(cfg.get("paraphrase_prompt_version","unversioned"))
    archive_dir=Path(archive_dir); archive_dir.mkdir(parents=True,exist_ok=True)
    con=init_cache(cache_path)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS experiment_meta(
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS paraphrases_archive(
            row_key TEXT NOT NULL, kind TEXT NOT NULL, raw_hash TEXT NOT NULL, text TEXT,
            status TEXT NOT NULL, attempt INTEGER NOT NULL, selected_json TEXT, qc_json TEXT,
            api_json TEXT, updated TEXT NOT NULL, paraphrase_model TEXT NOT NULL,
            archived_at TEXT NOT NULL)""")

        row=con.execute("SELECT value FROM experiment_meta WHERE key='active_paraphrase_model'").fetchone()
        current=str(row[0]) if row else ""
        vrow=con.execute("SELECT value FROM experiment_meta WHERE key='active_paraphrase_prompt_version'").fetchone()
        current_version=str(vrow[0]) if vrow else ""
        n=int(con.execute("SELECT COUNT(*) FROM paraphrases").fetchone()[0])

        if not current and n:
            current=LEGACY_PARAPHRASER

        model_changed=bool(current and current!=target)
        prompt_changed=bool(
            n and current==target and current_version!=target_version
        )
        reset=model_changed or prompt_changed
        reason=(
            "model_changed" if model_changed else
            "prompt_version_changed" if prompt_changed else
            None
        )

        info={
            "previous_model":current or None,
            "previous_prompt_version":current_version or None,
            "active_model":target,
            "active_prompt_version":target_version,
            "archived_rows":0,
            "archive_csv":None,
            "reset_reason":reason,
        }

        if reset and n:
            df=pd.read_sql_query(
                """SELECT row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,
                          api_json,updated FROM paraphrases ORDER BY kind,row_key""",con)
            df["paraphrase_model"]=current or "unknown"
            df["paraphrase_prompt_version"]=current_version or "unversioned"
            old_tag=model_slug(current or "unknown")
            old_ver=model_slug(current_version or "unversioned")
            new_tag=model_slug(target)
            new_ver=model_slug(target_version)
            archive_path=archive_dir/f"{old_tag}__{old_ver}__before__{new_tag}__{new_ver}.csv.gz"
            atomic_csv(df,archive_path,compression="gzip")
            check=pd.read_csv(archive_path,compression="gzip")
            if len(check)!=n:
                raise RuntimeError(
                    f"Paraphrase archive verification failed: expected {n} rows, wrote {len(check)}"
                )

            ts=now_iso()
            con.execute("""INSERT INTO paraphrases_archive
                (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,
                 updated,paraphrase_model,archived_at)
                SELECT row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,
                       updated,?,? FROM paraphrases""",(current or "unknown",ts))
            con.execute("DELETE FROM paraphrases")
            con.commit()

            info.update({"archived_rows":n,"archive_csv":str(archive_path)})
            print(f"[paraphrase cache reset] reason={reason}; archived {n:,} rows to {archive_path}")
            print(
                f"[paraphrase cache reset] starting clean with model={target} "
                f"prompt_version={target_version}; all P1/P2 under the corrected protocol will be regenerated."
            )

        con.execute("""INSERT OR REPLACE INTO experiment_meta(key,value,updated)
            VALUES ('active_paraphrase_model',?,?)""",(target,now_iso()))
        con.execute("""INSERT OR REPLACE INTO experiment_meta(key,value,updated)
            VALUES ('active_paraphrase_prompt_version',?,?)""",(target_version,now_iso()))
        con.commit()
        return info
    finally:
        con.close()

def embedding_get(con,h):
    row=con.execute("SELECT dim,vector FROM embeddings WHERE hash=?",(h,)).fetchone()
    if row is None: return None
    return np.frombuffer(row[1],dtype=np.float32,count=int(row[0])).copy()

def embedding_put(con,h,v):
    a=np.asarray(v,dtype=np.float32)
    con.execute("INSERT OR REPLACE INTO embeddings(hash,dim,vector,updated) VALUES (?,?,?,?)",
                (h,len(a),a.tobytes(),now_iso()))

def para_get(con,row_key,kind,raw_hash):
    row=con.execute("SELECT text,status,attempt,selected_json,qc_json,api_json FROM paraphrases WHERE row_key=? AND kind=? AND raw_hash=?",
                    (row_key,kind,raw_hash)).fetchone()
    if row is None: return None
    return {"text":row[0],"status":row[1],"attempt":row[2],
            "selected_json":row[3],"qc_json":row[4],"api_json":row[5]}

def para_put(con,row_key,kind,raw_hash,text,status,attempt,selected=None,qc=None,api=None):
    con.execute("""INSERT OR REPLACE INTO paraphrases
        (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (row_key,kind,raw_hash,text,status,int(attempt),
         json.dumps(selected,ensure_ascii=False) if selected is not None else None,
         json.dumps(qc,ensure_ascii=False) if qc is not None else None,
         json.dumps(api,ensure_ascii=False) if api is not None else None,now_iso()))
    con.commit()


def import_colab_phase3_bundle(cache_path:Path, import_dir:Path):
    """Import portable Colab Phase-3 embeddings/paraphrase QC into the local cache.

    The bundle is intentionally stored as small NPZ shards + a gzipped CSV so it
    can be versioned/pulled without committing the machine-local SQLite cache.
    """
    import_dir=Path(import_dir)
    if not import_dir.exists():
        return {"embedding_shards":0,"embeddings_imported":0,"paraphrases_imported":0}

    con=init_cache(cache_path)
    shards=sorted((import_dir/"embedding_shards").glob("*.npz"))
    imported=0
    try:
        for fp in shards:
            with np.load(fp,allow_pickle=False) as z:
                hashes=np.asarray(z["hashes"]).astype(str)
                vecs=np.asarray(z["embeddings"],dtype=np.float32)
                if vecs.ndim!=2 or len(hashes)!=len(vecs):
                    raise RuntimeError(f"{fp}: malformed embedding shard")
                for h,v in zip(hashes,vecs):
                    if not h or not np.isfinite(v).all() or np.linalg.norm(v)<=0:
                        continue
                    if embedding_get(con,h) is None:
                        embedding_put(con,h,v); imported+=1
            con.commit()
    finally:
        con.close()

    pcount=0
    patch=import_dir/"paraphrase_cache_patch.csv.gz"
    if patch.exists():
        pdf=pd.read_csv(patch,compression="gzip")
        required={"row_key","kind","raw_hash","text","status","attempt"}
        if not required.issubset(pdf.columns):
            raise RuntimeError(f"{patch}: missing columns {sorted(required-set(pdf.columns))}")
        con=init_cache(cache_path)
        try:
            for r in pdf.itertuples(index=False):
                def _j(v):
                    if v is None or (isinstance(v,float) and np.isnan(v)) or not str(v).strip():
                        return None
                    try: return json.loads(str(v))
                    except Exception: return None
                selected=_j(getattr(r,"selected_json",None))
                qc=_j(getattr(r,"qc_json",None))
                api=_j(getattr(r,"api_json",None))
                para_put(con,str(r.row_key),str(r.kind),str(r.raw_hash),str(r.text),
                         str(r.status),int(r.attempt),selected,qc,api)
                pcount+=1
        finally:
            con.close()

    print(f"[colab import] shards={len(shards)} embeddings_imported={imported} paraphrases_imported={pcount}")
    return {"embedding_shards":len(shards),"embeddings_imported":imported,"paraphrases_imported":pcount}

async def model_prices():
    try:
        async with aiohttp.ClientSession(trust_env=True) as s:
            async with s.get(MODELS_URL,timeout=60) as r:
                data=await r.json()
        return {x.get("id"):x for x in data.get("data",[])}
    except Exception:
        return {}

def _price(meta,kind,fallback):
    try:
        x=float((meta.get("pricing") or {}).get(kind))
        return x if np.isfinite(x) else fallback
    except Exception: return fallback

def code_heavy_stats(text,cfg=None):
    """Conservative heuristic used only to relax textual-similarity QC."""
    s=str(text)
    q=(cfg or {}).get("paraphrase_qc",{})
    nchar=max(1,len(s))
    fenced=sum(len(m.group(0)) for m in re.finditer(r"```[\s\S]*?```",s))
    fenced_frac=fenced/nchar

    lines=[ln for ln in s.splitlines() if ln.strip()]
    code_like=0
    code_pat=re.compile(
        r"^\s*(?:def |class |from \S+ import |import |if __name__|for |while |try:|except |return\b|"
        r"[A-Za-z_][\w.]*\s*=|[{}\[\]();]|</?\w+|\$ |>>> |#include\b|public |private |function )"
    )
    for ln in lines:
        if code_pat.search(ln):
            code_like+=1
    line_frac=code_like/max(1,len(lines))

    is_code=(
        fenced_frac>=float(q.get("code_heavy_min_fenced_char_fraction",0.20))
        or (
            len(lines)>=8
            and line_frac>=float(q.get("code_heavy_min_code_line_fraction",0.35))
        )
    )
    return {
        "code_heavy":bool(is_code),
        "fenced_code_char_fraction":float(fenced_frac),
        "code_like_line_fraction":float(line_frac),
    }

def local_para_qc(original,rewrite,kind,selected_original=None,cfg=None):
    cfg=cfg or {}; q=cfg.get("paraphrase_qc",{})
    if rewrite is None or not str(rewrite).strip():
        return False,{"reason":"empty"}
    ow=max(1,len(str(original).split())); rw=max(1,len(str(rewrite).split())); lr=rw/ow
    nums_o=sorted(re.findall(r"(?<!\w)[+-]?(?:\d+(?:[.,]\d+)*)",str(original)))
    nums_r=sorted(re.findall(r"(?<!\w)[+-]?(?:\d+(?:[.,]\d+)*)",str(rewrite)))
    nums_r_norm={x.replace(",","").replace("_","") for x in nums_r}
    nums_ok=all(x.replace(",","").replace("_","") in nums_r_norm for x in nums_o)
    sim=fuzz_ratio(str(original),str(rewrite))/100.0
    cstats=code_heavy_stats(original,cfg)
    if kind=="P2":
        sim_limit=float(
            q.get("max_sequence_similarity_p2_code",0.98)
            if cstats["code_heavy"]
            else q.get("max_sequence_similarity_p2",0.85)
        )
    else:
        sim_limit=None
    ok=float(q.get("hard_length_ratio_low",.75))<=lr<=float(q.get("hard_length_ratio_high",1.25)) and nums_ok
    if kind=="P2":
        ok=ok and sim<=sim_limit
    details={
        "length_ratio":lr,
        "numbers_preserved":nums_ok,
        "sequence_similarity":sim,
        "sequence_similarity_limit":sim_limit,
        **cstats,
    }
    return ok,details

def full_prompt(text,feedback=""):
    ow=max(1,len(str(text).split()))
    lo=max(1,int(round(ow*.85))); hi=max(lo,int(round(ow*1.15)))
    return f"""You are a controlled paraphrasing system used for a scientific text-transformation experiment.
Rewrite the supplied text thoroughly while preserving its meaning exactly.

Requirements:
- Rewrite wording and sentence structure throughout the passage. Do not merely replace a few words with synonyms.
- Preserve every factual claim, named entity, number, example, qualification, uncertainty, instruction, and conclusion.
- Do not add new information, explanations, opinions, or facts.
- Do not remove information or summarize.
- Preserve the original language, tone, level of formality, and broad paragraph/list organization.
- The original has approximately {ow} whitespace-delimited words. Target {lo}-{hi} words; do not compress or expand the content.
- Do not add an introduction such as 'Here is the paraphrased version.'
- Return only the rewritten text.
""" + (("\nAdditional correction: "+feedback+"\n") if feedback else "") + "\nTEXT TO PARAPHRASE:\n"+str(text)

def partial_prompt(text,indices,spans,feedback=""):
    # Frozen design: each target sentence is requested separately.  The caller
    # passes a single index here, while still providing the full passage for
    # context so untouched sentences never have to be regenerated.
    targets=[]
    for i in indices:
        sent=spans[i][2]
        wc=max(1,len(str(sent).split()))
        targets.append({"index":int(i),"sentence":sent,"approx_words":wc})
    return """You are performing controlled partial editing for a scientific experiment.
The full passage is provided for context. Rewrite ONLY the single target sentence listed below.
Substantially change its wording and syntax while preserving its meaning, facts, entities, numbers,
qualifications, references, tone, and approximately the same sentence length.
Do not rewrite or return any non-target sentence.
Return valid JSON only, exactly in this form:
{"rewrites":[{"index":0,"text":"replacement sentence"}]}
Use the supplied target index. Do not use Markdown fences.
""" + (("\nAdditional correction: "+feedback+"\n") if feedback else "") + "\nFULL PASSAGE:\n"+str(text)+"\n\nTARGET:\n"+json.dumps(targets,ensure_ascii=False)

def _extract_json(s):
    s=str(s).strip()
    try: return json.loads(s)
    except Exception:
        a=s.find("{"); b=s.rfind("}")
        if a>=0 and b>a: return json.loads(s[a:b+1])
        raise

async def _chat_one(session,key,model,prompt,cfg):
    # GPT-4o-mini is a non-reasoning model. Also explicitly request no
    # reasoning material from OpenRouter and fail closed if a provider ever
    # reports positive reasoning-token usage.
    payload={"model":model,"messages":[{"role":"user","content":prompt}],
             "temperature":float(cfg["paraphrase_temperature"]),"top_p":float(cfg["paraphrase_top_p"]),
             "max_tokens":int(cfg["paraphrase_max_tokens"]),"usage":{"include":True},
             "include_reasoning":False}
    headers={"Authorization":f"Bearer {key}","Content-Type":"application/json","X-Title":"LLM Fingerprint Experiment 1"}
    last=""
    for attempt in range(1,int(cfg["api"]["max_retries"])+1):
        try:
            async with session.post(CHAT_URL,headers=headers,json=payload,timeout=int(cfg["api"]["timeout_seconds"])) as r:
                txt=await r.text()
                try:data=json.loads(txt)
                except Exception:data={"raw":txt}
                if r.status==200:
                    msg=(data.get("choices") or [{}])[0].get("message",{}) or {}
                    usage=data.get("usage") or {}
                    det=usage.get("completion_tokens_details") or usage.get("completionTokensDetails") or {}
                    rt=det.get("reasoning_tokens",det.get("reasoningTokens",0)) or 0
                    try: rt=float(rt)
                    except Exception: rt=0.0
                    if rt>0:
                        raise RuntimeError(f"reasoning tokens unexpectedly returned by {model}: {rt}")
                    if msg.get("reasoning") not in (None,"",[],{}) or msg.get("reasoning_details") not in (None,"",[],{}):
                        raise RuntimeError(f"reasoning content unexpectedly returned by {model}")
                    content=str(msg.get("content") or "")
                    if content.strip(): return True,content,data
                    last="empty completion"
                else:
                    last=f"HTTP {r.status}: {str(data)[:800]}"
                    if r.status not in RETRYABLE: break
        except Exception as e: last=f"{type(e).__name__}: {e}"
        if attempt<int(cfg["api"]["max_retries"]): await asyncio.sleep(min(2**(attempt-1),30)+random.random())
    return False,"",{"error":last}

async def generate_paraphrases(raw_df,cfg,key,cache_path:Path,force_keys:set[tuple[str,str]]|None=None):
    con=init_cache(cache_path); force_keys=force_keys or set(); jobs=[]
    for r in raw_df.itertuples():
        rh=text_hash(r.response)
        for kind in ("P1","P2"):
            old=para_get(con,r.row_key,kind,rh)
            if (r.row_key,kind) not in force_keys and old and old["status"] in {"accepted_local","accepted_semantic"} and old["text"]:
                continue
            if old and int(old["attempt"])>=int(cfg["paraphrase_max_attempts"]) and old["status"] in {"failed_local","needs_retry_semantic"}:
                continue
            jobs.append({"row_key":r.row_key,"kind":kind,"raw_hash":rh,"dataset":r.dataset,
                         "prompt_id":r.prompt_id,"model":r.model,"raw":r.response,
                         "old_status":old["status"] if old else "",
                         "start_attempt":int(old["attempt"]+1) if old else 1})
    if not jobs:
        con.close(); return
    sem=asyncio.Semaphore(int(cfg["api"]["paraphrase_concurrency"]))
    async def work(session,j):
        old_status=str(j.get("old_status") or "")
        feedback=""
        if old_status=="needs_retry_semantic":
            feedback=(
                "The previous rewrite changed the semantic content too much. "
                "Make this retry more conservative: preserve every proposition, relation, "
                "qualification and conclusion while still changing wording and syntax."
            )
        last="paraphrase validation exhausted retry budget"

        for attempt in range(j["start_attempt"],int(cfg["paraphrase_max_attempts"])+1):
            try:
                if j["kind"]=="P1":
                    idx,spans=selected_sentence_indices(
                        j["raw"],int(cfg["seed"]),j["dataset"],j["prompt_id"],j["model"],float(cfg["p1_fraction"])
                    )
                    if not idx:
                        # Pure-code / structure-only responses may contain no
                        # eligible natural-language P1 target. P1 then leaves
                        # the response unchanged rather than wasting retries
                        # trying to paraphrase executable syntax.
                        final=str(j["raw"])
                        selected={"indices":[],"reason":"no_eligible_prose_sentences"}
                        api={"mode":"no_eligible_prose_noop","targets":0}
                        qok,qc=local_para_qc(j["raw"],final,j["kind"],cfg=cfg)
                        qc["p1_noop_no_eligible_prose"]=True
                        if not qok:
                            raise RuntimeError(f"no-op P1 failed local QC unexpectedly: {qc}")
                        return {**j,"ok":True,"text":final,"attempt":attempt,
                                "selected":selected,"qc":qc,"api":api}

                    # Rewrite each selected sentence independently, exactly as
                    # specified by the frozen P1 intervention.  This avoids one
                    # multi-target JSON response causing unrelated targets to
                    # fail together and substantially improves QC reliability.
                    got={}
                    ss=[]
                    for target_i in idx:
                        prompt=partial_prompt(j["raw"],[target_i],spans,feedback)
                        async with sem:
                            ok,content,data=await _chat_one(session,key,cfg["paraphrase_model"],prompt,cfg)
                        if not ok:
                            raise RuntimeError(data.get("error","request failed"))
                        obj=_extract_json(content)
                        one={int(x["index"]):str(x["text"]) for x in obj.get("rewrites",[])}
                        if set(one)!={target_i}:
                            raise RuntimeError(f"rewrite index mismatch expected={[target_i]} got={sorted(one)}")
                        sim=fuzz_ratio(spans[target_i][2],one[target_i])/100.0
                        cstats=code_heavy_stats(j["raw"],cfg)
                        sim_limit=float(
                            cfg["paraphrase_qc"].get("max_sequence_similarity_p1_sentence_code",0.98)
                            if cstats["code_heavy"]
                            else cfg["paraphrase_qc"]["max_sequence_similarity_p1_sentence"]
                        )
                        if sim>sim_limit:
                            raise RuntimeError(
                                f"partial rewrite too similar for target {target_i}: "
                                f"{sim:.4f} > {sim_limit:.4f} (code_heavy={cstats['code_heavy']})"
                            )
                        got[target_i]=one[target_i]
                        ss.append(sim)

                    final=apply_sentence_rewrites(j["raw"],spans,idx,got)
                    selected={"indices":idx,"sentence_similarities":ss}
                    api={"mode":"per_sentence_independent","targets":len(idx)}
                else:
                    idx=[]; spans=[]
                    prompt=full_prompt(j["raw"],feedback)
                    async with sem:
                        ok,content,data=await _chat_one(session,key,cfg["paraphrase_model"],prompt,cfg)
                    if not ok:
                        raise RuntimeError(data.get("error","request failed"))
                    final=content.strip(); selected=None; api=data

                qok,qc=local_para_qc(j["raw"],final,j["kind"],cfg=cfg)
                if not qok:
                    last=f"local paraphrase QC failed: {qc}"
                    ow=max(1,len(str(j["raw"]).split()))
                    rw=max(1,len(str(final).split()))
                    q=cfg["paraphrase_qc"]
                    reasons=[]
                    if rw/ow<float(q["hard_length_ratio_low"]):
                        reasons.append(
                            f"The previous rewrite was too short ({rw} vs original {ow} words). "
                            f"Preserve all content and aim for {int(round(ow*float(q['target_length_ratio_low'])))}-"
                            f"{int(round(ow*float(q['target_length_ratio_high'])))} words."
                        )
                    elif rw/ow>float(q["hard_length_ratio_high"]):
                        reasons.append(
                            f"The previous rewrite was too long ({rw} vs original {ow} words). "
                            f"Keep all content but aim for {int(round(ow*float(q['target_length_ratio_low'])))}-"
                            f"{int(round(ow*float(q['target_length_ratio_high'])))} words."
                        )
                    if not qc.get("numbers_preserved",True):
                        reasons.append("Preserve every numeric value exactly in meaning; do not omit any number.")
                    if (
                        j["kind"]=="P2"
                        and qc.get("sequence_similarity_limit") is not None
                        and float(qc.get("sequence_similarity",0))>float(qc["sequence_similarity_limit"])
                    ):
                        if qc.get("code_heavy",False):
                            reasons.append(
                                "Rewrite the surrounding explanatory prose more where practical, "
                                "but do not alter executable code merely to force textual difference."
                            )
                        else:
                            reasons.append(
                                "Restructure the wording and syntax more substantially; "
                                "the previous version was too textually similar."
                            )
                    feedback=" ".join(reasons) or (
                        "The previous rewrite failed validation. Preserve all content and numbers, "
                        "keep approximately the same length, and follow the rewrite requirements exactly."
                    )
                    continue

                return {**j,"ok":True,"text":final,"attempt":attempt,"selected":selected,"qc":qc,"api":api}
            except Exception as e:
                feedback=(
                    f"Previous attempt failed validation ({e}). Follow the requirements exactly. "
                    "Preserve all semantics and numbers, keep approximately the same length, "
                    "and make a substantial but faithful rewrite."
                )
                last=str(e)

        return {**j,"ok":False,"text":"","attempt":int(cfg["paraphrase_max_attempts"]),
                "selected":None,"qc":{"reason":last},"api":{"error":last}}
    headers={}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),connector=aiohttp.TCPConnector(limit=int(cfg["api"]["paraphrase_concurrency"])*2),trust_env=True) as session:
        tasks=[asyncio.create_task(work(session,j)) for j in jobs]
        bar=tqdm(total=len(tasks),desc="Paraphrasing",unit="response"); okn=err=0
        try:
            for fut in asyncio.as_completed(tasks):
                x=await fut
                status="accepted_local" if x["ok"] else "failed_local"
                para_put(con,x["row_key"],x["kind"],x["raw_hash"],x["text"],status,x["attempt"],x["selected"],x["qc"],x["api"])
                okn+=int(x["ok"]); err+=int(not x["ok"]); bar.update(1); bar.set_postfix(ok=okn,err=err)
        finally: bar.close(); con.close()

def load_paraphrase_df(raw_df,cache_path:Path):
    con=init_cache(cache_path); rows=[]
    for r in raw_df.itertuples():
        rh=text_hash(r.response)
        for kind in ("P1","P2"):
            q=para_get(con,r.row_key,kind,rh)
            if q and q["text"] and q["status"] in {"accepted_local","accepted_semantic"}:
                rows.append({"row_key":r.row_key,"dataset":r.dataset,"prompt_id":r.prompt_id,"prompt_key":r.prompt_key,
                             "model":r.model,"fold":r.fold,"view":kind,"text":q["text"],"status":q["status"],
                             "attempt":q["attempt"],"qc_json":q["qc_json"],"selected_json":q["selected_json"]})
    con.close(); return pd.DataFrame(rows)

def set_semantic_status(cache_path:Path,row_key,kind,raw_hash,status,qc_update):
    con=init_cache(cache_path)
    q=para_get(con,row_key,kind,raw_hash)
    if q:
        try: qc=json.loads(q["qc_json"] or "{}")
        except Exception: qc={}
        qc.update(qc_update)
        para_put(con,row_key,kind,raw_hash,q["text"],status,q["attempt"],json.loads(q["selected_json"]) if q["selected_json"] else None,qc,json.loads(q["api_json"]) if q.get("api_json") else None)
    con.close()

def _prepare_embed(text,cfg):
    ids=enc().encode(str(text)); maxn=int(cfg["embedding_max_tokens"])
    if len(ids)>maxn: ids=ids[:maxn]
    sent=enc().decode(ids); return sent,text_hash(sent),len(ids)

async def embed_texts(texts,cfg,key,cache_path:Path):
    con=init_cache(cache_path); unique={}
    for t in texts:
        sent,h,n=_prepare_embed(t,cfg)
        if embedding_get(con,h) is None: unique.setdefault(h,(sent,n))
    pending=[(h,*v) for h,v in unique.items()]
    if not pending: con.close(); return
    bs=int(cfg["api"]["embedding_batch_size"]); batches=[pending[i:i+bs] for i in range(0,len(pending),bs)]
    sem=asyncio.Semaphore(int(cfg["api"]["embedding_concurrency"]))
    headers={"Authorization":f"Bearer {key}","Content-Type":"application/json","X-Title":"LLM Fingerprint Experiment 1"}
    async def one(session,idx,batch):
        payload={"model":cfg["embedding_model"],"input":[x[1] for x in batch],"encoding_format":"float"}; last=""
        for attempt in range(1,int(cfg["api"]["max_retries"])+1):
            try:
                async with sem:
                    async with session.post(EMBED_URL,headers=headers,json=payload,timeout=int(cfg["api"]["timeout_seconds"])) as r:
                        txt=await r.text()
                        try:data=json.loads(txt)
                        except Exception:data={"raw":txt}
                        if r.status==200:
                            items=sorted(data.get("data",[]),key=lambda x:x.get("index",0))
                            if len(items)!=len(batch): raise RuntimeError(f"expected {len(batch)} vectors got {len(items)}")
                            return idx,batch,True,[x["embedding"] for x in items],""
                        last=f"HTTP {r.status}: {str(data)[:800]}"
                        if r.status not in RETRYABLE: break
            except Exception as e:last=f"{type(e).__name__}: {e}"
            if attempt<int(cfg["api"]["max_retries"]): await asyncio.sleep(min(2**(attempt-1),30)+random.random())
        return idx,batch,False,None,last
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),connector=aiohttp.TCPConnector(limit=int(cfg["api"]["embedding_concurrency"])*2),trust_env=True) as session:
        tasks=[asyncio.create_task(one(session,i,b)) for i,b in enumerate(batches)]
        bar=tqdm(total=len(pending),desc="Embedding",unit="text"); okn=err=0
        try:
            for fut in asyncio.as_completed(tasks):
                _,batch,ok,vecs,error=await fut
                if ok:
                    for item,v in zip(batch,vecs): embedding_put(con,item[0],v)
                    con.commit(); okn+=len(batch)
                else:
                    # retry each failed batch item individually so one pathological text does not poison its peers
                    for item in batch:
                        _,bb,ok1,vv,er=await one(session,-1,[item])
                        if ok1: embedding_put(con,item[0],vv[0]); con.commit(); okn+=1
                        else: err+=1; print(f"\n[embedding error] {item[0][:12]} {er}")
                bar.update(len(batch)); bar.set_postfix(ok=okn,err=err)
        finally: bar.close(); con.close()

def vector_for_text(con,text,cfg):
    sent,h,_=_prepare_embed(text,cfg); return embedding_get(con,h)

def export_paraphrase_audit(cache_path:Path,out_path:Path):
    con=init_cache(cache_path)
    df=pd.read_sql_query("SELECT row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated FROM paraphrases ORDER BY kind,row_key",con)
    con.close()
    out_path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out_path,index=False,compression="gzip",quoting=1,doublequote=True,escapechar="\\")
    return df

def estimate_plan(raw_df,local_views,cfg,cache_path:Path):
    con=init_cache(cache_path); para_in=para_out=0; para_n=0
    for r in raw_df.itertuples():
        rh=text_hash(r.response); base=approx_tokens(r.response)
        for kind in ("P1","P2"):
            old=para_get(con,r.row_key,kind,rh)
            # A locally accepted cached paraphrase needs semantic QC/embedding,
            # not another paraphrase call unless semantic QC later rejects it.
            if not (old and old["status"] in {"accepted_local","accepted_semantic"} and old["text"]):
                if not (old and int(old["attempt"])>=int(cfg["paraphrase_max_attempts"]) and old["status"] in {"failed_local","needs_retry_semantic"}):
                    para_n+=1; para_in+=base+220; para_out+=int(base*(0.36 if kind=="P1" else 1.05))
    embed_tokens=0; embed_n=0
    known=[]
    for vdf in local_views.values():
        known.extend(vdf.text.dropna().astype(str).tolist())
    for t in known:
        sent,h,n=_prepare_embed(t,cfg)
        if embedding_get(con,h) is None: embed_n+=1; embed_tokens+=n
    # Estimate unknown P1/P2 and controlled endpoints at roughly original length.
    unknown_embed_views=4
    for r in raw_df.itertuples():
        base=min(approx_tokens(r.response),int(cfg["embedding_max_tokens"]))
        embed_n+=unknown_embed_views; embed_tokens+=unknown_embed_views*base
    con.close()
    return {"paraphrase_requests":para_n,"paraphrase_input_tokens":para_in,"paraphrase_output_tokens":para_out,
            "embedding_requests_est":embed_n,"embedding_tokens_est":embed_tokens}

async def priced_plan(plan,cfg):
    md=await model_prices()
    para_id=cfg["paraphrase_model"]; emb_id=cfg["embedding_model"]
    pm=md.get(para_id,{})
    em=md.get(emb_id,{})
    pin=_price(pm,"prompt",float(cfg["api"]["fallback_prompt_price_per_token"]))
    pout=_price(pm,"completion",float(cfg["api"]["fallback_completion_price_per_token"]))
    # Embedding models are billed on input/prompt tokens. Prefer live metadata;
    # fall back only if OpenRouter's metadata endpoint is temporarily unavailable.
    ep=_price(em,"prompt",float(cfg["api"]["fallback_embedding_price_per_token"]))
    pc=plan["paraphrase_input_tokens"]*pin+plan["paraphrase_output_tokens"]*pout
    ec=plan["embedding_tokens_est"]*ep
    p=dict(plan); p.update({
        "paraphrase_model":para_id,
        "paraphrase_model_seen_live":bool(pm),
        "embedding_model":emb_id,
        "embedding_model_seen_live":bool(em),
        "paraphrase_prompt_price_per_M":pin*1e6,
        "paraphrase_completion_price_per_M":pout*1e6,
        "embedding_price_per_M":ep*1e6,
        "projected_paraphrase_usd":pc,
        "projected_embedding_usd":ec,
        "projected_total_usd":pc+ec
    })
    return p
