from __future__ import annotations
import json, os, re, hashlib, tempfile, subprocess, getpass, time, csv
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

NULL_STRINGS={"","nan","none","null","<na>","n/a"}

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+","_",model)

def nonempty(v) -> bool:
    if v is None: return False
    s=str(v).strip()
    return bool(s) and s.lower() not in NULL_STRINGS

def text_hash(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

def stable_seed(*parts, modulo: int=100000) -> int:
    payload="|".join(map(str,parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],"big") % int(modulo)

def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=str(path.parent))
    os.close(fd)
    p=Path(tmp)
    try:
        p.write_text(text,encoding="utf-8")
        os.replace(p,path)
    finally:
        if p.exists():
            p.unlink(missing_ok=True)

def atomic_json(path: Path, obj):
    atomic_text(path,json.dumps(obj,indent=2,ensure_ascii=False,default=str))

def atomic_csv(df: pd.DataFrame, path: Path, index=False, compression=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    suffix=".tmp"
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=suffix,dir=str(path.parent))
    os.close(fd)
    p=Path(tmp)
    try:
        # Model/paraphrase text can contain arbitrary commas, quotes, newlines,
        # backslashes and Markdown. Use an explicit robust CSV dialect so an
        # unusual generation can never crash an incremental checkpoint write.
        df.to_csv(
            p,index=index,compression=compression,
            quoting=csv.QUOTE_ALL,quotechar='"',doublequote=True,
            escapechar="\\",lineterminator="\n"
        )
        os.replace(p,path)
    finally:
        if p.exists():
            p.unlink(missing_ok=True)

def atomic_parquet(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp.parquet",dir=str(path.parent))
    os.close(fd)
    p=Path(tmp)
    try:
        df.to_parquet(p,index=False)
        os.replace(p,path)
    finally:
        if p.exists():
            p.unlink(missing_ok=True)

def run(cmd, cwd: Path|None=None, env=None, input_text=None, check=True):
    print("[cmd]"," ".join(map(str,cmd)),flush=True)
    return subprocess.run(cmd,cwd=cwd,env=env,input=input_text,text=True,check=check)

def git_commit_push(repo: Path, paths: list[str], message: str):
    existing=[p for p in paths if (repo/p).exists()]
    if not existing:
        print("[git] nothing to add")
        return
    run(["git","add","--",*existing],cwd=repo)
    staged=subprocess.run(["git","diff","--cached","--name-only"],cwd=repo,text=True,capture_output=True,check=True).stdout.strip()
    if not staged:
        print("[git] no staged changes to commit")
        return
    print("[git] staged paths:\n"+staged)
    run(["git","commit","-m",message],cwd=repo)
    try:
        run(["git","push","origin","HEAD:main"],cwd=repo)
    except subprocess.CalledProcessError:
        print("\n[git] Push was rejected (likely origin/main advanced during the long run).")
        print("[git] Your completed results are safely committed locally. No force push was attempted.")
        print("[git] Inspect origin/main and merge/rebase safely before pushing.")
        raise

def get_openrouter_key():
    key=os.environ.get("OPENROUTER_API_KEY","").strip()
    if key:
        return key
    key=getpass.getpass("OpenRouter API key (hidden): ").strip()
    if not key:
        raise RuntimeError("OpenRouter API key is required for pending repairs/API phase")
    os.environ["OPENROUTER_API_KEY"]=key
    return key

class Timer:
    def __init__(self,label):
        self.label=label; self.t0=None
    def __enter__(self):
        self.t0=time.time()
        print(f"\n=== {self.label} ===")
        return self
    def __exit__(self,*exc):
        print(f"=== {self.label} finished in {(time.time()-self.t0)/60:.1f} min ===\n")
