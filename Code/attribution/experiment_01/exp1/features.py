from __future__ import annotations
import re, sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from .common import text_hash

WORD_RE=re.compile(r"(?u)\b\w+\b")
FUNCTION_WORDS=set("""
a an the and or but if while because as of at by for from in into on onto to with without about above below
is am are was were be been being do does did have has had can could may might must shall should will would
i me my mine we us our ours you your yours he him his she her hers it its they them their theirs this that
these those who whom whose which what where when why how not no nor so than then also however therefore
although though yet very more most less least some any each every both either neither another other such
""".split())
PRONOUNS=set("i me my mine we us our ours you your yours he him his she her hers it its they them their theirs".split())
MODALS=set("can could may might must shall should will would".split())
CONNECTIVES=set("and but or because although though however therefore moreover furthermore nevertheless meanwhile then thus hence while".split())

def tokens(text):
    return WORD_RE.findall(str(text))

def _ngrams(ws,n):
    return [tuple(ws[i:i+n]) for i in range(max(0,len(ws)-n+1))]

def repetition_ratio(ws,n):
    ng=_ngrams(ws,n)
    if not ng: return 0.0
    return 1.0-len(set(ng))/len(ng)

def mattr(ws,window=50):
    if not ws: return 0.0
    if len(ws)<=window: return len(set(ws))/len(ws)
    return float(np.mean([len(set(ws[i:i+window]))/window for i in range(len(ws)-window+1)]))

def behavioral_features(text):
    s=str(text); ws=tokens(s); lines=s.splitlines()
    sent_ends=re.findall(r"[.!?]+(?:\s|$)",s)
    sentence_count=max(1,len(sent_ends)) if s.strip() else 0
    paragraphs=[x for x in re.split(r"\n\s*\n",s) if x.strip()]
    headings=sum(bool(re.match(r"^\s{0,3}#{1,6}\s+",x)) for x in lines)
    bullets=sum(bool(re.match(r"^\s*(?:[-+*]|\d+[.)])\s+",x)) for x in lines)
    code_fences=s.count(chr(96)*3)+s.count("~~~")
    lens=[len(x) for x in re.findall(r"[^.!?]+[.!?]?",s) if x.strip()]
    return np.asarray([
        len(ws),len(s),sentence_count,len(paragraphs),np.mean(lens) if lens else 0,np.std(lens) if lens else 0,
        headings,bullets,code_fences,s.count("\n"),s.count("\n")/max(1,len(s)),
        s.count("#"),s.count("*"),s.count("-"),s.count("_"),s.count(chr(96)),
        s.count(","),s.count("."),s.count("!"),s.count("?"),s.count(":"),s.count(";"),
        s.count(chr(34))+s.count(chr(39)),repetition_ratio([w.lower() for w in ws],2),repetition_ratio([w.lower() for w in ws],3)
    ],dtype=np.float32)

def lexical_dense_features(text):
    ws=[w.lower() for w in tokens(text)]
    n=len(ws); cnt=Counter(ws); lens=[len(w) for w in ws]
    hapax=sum(v==1 for v in cnt.values())
    top=max(cnt.values()) if cnt else 0
    return np.asarray([
        n,len(cnt),len(cnt)/max(1,n),mattr(ws,10),mattr(ws,50),
        np.mean(lens) if lens else 0,np.std(lens) if lens else 0,
        hapax/max(1,len(cnt)),top/max(1,n),
        sum(w in FUNCTION_WORDS for w in ws)/max(1,n),
        sum(w in PRONOUNS for w in ws)/max(1,n),
        sum(w in MODALS for w in ws)/max(1,n),
        sum(w in CONNECTIVES for w in ws)/max(1,n),
        repetition_ratio(ws,1),repetition_ratio(ws,2),repetition_ratio(ws,3),
        np.mean([w.isdigit() for w in ws]) if ws else 0
    ],dtype=np.float32)

class PosCache:
    def __init__(self,path:Path):
        self.path=path; path.parent.mkdir(parents=True,exist_ok=True)
        self.con=sqlite3.connect(path)
        self.con.execute("CREATE TABLE IF NOT EXISTS pos_cache(hash TEXT PRIMARY KEY,pos TEXT NOT NULL)")
        self.con.commit(); self._nlp=None
    def close(self): self.con.close()
    def _load_nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
        return self._nlp
    def get_many(self,texts):
        out=[None]*len(texts); missing=[]; hashes=[text_hash(t) for t in texts]
        for i,h in enumerate(hashes):
            row=self.con.execute("SELECT pos FROM pos_cache WHERE hash=?",(h,)).fetchone()
            if row: out[i]=row[0]
            else: missing.append(i)
        if missing:
            docs=self._load_nlp().pipe([str(texts[i]) for i in missing],batch_size=128)
            for i,doc in zip(missing,docs):
                seq=" ".join(tok.pos_ or "X" for tok in doc if not tok.is_space)
                out[i]=seq
                self.con.execute("INSERT OR REPLACE INTO pos_cache(hash,pos) VALUES (?,?)",(hashes[i],seq))
            self.con.commit()
        return out

def _dense_stack(fn,texts):
    return np.vstack([fn(x) for x in texts]).astype(np.float32)

def _embedding_stack(df):
    vals=df["_embedding"].tolist()
    if any(v is None for v in vals): raise RuntimeError("missing embedding in feature matrix")
    X=np.vstack(vals).astype(np.float32)
    if not np.isfinite(X).all(): raise RuntimeError("non-finite embedding")
    return X

class FeatureSpace:
    def __init__(self,name,cfg,pos_cache:PosCache|None=None):
        self.name=name; self.cfg=cfg; self.pos_cache=pos_cache
        self.scaler=None; self.word_vec=None; self.char_vec=None; self.pos_vec=None
    def _make_tfidf(self):
        c=self.cfg["tfidf"]
        self.word_vec=TfidfVectorizer(lowercase=True,ngram_range=(int(c["word_ngram_min"]),int(c["word_ngram_max"])),
            max_features=int(c["word_max_features"]),min_df=int(c["min_df"]),sublinear_tf=bool(c["sublinear_tf"]),dtype=np.float32)
        self.char_vec=TfidfVectorizer(analyzer="char",lowercase=True,ngram_range=(int(c["char_ngram_min"]),int(c["char_ngram_max"])),
            max_features=int(c["char_max_features"]),min_df=int(c["min_df"]),sublinear_tf=bool(c["sublinear_tf"]),dtype=np.float32)
    def _fit_tfidf(self,texts):
        self._make_tfidf()
        return sp.hstack([self.word_vec.fit_transform(texts),self.char_vec.fit_transform(texts)],format="csr",dtype=np.float32)
    def _transform_tfidf(self,texts):
        return sp.hstack([self.word_vec.transform(texts),self.char_vec.transform(texts)],format="csr",dtype=np.float32)
    def _fit_pos(self,texts):
        if self.pos_cache is None: raise RuntimeError("POS cache required")
        seq=self.pos_cache.get_many(texts)
        self.pos_vec=TfidfVectorizer(lowercase=False,token_pattern=r"(?u)\b\w+\b",ngram_range=(1,3),min_df=2,max_features=2500,dtype=np.float32)
        return self.pos_vec.fit_transform(seq)
    def _transform_pos(self,texts):
        return self.pos_vec.transform(self.pos_cache.get_many(texts))
    def fit_transform(self,df):
        texts=df["text"].astype(str).tolist()
        if self.name=="behavioral":
            X=_dense_stack(behavioral_features,texts); self.scaler=StandardScaler().fit(X)
            return self.scaler.transform(X).astype(np.float32)
        if self.name=="stylometric":
            D=_dense_stack(lexical_dense_features,texts); self.scaler=StandardScaler().fit(D); P=self._fit_pos(texts)
            return sp.hstack([sp.csr_matrix(self.scaler.transform(D).astype(np.float32)),P],format="csr")
        if self.name=="tfidf": return self._fit_tfidf(texts)
        if self.name in {"embedding","centered_embedding"}:
            X=_embedding_stack(df); self.scaler=StandardScaler().fit(X)
            return self.scaler.transform(X).astype(np.float32)
        if self.name=="combined":
            B=_dense_stack(behavioral_features,texts); L=_dense_stack(lexical_dense_features,texts); E=_embedding_stack(df)
            D=np.hstack([B,L,E]).astype(np.float32); self.scaler=StandardScaler().fit(D)
            return sp.hstack([sp.csr_matrix(self.scaler.transform(D).astype(np.float32)),self._fit_pos(texts),self._fit_tfidf(texts)],format="csr")
        raise KeyError(self.name)
    def transform(self,df):
        texts=df["text"].astype(str).tolist()
        if self.name=="behavioral": return self.scaler.transform(_dense_stack(behavioral_features,texts)).astype(np.float32)
        if self.name=="stylometric":
            D=self.scaler.transform(_dense_stack(lexical_dense_features,texts)).astype(np.float32)
            return sp.hstack([sp.csr_matrix(D),self._transform_pos(texts)],format="csr")
        if self.name=="tfidf": return self._transform_tfidf(texts)
        if self.name in {"embedding","centered_embedding"}: return self.scaler.transform(_embedding_stack(df)).astype(np.float32)
        if self.name=="combined":
            B=_dense_stack(behavioral_features,texts); L=_dense_stack(lexical_dense_features,texts); E=_embedding_stack(df)
            D=self.scaler.transform(np.hstack([B,L,E]).astype(np.float32)).astype(np.float32)
            return sp.hstack([sp.csr_matrix(D),self._transform_pos(texts),self._transform_tfidf(texts)],format="csr")
        raise KeyError(self.name)

def attach_embedding_vectors(df,embedding_map):
    out=df.copy(); out["_embedding"]=[embedding_map.get(k) for k in out.row_key]
    return out

def centered_embeddings(df):
    out=df.copy(); centered={}
    for _,g in out.groupby("prompt_key",sort=False):
        vals=g["_embedding"].tolist()
        if any(v is None for v in vals): continue
        M=np.vstack(vals); mu=M.mean(axis=0)
        for k,v in zip(g.row_key,vals): centered[k]=(np.asarray(v,dtype=np.float32)-mu).astype(np.float32)
    out["_embedding"]=[centered.get(k) for k in out.row_key]
    return out
