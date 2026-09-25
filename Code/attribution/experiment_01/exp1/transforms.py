from __future__ import annotations
import re, unicodedata, hashlib, math
import numpy as np
import pandas as pd

_SENT_NLP=None

def _sent_nlp():
    global _SENT_NLP
    if _SENT_NLP is None:
        import spacy
        _SENT_NLP=spacy.blank("en"); _SENT_NLP.add_pipe("sentencizer")
    return _SENT_NLP

def edge_crop(text:str,n:int=15):
    # Remove exactly n whitespace-delimited tokens from each edge while
    # preserving every character (including newlines/Markdown) inside the kept
    # span. T1 must not accidentally perform T2's formatting intervention.
    s=str(text)
    spans=list(re.finditer(r"\S+",s))
    if len(spans)<=2*n: return None
    return s[spans[n].start():spans[-n-1].end()]

def remove_formatting(text:str):
    s=str(text)
    fence=chr(96)*3
    s=re.sub(re.escape(fence)+r"(?:[^\n"+chr(96)+r"]*)\n?","",s)
    s=s.replace(fence,"").replace("~~~","")
    s=re.sub(r"!\[([^\]]*)\]\([^)]*\)",r"\1",s)
    s=re.sub(r"\[([^\]]+)\]\([^)]*\)",r"\1",s)
    s=re.sub(r"<[^>]+>"," ",s)
    lines=[]
    for line in s.splitlines():
        line=re.sub(r"^\s{0,3}#{1,6}\s+","",line)
        line=re.sub(r"^\s*>+\s?","",line)
        line=re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+","",line)
        line=re.sub(r"^\s+","",line); lines.append(line)
    s=" ".join(lines)
    s=re.sub(r"(?<!\w)(?:\*\*|__)(.+?)(?:\*\*|__)(?!\w)",r"\1",s)
    s=re.sub(r"(?<!\w)(?:\*|_)(.+?)(?:\*|_)(?!\w)",r"\1",s)
    s=s.replace(chr(96),"")
    return re.sub(r"\s+"," ",s).strip()

def severe_surface(text:str):
    s=unicodedata.normalize("NFKC",str(text)).lower(); out=[]
    for ch in s:
        cat=unicodedata.category(ch)
        out.append(" " if cat.startswith("P") or cat.startswith("S") else ch)
    return re.sub(r"\s+"," ","".join(out)).strip()

def cumulative_views(raw:str,edge_words:int=15):
    t0=str(raw); t1=edge_crop(t0,edge_words)
    if t1 is None: return {"T0":t0,"T1":None,"T2":None,"T3":None}
    t2=remove_formatting(t1); t3=severe_surface(t2)
    return {"T0":t0,"T1":t1,"T2":t2,"T3":t3}

def transform_dataframe(df:pd.DataFrame,edge_words:int=15):
    rows=[]
    for r in df.itertuples():
        for view,text in cumulative_views(r.response,edge_words).items():
            rows.append({"dataset":r.dataset,"prompt_id":r.prompt_id,"prompt_key":r.prompt_key,"row_key":r.row_key,
                         "model":r.model,"fold":r.fold,"view":view,"text":text,
                         "eligible":text is not None and bool(str(text).strip())})
    return pd.DataFrame(rows)

def _shift_orphan_sentence_openers(text:str,spans):
    """Move clear opening quote/Markdown tokens to the following sentence.

    spaCy can occasionally return a span like '...caught her eye. "' followed
    by 'I promise ...'. If adjacent spans are rewritten, that opener can be
    lost or glued to the previous sentence. Only clear orphan openers move;
    real closing quotes remain attached to the sentence they close.
    """
    s=str(text); out=[list(x) for x in spans]
    for i in range(len(out)-1):
        a,b,_=out[i]; _,nb,_=out[i+1]
        old=s[a:b]
        m=re.search(r'([.!?])(?P<suffix>\s*(?:"|“|\*{1,3}|_{1,3}|`{1,3}))$',old)
        if not m:
            continue
        marker=m.group("suffix").strip()
        # An ASCII quote is closing punctuation when there is already an
        # unmatched opening quote earlier in this same span.
        if marker=='"' and old[:m.start("suffix")].count('"')%2==1:
            continue
        cut=a+m.start("suffix")
        if cut<=a or cut>=nb:
            continue
        out[i]=[a,cut,s[a:cut]]
        out[i+1]=[cut,nb,s[cut:nb]]
    return [tuple(x) for x in out if str(x[2]).strip()]

def sentence_spans(text:str):
    s=str(text)
    doc=_sent_nlp()(s)
    spans=[(x.start_char,x.end_char,s[x.start_char:x.end_char])
           for x in doc.sents if s[x.start_char:x.end_char].strip()]
    return _shift_orphan_sentence_openers(s,spans)

def _looks_like_structural_fragment(t:str):
    x=str(t).strip()
    if not x:
        return True
    if re.fullmatch(r'(?:[-+*•]|\d+[.)]|[A-Za-z][.)]|#{1,6}|`{3,}|~{3,})',x):
        return True
    if re.match(r'^#{1,6}\s+',x):
        return True
    if re.match(r'^(?:[-+*•]|\d+[.)])\s+',x):
        return True
    return False

def _looks_like_code_span(t:str):
    x=str(t).strip()
    if not x:
        return False
    if "```" in x or "~~~" in x:
        return True
    lines=[ln.strip() for ln in x.splitlines() if ln.strip()]
    if not lines:
        return False
    pat=re.compile(
        r'^(?:def |class |from \S+ import |import |if __name__|for |while |try:|except |'
        r'return\b|[A-Za-z_][\w.]*\s*=|[{}\[\]();]|</?\w+|\$ |>>> |#include\b|'
        r'public |private |function )'
    )
    hits=sum(bool(pat.search(ln)) for ln in lines)
    return hits/max(1,len(lines))>=0.50

def _eligible_p1_sentence(t:str):
    x=str(t).strip()
    if _looks_like_structural_fragment(x) or _looks_like_code_span(x):
        return False
    words=re.findall(r"\b[^\W\d_][\w’\'-]*\b",x,flags=re.UNICODE)
    alpha_chars=sum(ch.isalpha() for ch in x)
    # Exclude fragments such as "2.", "Note:", short labels, and syntax shards.
    return len(words)>=4 and alpha_chars>=12

def selected_sentence_indices(text:str,seed:int,dataset:str,prompt_id:str,model:str,fraction:float=1/3):
    spans=sentence_spans(text)
    if not spans:
        return [],spans
    candidates=[i for i,(_,_,sent) in enumerate(spans) if _eligible_p1_sentence(sent)]
    if not candidates:
        return [],spans
    # P1 rewrites one third of eligible natural-language sentences. Code,
    # headings, bullet markers, and structural fragments remain untouched.
    k=max(1,int(math.ceil(len(candidates)*fraction)))
    # Selection remains source-label agnostic. `model` stays in the signature
    # only for backward compatibility and is deliberately not used.
    h=hashlib.sha256(f"{seed}|{dataset}|{prompt_id}".encode()).digest()
    rng=np.random.default_rng(int.from_bytes(h[:8],"big",signed=False))
    chosen=rng.choice(np.asarray(candidates,dtype=int),size=min(k,len(candidates)),replace=False)
    return sorted(np.asarray(chosen,dtype=int).tolist()),spans

def apply_sentence_rewrites(text:str,spans,indices,rewrites:dict[int,str]):
    s=str(text); repl=[]
    for i in indices:
        if i not in rewrites or not str(rewrites[i]).strip():
            raise ValueError(f"missing rewrite for sentence {i}")
        a,b,old=spans[i]
        new=str(rewrites[i]).strip()

        # Preserve exact whitespace owned by the original sentence span.
        m1=re.match(r"^\s*",old); m2=re.search(r"\s*$",old)
        lead=m1.group(0) if m1 else ""
        trail=m2.group(0) if m2 else ""
        end=len(old)-len(trail) if trail else len(old)
        old_core=old[len(lead):end]
        new_core=new

        # Preserve boundary wrappers if the paraphraser omits them. This only
        # protects reconstruction syntax; it does not constrain word choice.
        if re.match(r'^(?:"|“)',old_core) and not re.match(r'^(?:"|“)',new_core):
            new_core=old_core[0]+new_core
        if re.search(r'(?:"|”)$',old_core) and not re.search(r'(?:"|”)$',new_core):
            new_core=new_core+old_core[-1]

        for mark in ("```","**","__","*","_","`"):
            if old_core.startswith(mark) and not new_core.startswith(mark):
                new_core=mark+new_core
            if old_core.endswith(mark) and not new_core.endswith(mark):
                new_core=new_core+mark

        repl.append((a,b,lead+new_core+trail))
    for a,b,new in sorted(repl,reverse=True):
        s=s[:a]+new+s[b:]
    return s

def controlled_paraphrase_view(text:str,edge_words:int=15):
    return cumulative_views(text,edge_words)["T3"]
