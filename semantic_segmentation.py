#!/usr/bin/env python3
"""Structure-aware semantic segmentation of Song Exploder Cleaning V5 CSV.
Q&A/narrative base units -> split oversized units -> merge adjacent units.
Default SBERT; --backend tfidf is an offline lexical baseline for testing only.
Final segment_text contains ALL guest speech in original order, no host/labels.
Python 3.9+; pip install numpy sentence-transformers scikit-learn
"""
from __future__ import annotations
import argparse, csv, re, json
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
import numpy as np

BACKCHANNEL = re.compile(r"(?:yeah|yes|yep|right|okay|ok|mm[- ]?hmm|mhm|hmm|uh[- ]?huh|sure|exactly|wow|oh|ah|huh|i see|uh|um|totally|nice|no|oh yeah|oh wow|yeah yeah)[.!…\s]*", re.I)
ABBR = re.compile(r'\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e|U\.S|U\.K|a\.m|p\.m)\.', re.I)

def flat(s): return ' '.join(s.split())
def wc(s): return len(s.split())
def unique(xs): return list(dict.fromkeys(xs))
def norm(s): return s.strip().casefold()
def names(s): return {norm(x) for x in s.split(';') if x.strip()}
def cosine(a,b):
    d=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.clip(np.dot(a,b)/d,-1,1)) if d else 0.0

def sentences(s):
    # Preserve the original words, including punctuation, abbreviations and numbers.
    s=flat(s); marker='\ue000'
    t=ABBR.sub(lambda m:m.group().replace('.',marker),s)
    t=re.sub(r'(?<=\d)\.(?=\d)',marker,t)
    t=re.sub(r'\b[A-Z]\.(?=\s+[A-Z])',lambda m:m.group().replace('.',marker),t)
    parts=[p.replace(marker,'.') for p in re.split(r'(?<=[.!?])\s+|(?<=[.!?][”\"’])\s+',t) if p]
    assert flat(' '.join(parts))==s
    return parts

@dataclass
class Turn:
    speaker: str
    text: str
    host: bool
    index: int

@dataclass
class Unit:
    base_id: int
    part: int
    prompt: str
    answers: list  # list of (speaker, text, original turn index)
    kind: str
    @property
    def text(self): return ' '.join(x[1] for x in self.answers)
    @property
    def size(self): return wc(self.text)
    @property
    def context(self): return flat(self.prompt+' '+self.text)


def parse_turns(row):
    hosts=names(row['host_speakers']); guests=names(row['guest_speakers'])
    if hosts & guests: raise ValueError(f"Episode {row['episode_number']}: overlapping roles")
    out=[]
    for block in re.split(r'\n\s*\n',row['cleaned_text'].replace('\r\n','\n')):
        if not block.strip(): continue
        label,sep,body=block.partition(':'); label=label.strip()
        if not sep or norm(label) not in hosts|guests:
            raise ValueError(f"Episode {row['episode_number']}: unknown speaker; no text dropped: {block[:100]!r}")
        if flat(body): out.append(Turn(label,flat(body),norm(label) in hosts,len(out)+1))
    return out


def base_units(turns):
    result=[]; prompt=[]; answers=[]
    def finish():
        nonlocal prompt,answers
        if answers:
            result.append(Unit(len(result)+1,1,' '.join(prompt),answers,'qa' if prompt else 'narrative'))
        prompt=[]; answers=[]
    for t in turns:
        if t.host:
            if BACKCHANNEL.fullmatch(t.text): continue
            if answers: finish()
            prompt.append(t.text)
        else:
            a=(t.speaker,t.text,t.index)
            if prompt: answers.append(a)  # full answer, including consecutive guests
            else:
                answers.append(a); finish()  # narrative: original paragraph as base
    finish()
    return result


class Encoder:
    def __init__(self,args):
        self.args=args
        if args.backend=='sbert':
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer(args.model,device=args.device)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer=TfidfVectorizer(stop_words='english',ngram_range=(1,2))
    def fit_episode(self,texts):
        if self.args.backend=='tfidf':
            try: self.vectorizer.fit(texts); self.empty=False
            except ValueError: self.empty=True
    def encode(self,texts):
        if not texts: return np.empty((0,1))
        if self.args.backend=='tfidf':
            return np.zeros((len(texts),1)) if self.empty else self.vectorizer.transform(texts).toarray()
        # Avoid silently truncating long Q&A inputs: pool token-window embeddings.
        tok=self.model.tokenizer
        cap=int(self.model.max_seq_length)-tok.num_special_tokens_to_add(pair=False)-8
        chunks=[]; mapping=[]
        for t in texts:
            ids=tok.encode(t,add_special_tokens=False,truncation=False)
            start=len(chunks); weights=[]
            if len(ids)<=cap:
                chunks.append(t); weights.append(max(1,len(ids)))
            else:
                for j in range(0,len(ids),cap):
                    piece=ids[j:j+cap]; chunks.append(tok.decode(piece,skip_special_tokens=True)); weights.append(len(piece))
            mapping.append((start,len(chunks),weights))
        e=self.model.encode(chunks,batch_size=self.args.batch_size,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        return np.asarray([np.average(e[a:b],axis=0,weights=w) for a,b,w in mapping])


def atomize(unit,limit):
    atoms=[]
    for speaker,text,idx in unit.answers:
        for sent in sentences(text):
            w=sent.split()
            for j in range(0,len(w),limit): atoms.append((speaker,' '.join(w[j:j+limit]),idx))
    assert ' '.join(x[1] for x in atoms)==unit.text
    return atoms


def split_long(unit,encoder,args):
    if unit.size<=args.max_words: return [unit],[]
    atoms=atomize(unit,min(85,args.max_words)); emb=encoder.encode([a[1] for a in atoms])
    n=len(atoms); cum=np.r_[0,np.cumsum([wc(a[1]) for a in atoms])]
    sim={i:cosine(emb[max(0,i-args.window):i].mean(axis=0),emb[i:i+args.window].mean(axis=0)) for i in range(1,n)}
    out=[]; audit=[]; start=0
    while start<n:
        if cum[n]-cum[start]<=args.max_words: end=n; reason='end_of_base'
        else:
            eligible=[i for i in range(start+1,n) if cum[i]-cum[start]<=args.max_words]
            feasible=[i for i in eligible if cum[i]-cum[start]>=args.min_words and cum[n]-cum[i]>=args.min_words]
            if not feasible: feasible=eligible
            if not feasible: raise AssertionError('Atom exceeds maximum size')
            dips=[i for i in feasible if sim[i]<=args.split_threshold and (sim[i]<=args.split_threshold-.12 or np.median([sim[j] for j in range(max(1,i-3),min(n,i+4))])-sim[i]>=args.drop)]
            if dips: end=min(dips,key=lambda i:sim[i]); reason='semantic_split_long_base'
            else:
                near=[i for i in feasible if cum[i]-cum[start]>=args.max_words*.60]
                end=min(near or feasible,key=lambda i:sim[i]); reason='length_split_long_base'
        out.append(Unit(unit.base_id,len(out)+1,unit.prompt,atoms[start:end],unit.kind))
        if end<n: audit.append(dict(base_id=unit.base_id,part=len(out),similarity=round(sim[end],6),reason=reason,left_text=' '.join(x[1] for x in atoms[max(start,end-args.window):end]),right_text=' '.join(x[1] for x in atoms[end:end+args.window])))
        start=end
    return out,audit


def merged_context(group):
    # Do not repeat the same host prompt when adjacent pieces of a long Q&A rejoin.
    pieces=[]; seen=set()
    for u in group:
        if u.base_id not in seen and u.prompt: pieces.append(u.prompt)
        seen.add(u.base_id); pieces.append(u.text)
    return ' '.join(pieces)

def merge_units(units,encoder,args):
    if not units: return [],[]
    emb=encoder.encode([u.context for u in units]); groups=[]; audit=[]; current=[units[0]]; vector=emb[0].copy(); weight=max(1,units[0].size)
    for i,u in enumerate(units[1:],1):
        sim=cosine(vector/weight,emb[i]); adjacent=cosine(emb[i-1],emb[i]); size=sum(x.size for x in current); fits=size+u.size<=args.max_words
        # Compare against the whole accumulated segment, not just its last base unit.
        if not fits: reason='length_limit'; merge=False
        elif sim>=args.merge_threshold: reason='semantic_merge'; merge=True
        elif min(size,u.size)<args.min_words and sim>=max(-1,args.merge_threshold-args.short_relax): reason='short_semantic_merge'; merge=True
        else: reason='semantic_boundary'; merge=False
        audit.append(dict(left_units=';'.join(f'{x.base_id}.{x.part}' for x in current),right_unit=f'{u.base_id}.{u.part}',cosine_similarity=round(sim,6),adjacent_similarity=round(adjacent,6),left_words=size,right_words=u.size,decision='merge' if merge else 'split',reason=reason,left_text=' '.join(x.text for x in current),right_text=u.text))
        if merge:
            current.append(u)
            if args.merge_representation=='reencode':
                vector=encoder.encode([merged_context(current)])[0].copy(); weight=1
            else:
                w=max(1,u.size); vector+=emb[i]*w; weight+=w
        else:
            groups.append((current,reason,sim)); current=[u]; vector=emb[i].copy(); weight=max(1,u.size)
    groups.append((current,'end_of_episode',None))
    return groups,audit


def write_csv(path,fields,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=next((x for x in [base/'cleaned_interviews(4).csv',base/'cleaned_interviews.csv',base/'cleaning_results_v5'/'cleaned_interviews.csv'] if x.is_file()),base/'cleaned_interviews(4).csv'))
    p.add_argument('--output-dir',type=Path,default=base/'qa_semantic_results')
    p.add_argument('--episodes',nargs='+',type=int); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--backend',choices=['sbert','tfidf'],default='sbert')
    p.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2'); p.add_argument('--device',default=None); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--merge-threshold','--threshold',dest='merge_threshold',type=float,default=.50)
    p.add_argument('--split-threshold',type=float,default=.40); p.add_argument('--drop',type=float,default=.05); p.add_argument('--window',type=int,default=2)
    p.add_argument('--min-words',type=int,default=65); p.add_argument('--max-words',type=int,default=250)
    p.add_argument('--merge-representation',choices=['reencode','centroid'],default='reencode',help='Re-encode merged Q&A context (default), or use a faster weighted centroid')
    p.add_argument('--short-relax',type=float,default=.10,help='Similarity relaxation for merging a short unit; set 0 for strict threshold')
    args=p.parse_args()
    if not (-1<=args.merge_threshold<=1 and -1<=args.split_threshold<=1 and 0<=args.short_relax<=1 and args.drop>=0 and 0<args.min_words<=args.max_words and args.window>=1 and args.batch_size>=1 and args.limit>=0): p.error('Invalid parameters')
    with args.input.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); required={'episode_number','cleaned_text','host_speakers','guest_speakers'}
        if not required.issubset(reader.fieldnames or []): p.error('Input must be Cleaning V5 CSV with cleaned_text, host_speakers, guest_speakers')
        rows=[r for r in reader if not args.episodes or int(r['episode_number']) in args.episodes]
    if args.limit: rows=rows[:args.limit]
    if not rows: p.error('No matching episodes')
    # Validate the entire input before loading the model; do not silently lose speech.
    turns_by_row=[parse_turns(r) for r in rows]
    print(f'Loaded {len(rows)} episodes. Loading {args.backend} encoder...',flush=True)
    enc=Encoder(args); segments=[]; bases=[]; boundaries=[]; splits=[]; summaries=[]
    for row,turns in zip(rows,turns_by_row):
        meta={k:row.get(k,'') for k in ['episode_number','artist','song','source_pdf']}; ep=meta['episode_number']
        enc.fit_episode([t.text for t in turns]); original=base_units(turns); units=[]
        for b in original:
            bases.append(dict(meta,base_id=b.base_id,unit_type=b.kind,question=b.prompt,answer_text=b.text,answer_words=b.size,guest_speakers='; '.join(unique(x[0] for x in b.answers))))
            pieces,log=split_long(b,enc,args); units.extend(pieces); splits.extend(dict(meta,**x) for x in log)
        grouped,log=merge_units(units,enc,args); boundaries.extend(dict(meta,**x) for x in log)
        expected=' '.join(t.text for t in turns if not t.host)
        actual=' '.join(u.text for group,_,_ in grouped for u in group)
        if actual!=expected: raise AssertionError(f'Episode {ep}: guest text preservation check failed')
        if not actual: raise ValueError(f'Episode {ep}: no guest text')
        sizes=[]
        for i,(group,reason,sim) in enumerate(grouped,1):
            text=' '.join(u.text for u in group); count=wc(text); sizes.append(count)
            assert count<=args.max_words
            segments.append(dict(meta,segment_id=f'{ep}_{i:03d}',base_unit_ids=';'.join(f'{u.base_id}.{u.part}' for u in group),guest_speakers='; '.join(unique(a[0] for u in group for a in u.answers)),source_turn_ids=';'.join(map(str,unique(a[2] for u in group for a in u.answers))),segment_text=text,word_count=count,below_minimum=int(count<args.min_words),boundary_similarity='' if sim is None else round(sim,6),boundary_reason=reason))
        summaries.append(dict(meta,base_units=len(original),qa_units=sum(b.kind=='qa' for b in original),narrative_units=sum(b.kind=='narrative' for b in original),units_after_long_split=len(units),segments=len(grouped),guest_words_before=wc(expected),guest_words_after=wc(actual),host_words_excluded=sum(wc(t.text) for t in turns if t.host),mean_segment_words=round(float(np.mean(sizes)),2),short_segments=sum(x<args.min_words for x in sizes),max_segment_words=max(sizes),guest_text_preserved=1))
        print(f'Episode {ep}: {len(original)} base units -> {len(grouped)} segments | guest words preserved: {wc(expected)}',flush=True)
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    meta=['episode_number','artist','song','source_pdf']
    write_csv(out/'semantic_segments.csv',meta+['segment_id','base_unit_ids','guest_speakers','source_turn_ids','segment_text','word_count','below_minimum','boundary_similarity','boundary_reason'],segments)
    write_csv(out/'base_units.csv',meta+['base_id','unit_type','question','answer_text','answer_words','guest_speakers'],bases)
    write_csv(out/'merge_scores.csv',meta+['left_units','right_unit','cosine_similarity','adjacent_similarity','left_words','right_words','decision','reason','left_text','right_text'],boundaries)
    write_csv(out/'long_unit_splits.csv',meta+['base_id','part','similarity','reason','left_text','right_text'],splits)
    write_csv(out/'episode_summary.csv',meta+['base_units','qa_units','narrative_units','units_after_long_split','segments','guest_words_before','guest_words_after','host_words_excluded','mean_segment_words','short_segments','max_segment_words','guest_text_preserved'],summaries)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}; config.update(episodes_processed=len(rows),segments=len(segments),guest_words=sum(s['word_count'] for s in segments),merge_representation=args.merge_representation)
    (out/'run_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Done: {len(segments)} segments, {config["guest_words"]} guest words; all guest text preserved. Output: {out.resolve()}',flush=True)

if __name__=='__main__': main()
