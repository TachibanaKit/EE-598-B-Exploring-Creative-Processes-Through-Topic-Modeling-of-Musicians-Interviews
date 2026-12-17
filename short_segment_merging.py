#!/usr/bin/env python3
"""Post-process Song Exploder semantic segments; Python 3.9+.
Default: SBERT, adjacent short-segment merging, guest text never deleted.
Install: python -m pip install numpy sentence-transformers scikit-learn
The TF-IDF backend is an offline test/baseline, not equivalent to SBERT.
"""
from __future__ import annotations
import argparse, csv, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def flat(s): return ' '.join(s.split())
def wc(s): return len(s.split())
def uniq(xs): return list(dict.fromkeys(xs))
def ids(s): return [x.strip() for x in s.split(';') if x.strip()]
def join_ids(a,b): return ';'.join(uniq(ids(a)+ids(b)))
def cos(a,b):
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.clip(np.dot(a,b)/den,-1,1)) if den else 0.

ACK = re.compile(r'(?:yeah|yes|yep|no|right|okay|ok|mm[ -]?hmm|mhm|hmm|uh[ -]?huh|sure|exactly|wow|oh|ah|huh|i see|oh my god|totally|absolutely|nice|uh|um|oh yeah|oh wow)(?:[\s,.!…?—-]+(?:yeah|yes|right|okay|ok|exactly|sure|totally|absolutely|wow|oh|ah|hmm|mm[ -]?hmm))*[\s,.!…?—-]*',re.I)

class Encoder:
    def __init__(self,args):
        self.args=args
        if args.backend=='sbert':
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer(args.model,device=args.device)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec=TfidfVectorizer(stop_words='english',ngram_range=(1,2))
    def fit(self,texts):
        if self.args.backend=='tfidf':
            try: self.vec.fit(texts); self.empty=False
            except ValueError: self.empty=True
    def encode(self,texts):
        if self.args.backend=='tfidf':
            return np.zeros((len(texts),1)) if self.empty else self.vec.transform(texts).toarray()
        # Token-window pooling prevents silent truncation of longer contexts.
        tok=self.model.tokenizer
        cap=int(self.model.max_seq_length)-tok.num_special_tokens_to_add(pair=False)-8
        chunks=[]; spans=[]
        for t in texts:
            ii=tok.encode(t,add_special_tokens=False,truncation=False)
            start=len(chunks); weights=[]
            if len(ii)<=cap:
                chunks.append(t); weights.append(max(1,len(ii)))
            else:
                for k in range(0,len(ii),cap):
                    part=ii[k:k+cap]; chunks.append(tok.decode(part,skip_special_tokens=True)); weights.append(len(part))
            spans.append((start,len(chunks),weights))
        e=self.model.encode(chunks,batch_size=self.args.batch_size,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        return np.asarray([np.average(e[a:b],axis=0,weights=w) for a,b,w in spans])


def question_context(r,questions):
    ep=r['episode_number']; keys=uniq(x.split('.')[0] for x in ids(r['base_unit_ids']))
    q=uniq(questions.get((ep,k),'') for k in keys)
    return flat(' '.join(x for x in q if x)+' '+r['segment_text'])


def score(a,b,weight):
    sa=cos(a['_answer_vec'],b['_answer_vec']); sc=cos(a['_context_vec'],b['_context_vec'])
    return (1-weight)*sa+weight*sc


def encode_rows(rows,enc,questions):
    aa=[r['segment_text'] for r in rows]; cc=[question_context(r,questions) for r in rows]
    ee=enc.encode(aa+cc)
    for i,r in enumerate(rows): r['_answer_vec']=ee[i]; r['_context_vec']=ee[len(rows)+i]


def combine(a,b):
    r=dict(a)
    for k in ['base_unit_ids','guest_speakers','source_turn_ids','original_segment_ids']:
        r[k]=join_ids(a[k],b[k])
    r['segment_text']=flat(a['segment_text']+' '+b['segment_text'])
    r['word_count']=wc(r['segment_text'])
    # The end boundary belongs to the rightmost original segment.
    r['boundary_similarity']=b.get('boundary_similarity','')
    r['boundary_reason']=b.get('boundary_reason','')
    return r


def process(rows,enc,questions,args):
    original=' '.join(r['segment_text'] for r in rows)
    enc.fit([question_context(r,questions) for r in rows]+[r['segment_text'] for r in rows])
    encode_rows(rows,enc,questions)
    logs=[]; ep=rows[0]['episode_number']
    # Re-evaluate candidates after every merge, shortest first. Only adjacent
    # segments may merge, and at least one must be shorter than target_words.
    while True:
        merged=False
        for i in sorted((i for i,r in enumerate(rows) if r['word_count']<args.target_words), key=lambda i:(rows[i]['word_count'],i)):
            r=rows[i]; n=r['word_count']; ack=bool(ACK.fullmatch(r['segment_text']))
            threshold=args.very_short_threshold if n<15 else args.short_threshold if n<30 else args.medium_threshold
            options=[]; data={}
            for side,j in [('left',i-1),('right',i+1)]:
                if not 0<=j<len(rows): data[side]=('',None,False); continue
                t=rows[j]; s=score(r,t,args.context_weight); fits=n+t['word_count']<=args.max_words
                data[side]=(t['original_segment_ids'],s,fits)
                if fits and (s>=threshold or ack):
                    # Pure acknowledgement has little topical content: prefer
                    # previous speech if similarities tie, but still compare both.
                    options.append((s,side=='left',j,side))
            if not options: continue
            s,_,j,side=max(options); lo,hi=sorted((i,j)); a,b=rows[lo],rows[hi]
            new=combine(a,b); encode_rows([new],enc,questions)
            logs.append(dict(episode_number=ep,short_segment_ids=r['original_segment_ids'],short_words=n,short_text=r['segment_text'],left_ids=data['left'][0],left_similarity=data['left'][1],left_fits=int(data['left'][2]),right_ids=data['right'][0],right_similarity=data['right'][1],right_fits=int(data['right'][2]),chosen_side=side,chosen_similarity=round(s,6),threshold=threshold,reason='acknowledgement_attach' if ack and s<threshold else 'semantic_short_merge',merged_ids=new['original_segment_ids'],merged_words=new['word_count'],merged_text=new['segment_text']))
            rows[lo:hi+1]=[new]; merged=True; break
        if not merged: break
    assert flat(' '.join(r['segment_text'] for r in rows))==flat(original),f'Episode {ep}: text integrity failure'
    for i,r in enumerate(rows):
        r['segment_id']=f'{ep}_{i+1:03d}'; n=r['word_count']
        assert n<=args.max_words
        r['below_minimum']=int(n<65); r['below_target']=int(n<args.target_words)
        r['model_eligible']=int(n>=args.model_min_words)
        r['postprocess_status']='merged' if len(ids(r['original_segment_ids']))>1 else 'unchanged'
        r['short_review_reason']=''
        if n<args.target_words:
            choices=[rows[j] for j in (i-1,i+1) if 0<=j<len(rows)]
            if not choices: reason='no_adjacent_segment'
            elif not any(n+t['word_count']<=args.max_words for t in choices): reason='length_limit_both_sides'
            else: reason='similarity_below_threshold'
            r['short_review_reason']=reason
    return rows,logs


def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=next((x for x in [here/'results_040'/'semantic_segments.csv',here/'semantic_segments(3).csv',here/'semantic_segments.csv'] if x.is_file()),here/'results_040'/'semantic_segments.csv'))
    p.add_argument('--base-units',type=Path,default=None,help='Q&A base_units.csv from the same run; auto-detected if omitted')
    p.add_argument('--output-dir',type=Path,default=here/'short_merge_results')
    p.add_argument('--backend',choices=['sbert','tfidf'],default='sbert'); p.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2'); p.add_argument('--device',default=None); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--target-words',type=int,default=30,help='Try merging segments shorter than this; optionally use 65')
    p.add_argument('--max-words',type=int,default=250); p.add_argument('--model-min-words',type=int,default=30)
    p.add_argument('--very-short-threshold',type=float,default=.15); p.add_argument('--short-threshold',type=float,default=.25); p.add_argument('--medium-threshold',type=float,default=.30)
    p.add_argument('--context-weight',type=float,default=.5,help='Weight of Q&A cosine vs answer-only cosine')
    p.add_argument('--episodes',type=int,nargs='+')
    args=p.parse_args()
    if not (0<args.target_words<=args.max_words and 0<args.model_min_words<=args.max_words and 0<=args.context_weight<=1 and args.batch_size>0 and all(-1<=x<=1 for x in [args.very_short_threshold,args.short_threshold,args.medium_threshold])): p.error('Invalid parameters')
    if not args.input.is_file(): p.error(f'Input not found: {args.input}')
    raw=read(args.input); required={'episode_number','segment_id','base_unit_ids','guest_speakers','source_turn_ids','segment_text','word_count'}
    if not raw or not required<=set(raw[0]): p.error('Input must be the 02_semantic_segmentation.py semantic_segments.csv')
    if args.episodes: raw=[r for r in raw if int(r['episode_number']) in args.episodes]
    if not raw: p.error('No matching episodes')
    base=args.base_units
    if base is None:
        base=next((x for x in [args.input.parent/'base_units(1).csv',args.input.parent/'base_units.csv'] if x.is_file()),None)
    questions={}
    if base is not None:
        for r in read(base): questions[(r['episode_number'],r['base_id'])]=r['question']
        missing=[(r['episode_number'],x) for r in raw for x in ids(r['base_unit_ids']) if (r['episode_number'],x.split('.')[0]) not in questions]
        if missing: p.error(f'Base units do not match input, example: {missing[0]}')
    else: print('No base_units.csv found: using answer-only similarity.',flush=True); args.context_weight=0.
    by=defaultdict(list); seen=set()
    for r in raw:
        r['segment_text']=flat(r['segment_text']); n=wc(r['segment_text'])
        if n!=int(r['word_count']) or not 0<n<=args.max_words: p.error(f'Unexpected word count in {r["segment_id"]}: {n}')
        if r['segment_id'] in seen: p.error('Duplicate segment ID')
        seen.add(r['segment_id']); r['word_count']=n; r['original_segment_ids']=r['segment_id']; by[r['episode_number']].append(r)
    print(f'Loaded {len(raw)} segments, {len(by)} episodes; backend={args.backend}; Q&A context={base is not None}',flush=True)
    enc=Encoder(args); final=[]; audits=[]; summaries=[]
    for ep,rows in by.items():
        before=len(rows); old_short=sum(r['word_count']<args.target_words for r in rows); old_words=sum(r['word_count'] for r in rows)
        result,log=process(rows,enc,questions,args); new_words=sum(r['word_count'] for r in result); assert old_words==new_words
        summaries.append(dict(episode_number=ep,segments_before=before,segments_after=len(result),short_before=old_short,short_after=sum(r['word_count']<args.target_words for r in result),words_before=old_words,words_after=new_words,guest_text_preserved=1))
        final.extend(result); audits.extend(log)
        print(f'Episode {ep}: {before} -> {len(result)} segments; short {old_short} -> {summaries[-1]["short_after"]}',flush=True)
    fields=[k for k in final[0] if not k.startswith('_')]; out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    ready=[r for r in final if r['model_eligible']]; review=[r for r in final if r['below_target'] or not r['model_eligible']]
    write(out/'semantic_segments_final.csv',final,fields); write(out/'model_ready_segments.csv',ready,fields); write(out/'short_segments_review.csv',review,fields)
    logfields='episode_number short_segment_ids short_words short_text left_ids left_similarity left_fits right_ids right_similarity right_fits chosen_side chosen_similarity threshold reason merged_ids merged_words merged_text'.split()
    write(out/'short_merge_audit.csv',audits,logfields); write(out/'episode_summary.csv',summaries,list(summaries[0]))
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}; cfg.update(base_units=str(base) if base else None,segments_before=len(raw),segments_after=len(final),short_before=sum(x['short_before'] for x in summaries),short_after=sum(x['short_after'] for x in summaries),words_before=sum(x['words_before'] for x in summaries),words_after=sum(x['words_after'] for x in summaries),model_ready_count=len(ready),excluded_from_model_count=len(final)-len(ready),excluded_from_model_words=sum(r['word_count'] for r in final if not r['model_eligible']))
    (out/'run_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(json.dumps(cfg,indent=2),flush=True)

if __name__=='__main__': main()
