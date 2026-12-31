"""Rebuild tables from the frozen split, model scores and fixed protocol."""
import csv,json,math,hashlib
from statistics import median,mean
from collections import Counter
import numpy as np
from make_inputs import ROOT,lines
OUT=ROOT/'outputs'
MODELS=['length','style','bigram','bert','bert_default']
VARIANTS=['original','layout','punctuation','excerpt']
SEED=20261231
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def threshold(h):
    return sorted(h,reverse=True)[len(h)//20]
def rate(a,b):
    return a/b if b else None
def wilson(x,n):
    z=1.95996398454
    c=(x+z*z/2)/(n+z*z)
    d=z*math.sqrt(x*(n-x)/n+z*z/4)/(n+z*z)
    return max(0,c-d),min(1,c+d)
def metrics(h,a,t):
    h=np.array(h);a=np.array(a)
    tp=int(sum(a>t));fp=int(sum(h>t));fn=len(a)-tp;tn=len(h)-fp
    diff=a[:,None]-h[None,:]
    lo,hi=wilson(tp,len(a));fl,fh=wilson(fp,len(h))
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,accuracy=rate(tp+tn,len(h)+len(a)),precision=rate(tp,tp+fp),
        recall=tp/len(a),f1=rate(2*tp,2*tp+fp+fn),fpr=fp/len(h),fnr=fn/len(a),
        auc=float((np.mean(diff>0)+.5*np.mean(diff==0))),recall_low=lo,recall_high=hi,fpr_low=fl,fpr_high=fh)
def changes(pairs,t):
    n=len(pairs)
    if not n:return {}
    x,y=map(np.asarray,zip(*pairs))
    a=x>t;b=y>t
    delta=b.astype(int)-a.astype(int)
    boot=np.random.default_rng(SEED).choice(delta,(2000,n),replace=True).mean(1)
    low,high=np.quantile(boot,[.025,.975])
    return dict(n=n,before=int(a.sum()),after=int(b.sum()),pos_to_neg=int(sum(a & ~b)),
        neg_to_pos=int(sum(b & ~a)),delta_pp=float(delta.mean()*100),low_pp=float(low*100),
        high_pp=float(high*100),mean_score_change=float((y-x).mean()))

def run():
    info=json.loads((OUT/'external_info.json').read_text(encoding='utf8'))
    for path,key in [(ROOT/'data/eval_inputs.jsonl','input_sha256'),(OUT/'external_scores.csv','output_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info[key]:
            raise ValueError('Frozen detector scores do not match the data. Re-run external_detector.py.')
    items=lines('data/eval_inputs.jsonl')
    base=read(OUT/'baselines.csv');ext=read(OUT/'external_scores.csv')
    ids={i['uid'] for i in items}
    assert len(items)==len(ids)==len(base)==len(ext)
    assert ids=={b['uid'] for b in base}=={e['uid'] for e in ext}
    meta={x['uid']:x for x in items}
    scores={b['uid']:{k:float(b[k]) for k in MODELS[:3]} for b in base}
    for e in ext:
        s=float(e['score'])
        assert 0<=s<=1
        scores[e['uid']].update(bert=s,bert_default=s)
    def group(split,kind,v):
        return sorted(i['uid'] for i in items if (i['split'],i['kind'],i['variant'])==(split,kind,v))
    def values(uids,m):return [scores[u][m] for u in uids]
    def compare(uids,v,m,t):
        ids=[u.rsplit('|',1)[0]+'|'+v for u in uids]
        changed=[i for i,(a,b) in enumerate(zip(uids,ids)) if meta[a]['text']!=meta[b]['text']]
        pairs=list(zip(values(uids,m),values(ids,m)))
        cm=changes([pairs[i] for i in changed],t)
        return dict(**changes(pairs,t),text_changed=len(changed),changed_delta_pp=cm.get('delta_pp'))
    dev=group('dev','human','original')
    assert len(dev)==100
    preds=[];mets=[];deltas=[];extra=[];limits=[];scenarios=[]
    audit=ROOT/'data/rewrite_audit.csv'
    ratings={r['id']:r['judgment'] for r in read(audit)} if audit.exists() else {}
    for m in MODELS:
        t=.5 if m=='bert_default' else threshold(values(dev,m))
        limits.append(dict(model=m,threshold=t,dev_fp=sum(s>t for s in values(dev,m)),dev_human=len(dev)))
        for x in items:
            s=scores[x['uid']][m]
            assert math.isfinite(s)
            preds.append(dict(uid=x['uid'],id=x['id'],split=x['split'],kind=x['kind'],variant=x['variant'],
                model=m,chars=x['chars'],score=s,threshold=t,positive=int(s>t)))
        for v in VARIANTS:
            h,a=[group('test',k,v) for k in ('human','ai')]
            assert len(h)==len(a)==120
            r=metrics(values(h,m),values(a,m),t)
            mets.append(dict(model=m,variant=v,**r))
            if v=='original':
                for p in [.01,.1,.5]:
                    x=p*r['recall'];y=(1-p)*r['fpr']
                    scenarios.append(dict(model=m,assumed_share=p,expected_ppv=rate(x,x+y),
                                  expected_tp_per_1000=x*1000,expected_fp_per_1000=y*1000))
            else:
                for k in ('human','ai'):
                    before=group('test',k,'original')
                    deltas.append(dict(model=m,variant=v,kind=k,**compare(before,v,m,t)))
        q=group('extra','qwen','original')
        assert len(q)==20
        keep=[u for u in q if ratings.get(meta[u]['id'])=='保留']
        for label,subset in [('all',q),('保留',keep)]:
            if subset:extra.append(dict(model=m,subset=label,**compare(subset,'edited',m,t)))
    lens={}
    for k in ['human','ai','qwen']:
        for v in (VARIANTS if k!='qwen' else ['original','edited']):
            a=[meta[u]['chars'] for u in group('extra' if k=='qwen' else 'test',k,v)]
            lens[k+'_'+v]=dict(n=len(a),mean=mean(a),median=median(a),min=min(a),max=max(a))
    for name,rows in [('predictions',preds),('metrics',mets),('paired_changes',deltas),
                      ('qwen_changes',extra),('thresholds',limits),('base_rates',scenarios)]:save(name+'.csv',rows)
    result=dict(thresholds=limits,metrics=mets,changes=deltas,qwen=extra,ratings=Counter(ratings.values()),lengths=lens)
    # Audit the two types of errors and join each revision with its prior semantic review.
    cut={r['model']:r['threshold'] for r in limits}
    errors=[];reviews=[]
    for x in items:
        if x['variant']!='original' or x['split']=='dev':continue
        uid=x['uid'];pid=x['id']
        if x['split']=='test':
            for model in MODELS[:-1]:
                pos=scores[uid][model]>cut[model]
                if pos!=(x['kind']=='ai'):
                    errors.append(dict(id=pid,kind=x['kind'],model=model,chars=x['chars'],
                        error='FP' if pos else 'FN',score=scores[uid][model],threshold=cut[model]))
        else:
            edit=uid.rsplit('|',1)[0]+'|edited'
            row=dict(id=pid,judgment=ratings.get(pid,''),before_chars=x['chars'],after_chars=meta[edit]['chars'])
            for model in MODELS[:-1]:
                a,b=[int(scores[u][model]>cut[model]) for u in [uid,edit]]
                row[model]=f'{a} -> {b}'
            reviews.append(row)
    save('errors.csv',errors)
    save('qwen_audit_join.csv',reviews)
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for r in mets:
        if r['variant']=='original':print(r['model'],r['tp'],r['fp'],round(r['auc'],3))
    print(len(preds),'decisions;',len(mets),'evaluations;',len(ratings),'judgments')
if __name__=='__main__':run()
