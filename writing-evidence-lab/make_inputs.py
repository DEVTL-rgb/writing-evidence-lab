"""Fixed paired comparisons. No scoring model is consulted here."""
import argparse,json,re,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def lines(name):
    return [json.loads(s) for s in (ROOT/name).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def write_lines(name,rows):
    data=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows)
    payload=data.replace('\n','\r\n').encode('utf8')
    (ROOT/name).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()
def variants(text,limit):
    return {'original':text,'layout':re.sub(r'\s+',' ',text).strip(),
            'punctuation':text.translate(str.maketrans(',;?:!','，；？：！')),'excerpt':text[:limit]}
def prepare(extra=True):
    data=lines('data/base.jsonl')
    ids=[str(x['id']) for x in data]
    assert len(ids)==len(set(ids))
    questions=[re.sub(r'\s+','',x['question']) for x in data]
    assert len(set(questions))==len(questions)
    assert set(x['split'] for x in data)=={'train','dev','test'}
    items=[]
    def add(pid,split,kind,variant,text):
        uid=f'{pid}|{kind}|{variant}'
        items.append(dict(uid=uid,id=str(pid),split=split,kind=kind,variant=variant,text=text,chars=len(text)))
    for x in data:
        s=x['split']
        if s=='train':continue
        limit=min(80,len(x['human']),len(x['ai']))
        for k in ('human','ai'):
            for var,text in variants(x[k],limit).items():
                if s=='dev' and var!='original':continue
                add(x['id'],s,k,var,text)
    if extra:
        for q in lines('data/paired_rewrites.jsonl'):
            assert q['question'] not in {x['question'] for x in data}
            for var in ('original','edited'):add(q['id'],'extra','qwen',var,q[var])
    assert len(set(x['uid'] for x in items))==len(items)
    assert all(x['text'].strip() for x in items)
    digest=write_lines('data/eval_inputs.jsonl',items)
    print(len(items),'rows, sha256',digest)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--hc3-only',action='store_true')
    prepare(not a.parse_args().hc3_only)
