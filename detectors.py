"""Open baselines for text provenance experiments. Uses only train questions."""
import re,math,json,csv
from collections import Counter
import numpy as np
from make_inputs import ROOT,lines

def bigrams(t):return [t[i:i+2] for i in range(len(t)-1)]
NAMES=['对数长度','句均长度','句长标准差','字种比例','重复二元组比例','标点比例','逗号密度','终止符密度',
       '空白比例','数字比例','字母比例','第一人称','第二人称','连接语','情态表达','列举序号','换行密度','括号比例']
def features(t):
    n=max(1,len(t))
    lens=[len(s.strip()) for s in re.split(r'[。！？!?\r\n]+',t) if s.strip()] or [0]
    def count(pattern):return len(re.findall(pattern,t))/n
    return [math.log1p(n),np.mean(lens),np.std(lens),len(set(t))/n,1-len(set(bigrams(t)))/max(n-1,1),
        count(r'[^\w\s]'),count('[，,]'),count('[。!！?？]'),count(r'\s'),count('[0-9]'),count('[a-zA-Z]'),
        count('我|咱'),count('你|您'),count('首先|其次|最后|此外|然而|因此|总之|另外|总的来说|同时|例如'),
        count('可能|应该|通常|需要|可以|建议|一般而言'),count(r'(?:^|\s)\d[、.．]|第[一二三四五六]'),
        count(r'\n'),count('[（）()【】]')]

def logistic(X,y):
    mu=X.mean(0); scale=np.maximum(X.std(0),1e-8)
    a=np.column_stack([np.ones(len(y)),(X-mu)/scale])
    beta=np.zeros(a.shape[1])
    penalty=np.diag([0.]+[1.]*(a.shape[1]-1))
    for _ in range(60):
        p=1/(1+np.exp(-np.clip(a@beta,-40,40)))
        h=a.T@(a*(p*(1-p))[:,None])+penalty
        step=np.linalg.solve(h,a.T@(p-y)+penalty@beta)
        beta-=step
        if max(abs(step))<1e-8:break
    return mu,scale,beta

class Baselines:
    def __init__(self,train):
        assert all(x['split']=='train' for x in train)
        texts=[q[k] for q in train for k in ('human','ai')]
        y=np.arange(len(texts))%2
        self.mu,self.std,self.beta=logistic(np.asarray([features(t) for t in texts],dtype=float),y)
        self.direction=1 if self.mu[0]<=np.mean([math.log1p(len(t)) for t in texts[1::2]]) else -1
        h,a=[Counter(g for t in texts[i::2] for g in bigrams(t)) for i in [0,1]]
        V=set(h)|set(a)
        alpha=.5
        bias=math.log((sum(h.values())+alpha*(len(V)+1))/(sum(a.values())+alpha*(len(V)+1)))
        self.ratio={g:math.log((a[g]+alpha)/(h[g]+alpha))+bias for g in V}
        self.unknown=bias
    def score(self,text):
        f=(np.array(features(text))-self.mu)/self.std
        z=self.beta[0]+f@self.beta[1:]
        b=bigrams(text)
        return dict(length=self.direction*len(text),style=float(1/(1+math.exp(-np.clip(z,-40,40)))),
                    bigram=sum(self.ratio.get(g,self.unknown) for g in b)/max(len(b),1))
    def info(self):
        return dict(length_direction=self.direction,style_features=NAMES,style_mean=self.mu.tolist(),
            style_std=self.std.tolist(),style_intercept=float(self.beta[0]),style_weights=self.beta[1:].tolist(),
            vocabulary=len(self.ratio),smoothing=0.5)
def run():
    ds=lines('data/base.jsonl')
    train=[q for q in ds if q['split']=='train']
    b=Baselines(train)
    items=lines('data/eval_inputs.jsonl')
    (ROOT/'outputs').mkdir(exist_ok=True)
    with (ROOT/'outputs/baselines.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['uid','length','style','bigram']);w.writeheader()
        for x in items:w.writerow(dict(uid=x['uid'],**b.score(x['text'])))
    (ROOT/'outputs/baseline_info.json').write_text(json.dumps(b.info(),ensure_ascii=False,indent=2),encoding='utf8')
    print(len(train),'training pairs;',len(items),'evaluated;',len(b.ratio),'distinct bigrams')
if __name__=='__main__':run()
