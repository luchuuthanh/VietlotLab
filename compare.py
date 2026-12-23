"""Walk-forward comparison. Only top 5, 7, 8 and 9. No upcoming draw prediction."""
import os,json,hashlib,itertools,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from train import GAMES,load

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
SIZES=(5,7,8,9)
ALGS=['XGBoost','Random Forest','LSTM','Transformer','Markov','Bayes','Borda','Association Rules']
FOLDER=Path('results/v2')
CODE=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

class Sequence(nn.Module):
    def __init__(self,n,attention):
        super().__init__()
        self.attention=attention
        if attention:
            self.embed=nn.Linear(n,24)
            self.position=nn.Parameter(torch.randn(1,10,24)*.03)
            self.seq=nn.TransformerEncoderLayer(24,4,48,dropout=0,batch_first=True)
        else:
            self.seq=nn.LSTM(n,24,batch_first=True)
        self.out=nn.Linear(24,n)
    def forward(self,x):
        h=self.seq(self.embed(x)+self.position) if self.attention else self.seq(x)[0]
        return self.out(h[:,-1,:])

def neural(x,y,z,attention,seed):
    torch.manual_seed(seed)
    m=Sequence(y.shape[1],attention)
    opt=torch.optim.Adam(m.parameters(),lr=.006)
    for _ in range(3):
        for start in range(0,len(x),64):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(m(x[start:start+64]),y[start:start+64])
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():return m(z).numpy()

def rank(values,tie):
    if not np.isfinite(values).all():raise ValueError('Invalid scores')
    return np.lexsort((tie,-values))

def calculate(ds,n,d,lo,end):
    # No row after end is required. Features of target i use [0,i).
    y=np.zeros((end,n),dtype=np.float32)
    for t,row in enumerate(ds[:end]):y[t,np.array(row)-1]=1
    X=[];seq=[];lag=np.zeros(n);p=d/n
    for t in range(end):
        if t>=10:
            hist=y[max(0,t-100):t]
            X.append(np.stack([hist[-1],hist[-2],hist[-5:].mean(0),hist[-10:].mean(0),hist[-30:].mean(0),hist.mean(0),np.minimum(lag,100)/100],1))
            seq.append(hist[-10:])
        lag=(1-y[t])*(lag+1)
    X=np.asarray(X)
    seq=torch.tensor(np.asarray(seq))
    targets=torch.tensor(y[10:])
    rows=[]
    for base in range(100,end,100):
        b=base-10;stop=min(end,base+100);sl=slice(b,stop-10)
        tr=slice(max(0,b-300),b)
        x=X[tr].reshape(-1,7); labels=y[10:][tr].reshape(-1)
        z=X[sl].reshape(-1,7)
        seed=3721+base+n
        trees=[XGBClassifier(n_estimators=24,max_depth=3,learning_rate=.1,n_jobs=1,random_state=seed,tree_method='hist'),
          RandomForestClassifier(n_estimators=24,max_depth=6,min_samples_leaf=12,random_state=seed,n_jobs=1)]
        forecasts=[m.fit(x,labels).predict_proba(z)[:,1].reshape(-1,n) for m in trees]
        forecasts.extend(neural(seq[tr],targets[tr],seq[sl],a,seed) for a in (False,True))
        for j,i in enumerate(range(base,stop)):
            hist=y[max(0,i-300):i].astype(float)
            prev=hist[-1];before=hist[:-1];after=hist[1:]
            markov=np.where(prev,(before*after).sum(0)+8*p,((1-before)*after).sum(0)+8*p)/(np.where(prev,before.sum(0),(1-before).sum(0))+8)
            bayes=(y[:i].sum(0)+100*p)/(i+100)
            # Lag-one rules: a pair in the last draw => a number in the next.
            u,v=np.triu_indices(d,1);idx=np.flatnonzero(prev)
            pairs=before[:,idx[u]]*before[:,idx[v]]
            support=pairs.sum(0)
            rules=(pairs.T@after+12*p)/(support[:,None]+12)
            assoc=rules[support>=2].mean(0) if (support>=2).any() else after.mean(0)
            tie=np.random.default_rng(seed+i).random(n)
            orders=[rank(s,tie) for s in [*(f[j] for f in forecasts),markov,bayes,assoc]]
            borda=rank(-sum(np.argsort(r) for r in orders),tie)
            orders.insert(6,borda)
            picks=[(o[:9]+1).tolist() for o in orders]
            rows.append(dict(id=lo+i,cutoff=lo+i-1,fit_end=lo+base-1,top=picks))
    return rows

def summarize(rows,ds,n,d,lo):
    stats={}
    for k in SIZES:
        hist=[[0]*(min(k,d)+1) for _ in ALGS]
        for row in rows:
            actual=set(ds[row['id']-lo])
            for j,order in enumerate(row['top']):
                assert len(set(order))==len(order)==9 and min(order)>=1 and max(order)<=n
                hist[j][len(actual.intersection(order[:k]))]+=1
        stats[str(k)]=hist
    return stats

def run(game):
    name,n,d,_,lo,hi,sha=GAMES[game]
    ds=load(name,lo,hi,sha,n,d)
    end=len(ds)-200
    path=FOLDER/(game+'.json')
    if path.exists():
        cached=json.loads(path.read_text())
        if cached['summary']['code']!=CODE or cached['summary']['data']!=sha:raise ValueError('Version conflict')
        assert len(cached['rows'])==end-100
        return
    rows=calculate(ds,n,d,lo,end)
    stats=summarize(rows,ds,n,d,lo)
    summary=dict(game=game,count=len(rows),code=CODE,data=sha,run=os.getenv('GITHUB_RUN_ID','0'),first=rows[0]['id'],last=rows[-1]['id'],algorithms=ALGS,sizes=SIZES,hist=stats)
    FOLDER.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(summary=summary,rows=rows),separators=(',',':')))
    tmp.replace(path)
    print(game,len(rows),'draws',len(rows)*32,'sets',flush=True)

if __name__=='__main__':
    import sys
    for g in sys.argv[1:] or GAMES:run(g)

