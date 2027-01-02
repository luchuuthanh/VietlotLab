"""Online replay: reset each pass. The scorer reveals result i only after a durable prediction record."""
import os, json, math, hashlib, time, sys, gzip, datetime as dt
from pathlib import Path
from collections import deque
from compare import np,torch,nn,Sequence,RandomForestClassifier,XGBClassifier,ALGS,SIZES
from river.tree import HoeffdingTreeClassifier

NAMES=ALGS+['Hedge','Online Logistic','Hoeffding Tree','Stacking','Classifier Chain','TCN','AdaHedge']
GAMES={'535':(35,5,'POWER535'),'645':(45,6,'MEGA645'),'655':(55,6,'POWER655')}
from extra25 import Extras,NAMES as EXTRA_NAMES
NAMES+=EXTRA_NAMES
EXPERTS=[0,1,2,3,4,5,6,7,9,10,11,12,13]+list(range(15,25))
def js(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x).hexdigest()
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def norm(x):
    a=np.exp(x-x.max())
    return a/a.sum()
def order(x):return np.argsort(-x,axis=-1,kind='stable')
def grid(i):
    eta=[.125,.25,.5,1,2,4][(i//6+i)%6] if i<36 else round(2**(-3+5*((i*.61803398875)%1)),6)
    return dict(window=[10,20,30,50,100,200][i%6],eta=eta)
def weights(losses,p):
    return norm(-p['eta']*np.sum(list(losses)[-p['window']:],axis=0)) if losses else np.ones(len(EXPERTS))/len(EXPERTS)
class TCN(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(n,16,3),nn.ReLU(),nn.Conv1d(16,16,3,dilation=2),nn.ReLU(),nn.Conv1d(16,n,1))
    def forward(self,x):return self.net(x.transpose(1,2))[:,:,-1]

class Stream:
    def __init__(self,n,d,params,trial):
        self.extra=Extras(n,d)
        self.n=n;self.d=d;self.p=d/n;self.params=params;self.trial=trial
        self.X=[];self.y=[];self.lag=np.zeros(n)
        self.rng=np.random.default_rng(2026+n)
        self.tree=HoeffdingTreeClassifier(grace_period=120,max_depth=7,leaf_prediction='mc')
        self.lr=np.zeros(8);self.lr[0]=math.log(self.p/(1-self.p))
        self.chain=np.zeros((n,n+8));self.chain[:,0]=self.lr[0]
        self.stack=np.zeros(11);self.stack[0]=self.lr[0]
        self.loss=deque(maxlen=200);self.total=np.zeros(len(EXPERTS));self.gap=0.
        torch.manual_seed(2300+n)
        self.nets=nn.ModuleList([Sequence(n,False),Sequence(n,True),TCN(n)])
        self.opt=torch.optim.Adam(self.nets.parameters(),lr=.001)
    def predict(self):
        n=self.n;p=self.p;d=self.d;t=len(self.y)
        h=np.array(self.y[-300:])
        x=np.stack([np.ones(n),h[-1],h[-2],h[-5:].mean(0),h[-10:].mean(0),h[-30:].mean(0),h[-100:].mean(0),np.minimum(self.lag,100)/100],1)
        self.x=x
        self.seq=torch.tensor(h[-10:][None],dtype=torch.float32)
        if t<100:
            return
        if t%50==0:
            a=np.concatenate(self.X[-200:]);b=np.concatenate(self.y[-len(self.X[-200:]):])
            self.trees=[XGBClassifier(n_estimators=16,max_depth=3,learning_rate=.1,n_jobs=1,random_state=33),
                RandomForestClassifier(n_estimators=16,max_depth=6,min_samples_leaf=10,n_jobs=1,random_state=33)]
            for m in self.trees:m.fit(a,b)
        trees=[m.predict_proba(x)[:,1] for m in self.trees]
        self.out=torch.cat([m(self.seq) for m in self.nets])
        lstm,trans,tcn=self.out.detach().numpy()
        prev=h[-1];before=h[:-1];after=h[1:]
        mask=before==prev
        mk=((mask*after).sum(0)+8*p)/(mask.sum(0)+8)
        bay=(h.sum(0)+100*p)/(len(h)+100)
        if d==1:
            keep=(h[:-2,h[-2].argmax()]>0)&(h[1:-1,prev.argmax()]>0)
            assoc=(h[2:][keep].sum(0)+4*mk)/(keep.sum()+4)
        else:
            u,v=np.triu_indices(d,1);idx=np.flatnonzero(prev)
            pairs=before[:,idx[u]]*before[:,idx[v]]
            cnt=pairs.sum(0);rules=(pairs.T@after+12*p)/(cnt[:,None]+12)
            assoc=rules[cnt>=2].mean(0) if (cnt>=2).any() else after.mean(0)
        lr=sigmoid(x@self.lr)
        self.dicts=[dict(enumerate(row[1:])) for row in x]
        ht=np.array([self.tree.predict_proba_one(z).get(1,0.) for z in self.dicts])
        chain=np.zeros(n)
        z=(self.chain[:,:8]*x).sum(1)
        for j in range(n):
            chain[j]=1/(1+math.exp(-max(-30,min(30,z[j]+self.chain[j,8:8+j]@chain[:j]))))
        scores=np.array([*trees,lstm,trans,mk,bay,bay,assoc,lr,lr,ht,lr,chain,tcn,lr])
        assert np.isfinite(scores).all()
        tie=self.rng.random(n)*1e-10
        ranks=1-order(order(scores+tie))/n
        ranks[6]=ranks[[0,1,2,3,4,5,7]].mean(0)
        self.meta=np.column_stack([np.ones(n),ranks[[0,1,2,3,4,5,7,9,10,13]].T])
        ranks[11]=sigmoid(self.meta@self.stack)
        ranks[11]=1-order(order(ranks[11]+tie))/n
        ranks=np.vstack((ranks,self.extra.predict(self,ranks,tie)))
        experts=ranks[EXPERTS]
        self.w=weights(self.loss,self.params);self.tw=weights(self.loss,self.trial)
        ranks[8]=self.w@experts
        self.eta=math.log(len(EXPERTS))/self.gap if self.gap>1e-10 else None
        self.aw=norm(-self.total*self.eta) if self.eta else norm(np.where(self.total==self.total.min(),0.,-1000.))
        ranks[14]=self.aw@experts
        self.picks=order(np.vstack([ranks,self.tw@experts])+tie)[:,:1 if d==1 else 9]
        return (self.picks+1).tolist()
    def learn(self,nums):
        t=len(self.y);y=np.zeros(self.n);y[np.array(nums)-1]=1
        if t>=10:
            self.X.append(self.x)
            self.lr-=.05*(self.x.T@(sigmoid(self.x@self.lr)-y))/self.n
            cx=np.column_stack([self.x,np.tril(np.tile(y,(self.n,1)),-1)])
            self.chain-=.025*(sigmoid((self.chain*cx).sum(1))-y)[:,None]*cx
            if t>=100:
                for z,v in zip(self.dicts,y):self.tree.learn_one(z,int(v))
                self.opt.zero_grad()
                target=torch.tensor(y,dtype=torch.float32).expand_as(self.out)
                nn.functional.binary_cross_entropy_with_logits(self.out,target).backward()
                self.opt.step()
                self.stack-=.08*(self.meta.T@(sigmoid(self.meta@self.stack)-y))/self.n
                ks=[1] if self.d==1 else SIZES
                hits=np.stack([y[self.picks[:,:k]].sum(1) for k in ks],1)
                costs=1-(hits/np.minimum(ks,self.d)).mean(1)
                self.extra.reward=1-costs[23]
                loss=costs[EXPERTS]
                mix=loss.min()-math.log(max(1e-300,self.aw@np.exp(-self.eta*(loss-loss.min()))))/self.eta if self.eta else loss[self.aw>0].min()
                self.gap+=max(0.,self.aw@loss-mix)
                self.loss.append(loss);self.total+=loss
        self.extra.observe(y,t)
        self.y.append(y);self.lag=(1-y)*(1+self.lag)
        if t>=100:return hits.astype(int)
    def state(self):
        return {'extra':self.extra.info,'hedge':self.w.round(7).tolist(),'ada':self.aw.round(7).tolist(),'rate':round(self.eta,6) if self.eta else None}

def replay(g,raw,old,folder):
    start=time.monotonic()
    n,d,key=GAMES[g];lines=raw.splitlines();end=len(lines)
    assert end>400
    rnd=old.get('round',0)+1
    champ=old.get('next_params',dict(window=100,eta=.5))
    trial=grid(rnd-1)
    if trial==champ:trial=grid(rnd)
    main=Stream(n,d,champ,trial)
    sp=Stream(12,1,champ,trial) if g=='535' else None
    def reveal(i):
        r=json.loads(lines[i]);a=r['result'];day=dt.date.fromisoformat(r['date'])
        assert int(r['id'])==i+1 and len(a)==d+int(g!='645') and all(type(v)==int for v in a)
        assert len(set(a[:d]))==d and min(a[:d])>=1 and max(a[:d])<=n
        if g=='535':assert 1<=a[-1]<=12
        if g=='655':assert 1<=a[-1]<=55 and a[-1] not in a[:d]
        return a,day
    zero=[];digest='0'*64;hist=[];extra=[];recent=[];last=None
    path=folder/(g+'.ndjson')
    with path.open('x') as log:
        for i in range(end+1):
            picks=main.predict() if i>=10 else None
            db=[a[0] for a in sp.predict()] if sp and i>=100 else None
            if sp and 10<=i<100:sp.predict()
            if i>=200:
                lock=dict(N=i,target=i+1,top=picks[:25],candidate=picks[25],bonus=db,params=main.state(),prev=digest)
                if sp:lock['bonus_params']=sp.state()
                digest=sha(js(lock).encode())
                log.write(js(dict(lock=lock,sha=digest))+'\n');log.flush()
                if i==end:break
            a,day=reveal(i)
            if last:assert last<=day
            last=day
            h=main.learn(a[:d])
            if sp:b=sp.learn([a[-1]])
            if i>=200:
                if main.extra.info["low_count"]==3:zero.append(h[16])
                hist.append(h)
                if sp:extra.append(b[:25,0])
                log.write(js(dict(opened=i+1,actual=a,hits=h.tolist()))+'\n')
                recent.append([i+1,a,day.isoformat()])
    H=np.array(hist);assert H.shape==(end-200,26,4)
    def summary(arr):
        return {str(k):[np.bincount(m,minlength=min(k,d)+1).tolist() for m in arr[:, :25,j].T] for j,k in enumerate(SIZES)}
    # Frozen metric. Never select on final 200 rows.
    paired=((H[:-200,25]-H[:-200,8])/np.minimum(SIZES,d)).mean(1)
    delta=float(paired.mean());guard=float(2*paired.std()/math.sqrt(len(paired)))
    promote=delta>max(.001,guard)
    report=dict(triples=len(zero),triple_hist={str(k):np.bincount([int(x[j]) for x in zero],minlength=min(k,d)+1).tolist() for j,k in enumerate(SIZES)},game=g,round=rnd,last=end,date=last.isoformat(),count=end-200,source=sha(raw),head=digest,
        params=champ,trial=trial,next_params=trial if promote else champ,delta=delta,guard=guard,
        scores=[float((H[:-200,j]/np.minimum(SIZES,d)).mean()) for j in [8,25]],
        promoted=promote,hist=summary(H),tail=summary(H[-200:]),bonus=np.sum(extra,0).tolist() if sp else None,
        future=lock,recent=recent[-50:],seconds=round(time.monotonic()-start,2))
    (folder/(g+'.json')).write_text(js(report))
    print(g,rnd,end,report['seconds'],report['scores'],flush=True)
    return report

if __name__=='__main__':
    g=sys.argv[1];folder=Path(sys.argv[2]);folder.mkdir(exist_ok=True)
    prev=Path('results/v3/latest.json')
    old=json.loads(prev.read_text())['games'][g] if prev.exists() else {}
    replay(g,Path('local'+g+'.jsonl').read_bytes(),old,folder)
