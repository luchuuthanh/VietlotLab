"""V3.2 online experts. Only past observations and pending input features are accepted."""
from collections import deque
import numpy as np
from catboost import CatBoostClassifier

NAMES=['N bình thường','Nhóm 0x','KNN','HMM','Bayesian Network','Genetic Algorithm',
       'Particle Swarm','CatBoost','LinUCB','Bayesian Optimization']
BASE=[0,1,2,3,4,5,7,9,10,11,12,13]
def simplex(a):
    a=np.maximum(.001,a)
    return a/a.sum(-1,keepdims=True)
def ranks(a,tie):
    return 1-np.argsort(np.argsort(-(np.asarray(a)+tie),axis=-1),axis=-1)/len(tie)

class Extras:
    def __init__(self,n,d):
        self.n=n;self.d=d
        self.rng=np.random.default_rng(310+n)
        self.arm_count=len(BASE)+6
        self.inv=np.tile(np.eye(5),(self.arm_count,1,1))
        self.b=np.zeros((self.arm_count,5))
        self.history=deque(maxlen=75)
        self.mix=np.ones((3,6))/6
        self.low=np.arange(1,n+1)<=9
        self.em=np.array([.45,1.55])*d/n
        self.post=np.full(n,.5)
        self.storage=np.empty((2048,n))
        self.used=0
    def observe(self,y,t):
        if t==len(self.storage):self.storage=np.vstack((self.storage,np.empty_like(self.storage)))
        self.storage[t]=y
        # Per-ball two-state hidden Markov filter, symmetric 0.90 transition persistence.
        prior=.1+.8*self.post
        v=prior*np.where(y,self.em[1],1-self.em[1])
        self.post=v/(v+(1-prior)*np.where(y,self.em[0],1-self.em[0]))
        if t<100:return
        self.history.append((self.pool,y))
        j=self.arm;v=self.inv[j]@self.ctx
        self.inv[j]-=np.outer(v,v)/(1+self.ctx@v)
        self.b[j]+=self.ctx*self.reward
    def tune(self):
        x,y=map(np.asarray,zip(*self.history))
        # Score candidates on a rolling archive of actual prequential ranks.
        ks=[1] if self.d==1 else [5,7,8,9]
        def score(w):
            scores=np.einsum('we,ten->wtn',w,x,optimize=True)
            ids=np.argsort(-scores,axis=-1,kind='stable')[:,:,:max(ks)]
            hits=np.take_along_axis(y[None,:,:],ids,axis=-1).cumsum(2)
            return np.mean(hits[:,:,np.array(ks)-1]/np.minimum(ks,self.d),axis=(1,2))
        r=self.rng
        # A21 selection, crossover, mutation and elitism.
        pop=np.vstack([self.mix[0],r.dirichlet(np.ones(6),11)])
        for _ in range(3):
            elite=pop[np.argsort(-score(pop))[:4]]
            parents=elite[r.integers(4,size=(2,8))]
            children=np.where(r.random((8,6))<.5,*parents)+r.normal(0,.04,(8,6))
            pop=np.vstack((elite,simplex(children)))
        self.mix[0]=pop[score(pop).argmax()]
        # A22 personal best and global best on the simplex.
        pos=np.vstack((self.mix[1],r.dirichlet(np.ones(6),8)))
        vel=np.zeros_like(pos);personal=pos.copy();best=score(pos)
        for _ in range(4):
            global_best=personal[best.argmax()]
            vel=.55*vel+1.3*r.random(pos.shape)*(personal-pos)+1.3*r.random(pos.shape)*(global_best-pos)
            pos=simplex(pos+vel);now=score(pos);ok=now>best
            personal[ok]=pos[ok];best[ok]=now[ok]
        self.mix[1]=personal[best.argmax()]
        # A25 Gaussian process with RBF covariance and UCB acquisition.
        def kernel(a,b):return np.exp(-4*np.sum((a[:,None]-b[None,:])**2,axis=2))
        candidates=r.dirichlet(np.ones(6),128)
        X=np.vstack((self.mix[2],r.dirichlet(np.ones(6),5)));Y=score(X)
        for _ in range(8):
            K=kernel(X,X)+.002*np.eye(len(X));C=kernel(X,candidates)
            A=np.linalg.solve(K,C)
            mu=Y.mean()+(Y-Y.mean())@A
            sd=np.sqrt(np.maximum(0,1-(C*A).sum(0)))
            j=(mu+1.5*max(.005,Y.std())*sd).argmax()
            pt=candidates[[j]];candidates=np.delete(candidates,j,0)
            X=np.vstack((X,pt));Y=np.append(Y,score(pt))
        self.mix[2]=X[Y.argmax()]
    def predict(self,stream,base,tie):
        n,d=self.n,self.d;t=len(stream.y);p=d/n
        H=self.storage[:t];prev=H[-1];older=H[-2]
        # The label j+1 must precede both N-1 and N.
        past=H[1:-3];after=H[2:-2]
        a=H[:-4]@older;b=past@prev
        need=min(2,d);sel=(a>=need)&(b>=need)
        support=int(sel.sum())
        if not support:sel=(a+b)==(a+b).max()
        pair=(((a+b)*sel)@after)
        pair+=.0001*older+.000001*(n-np.arange(n))
        # A17: exact 0x count; triples have a dedicated conditional distribution.
        c=int(prev[self.low].sum())
        same=H[:-1,self.low].sum(1)==c
        w=(H[:-1]@prev)*same
        group=(w@H[1:]) if w.sum() else same.astype(float)@H[1:]
        # A18 Euclidean nearest neighbors on lag and frequency features.
        mat=np.asarray(stream.X[-300:])
        dist=np.mean((mat-stream.x)**2,axis=(1,2))
        j=np.argsort(dist)[:15]
        knn=np.average(H[-len(mat):][j],axis=0,weights=1/(.0001+dist[j]))
        hmm=self.em[0]+(.1+.8*self.post)*(self.em[1]-self.em[0])
        # A20 fixed DAG: prior repeat, prior band occupancy and short frequency -> occurrence.
        bands=np.eye(1+n//10)[np.arange(1,n+1)//10]
        h=H[-301:];prefix=np.vstack([np.zeros(n),np.cumsum(h,axis=0)])
        recent=prefix[1:]-prefix[np.maximum(0,np.arange(1,len(h)+1)-10)]
        state=4*h+2*((h@bands@bands.T)>=2)+(recent>=2)
        eq=state[:-1]==state[-1]
        bn=((eq*h[1:]).sum(0)+12*p)/(eq.sum(0)+12)
        if t%50==0:
            self.cat=CatBoostClassifier(iterations=20,depth=4,learning_rate=.1,verbose=False,
                random_seed=3721,thread_count=1,allow_writing_files=False)
            self.cat.fit(mat.reshape(-1,8),H[-len(mat):].reshape(-1))
        cat=self.cat.predict_proba(stream.x,thread_count=1)[:,1]
        new=ranks([pair,group,knn,hmm,bn,cat],tie)
        self.pool=np.stack([base[6],base[11],new[0],new[2],new[4],new[5]])
        if t%25==0 and len(self.history)>=25:self.tune()
        ga,pso,bo=self.mix@self.pool
        # LinUCB only sees the reward of the selected expert.
        arms=np.vstack([base[BASE],new])
        self.ctx=np.array([1.,c/d,older@prev/d,H[-10:,self.low].sum()/(10*d),np.std(H[-20:].mean(0))])
        proj=self.inv@self.ctx
        utility=(proj*self.b).sum(1)+.3*np.sqrt(np.maximum(0,proj@self.ctx))
        self.arm=int(utility.argmax())
        self.info={'pair_matches':support,'low_count':c,'group_matches':int(same.sum()),
            'arm':(BASE+[15,16,17,18,19,22])[self.arm]+1,'mix':self.mix.round(7).tolist()}
        out=np.vstack((new[:5],ga,pso,new[5],arms[self.arm],bo))
        assert np.isfinite(out).all()
        return out
