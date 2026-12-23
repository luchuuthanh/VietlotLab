"""Lotto 5/35 comparison. Run alongside compare.py, with the same CPU dependencies."""
import csv,io,urllib.request
from compare import (ALGS,SIZES,calculate,summarize,rank,neural,torch,np,Path,
                     XGBClassifier,RandomForestClassifier,hashlib,os,json,CODE)
REV='6945ae4497f8eb57f57f266641ac981d8659ea8a'
FILE='loto_5_35_all_day.csv'
SHA='6b0595658403fc973048084c719ac6de31ff63da13a2058871ade26cb221a231'

def special(ds,end):
    n,d,lo=12,1,1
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
            mask=before[:,prev.argmax()]>0
            markov=(after[mask].sum(0)+8*p)/(mask.sum()+8)
            bayes=(y[:i].sum(0)+100*p)/(i+100)
            # Two consecutive special numbers => next special number.
            match=(hist[:-2,hist[-2].argmax()]>0)&(hist[1:-1,prev.argmax()]>0)
            assoc=(hist[2:][match].sum(0)+4*markov)/(match.sum()+4)
            tie=np.random.default_rng(seed+i).random(n)
            orders=[rank(s,tie) for s in [*(f[j] for f in forecasts),markov,bayes,assoc]]
            borda=rank(-sum(np.argsort(r) for r in orders),tie)
            orders.insert(6,borda)
            picks=[int(o[0]+1) for o in orders]
            rows.append(dict(id=lo+i,cutoff=lo+i-1,fit_end=lo+base-1,top=picks))
    return rows


def run():
    if os.getenv('DATA_DIR'):
        raw=(Path(os.environ['DATA_DIR'])/FILE).read_bytes()
    else:
        url=f'https://raw.githubusercontent.com/LuongTanDat/VietlotFast/{REV}/data/canonical/{FILE}'
        raw=urllib.request.urlopen(url,timeout=60).read()
    raw=raw.replace(b'\r\n',b'\n').rstrip()+b'\n'
    assert hashlib.sha256(raw).hexdigest()==SHA
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))[1:][::-1]
    assert [int(r[0]) for r in rows]==list(range(1,1044))
    ds=[list(map(int,r[4].split(','))) for r in rows]
    bonus=[[int(r[5])] for r in rows]
    assert all(len(set(x))==len(x)==5 and 1<=min(x)<=max(x)<=35 for x in ds)
    assert all(1<=x[0]<=12 for x in bonus)
    end=len(rows)-200
    main=calculate(ds,35,5,1,end)
    db=special(bonus,end)
    hist=summarize(main,ds,35,5,1)
    count=[0]*8
    records=[]
    for i,(m,b) in enumerate(zip(main,db),100):
        assert m['id']==b['id']==i+1 and m['cutoff']==b['cutoff']==i and m['fit_end']==b['fit_end']<=i
        assert len(m['top'])==len(b['top'])==8
        for j,v in enumerate(b['top']):
            assert 1<=v<=12
            count[j]+=int(v==bonus[i][0])
        records.append([ds[i],*m['top'],bonus[i][0],b['top'],rows[i][2],rows[i][3]])
    assert len(records)==743
    for t in [100,150,199,200]:
        assert calculate(ds[:t]+[[1,2,3,4,5]],35,5,1,t+1)[-1]==main[t-100]
        assert special(bonus[:t]+[[bonus[t][0]%12+1]],t+1)[-1]==db[t-100]
    summary=dict(game='LOTO_5_35',count=len(records),first=101,last=end,sizes=SIZES,algorithms=ALGS,
        hist=hist,bonus=count,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),core=CODE,data=SHA,run='0')
    for name,obj in [('LOTO_5_35',records),('summary35',summary)]:
        Path(name+'.json').write_text(json.dumps(obj,separators=(',',':')))
    print(len(records),count,records[-1][-2:])
if __name__=='__main__':run()
