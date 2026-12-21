"""Prequential MLP, two hidden layers, CPU only. A prediction is scored before SGD."""
import json, os, hashlib, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import train

def advance(game, limit=None):
    root=Path("results")
    summary=root/"status.json"
    status=json.loads(summary.read_text())
    item=status[game]
    path=root/game/"deep.json"
    previous=json.loads(path.read_text()) if path.exists() else None
    name,n,d,k,lo,hi,sha=train.GAMES[game]
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if previous and (previous["data"]!=sha or previous["code"]!=version):
        raise ValueError("Incompatible deep checkpoint")
    records=previous["records"] if previous else []
    start=len(records)
    target=min(item["count"],start+limit if limit else item["count"])
    if start>target or target>hi-lo+1-300: raise ValueError("Invalid target")
    if start==target:return
    import numpy as np
    ds=train.load(name,lo,hi,sha,n,d)
    old=json.loads((root/game/"checkpoint.json").read_text())["records"]
    if len(old)!=item["count"] or any(r["id"]!=lo+100+j or r["actual"]!=ds[100+j] for j,r in enumerate(old)):
        raise ValueError("Baseline mismatch")
    if any(r["id"]!=lo+100+j or r["cutoff"]!=r["id"]-1 or r["hits"]!=len(set(r["pick"])&set(ds[100+j])) for j,r in enumerate(records)):
        raise ValueError("Invalid history")
    data=np.zeros((len(ds),n))
    for j,row in enumerate(ds):data[j,np.array(row)-1]=1
    rng=np.random.default_rng(3721)
    if previous:
        a,b,c,e,w,f=[np.array(m) for m in previous["params"]]
    else:
        def init(x,y):return rng.normal(0,(2/x)**.5,(x,y))
        a,b,c,e,w,f=init(10*n,48),np.zeros(48),init(48,24),np.zeros(24),init(24,n)*.1,np.full(n,np.log(d/(n-d)))
    def forward(i):
        x=data[i-10:i].reshape(-1)-d/n
        h=np.maximum(0,x@a+b)
        z=np.maximum(0,h@c+e)
        p=1/(1+np.exp(-np.clip(z@w+f,-24,24)))
        return x,h,z,p
    def learn(t,y):
        x,h,z,p=t
        err=(p-y)*.012
        dz=(w@err)*(z>0)
        dh=(c@dz)*(h>0)
        w[:]-=np.outer(z,err)
        f[:]-=err
        c[:]-=np.outer(h,dz)
        e[:]-=dz
        a[:]-=np.outer(x,dh)
        b[:]-=dh
    if not previous:
        for i in range(10,100):learn(forward(i),data[i])
    for j in range(start,target):
        i=100+j
        t=forward(i)
        pick=sorted((np.argsort(-t[-1],kind="stable")[:k]+1).tolist())
        hits=len(set(pick)&set(ds[i]))
        records.append(dict(id=lo+i,cutoff=lo+i-1,pick=pick,hits=hits,misses=k-hits,brier=float(np.mean((t[-1]-data[i])**2))))
        learn(t,data[i])
        if len(records)%10==0 or j+1==target:
            params=[m.tolist() for m in (a,b,c,e,w,f)]
            state=dict(code=version,data=sha,records=records,params=params)
            item["deep"]=dict(model="MLP 48-24",count=len(records),last=lo+i,mean=sum(r["hits"] for r in records)/len(records),
              paired_mean=sum(r["hits"][-1] for r in old[:len(records)])/len(records),last_record=records[-1],
              updated=datetime.now(timezone.utc).isoformat(),run=os.getenv("GITHUB_RUN_ID","0"))
            for dest,payload in ((path,state),(summary,status)):
                tmp=dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload,allow_nan=False,separators=(",",":")))
                tmp.replace(dest)
            print(game,"MLP",len(records),lo+i,flush=True)
            if os.getenv("PUSH_PROGRESS")=="1":
                for args in [["add",str(path),str(summary)],["commit","-m",f"{game} MLP draw {lo+i}"],["push","origin","HEAD:progress"]]:
                    subprocess.run(["git",*args],check=True)

if __name__=="__main__":
    for game in train.GAMES:advance(game)
    for game in train.GAMES:
        s=json.loads(Path("results/status.json").read_text())[game]
        if s["count"]<s["total"]:
            train.run(game,100)
            advance(game)
