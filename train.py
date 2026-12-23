"""Walk-forward research. Only the Python standard library is required."""
import csv, hashlib, io, json, math, os, sys, urllib.request
from pathlib import Path

REV='6945ae4497f8eb57f57f266641ac981d8659ea8a'
GAMES={
 'LOTO_6_45':('mega_6_45',45,6,6,1,1596,'eb0bb5bbaad57332bcc9ae59cbca8ebbe5b0e3457e74b4e89ea02eec0abc58d1'),
 'LOTO_6_55':('power_6_55',55,6,6,1,1431,'c8b9527f00e833b4a32918db4675de45bd6135a6e4f20474bc22263924a4236a'),
 'KENO':('keno',80,20,10,302988,305068,'34bcb187f85a043b9e86210beabe08475a60cbc89fc9969f3750cb967deb616e')}
# Pause training only. Keep the original definition and historical checkpoints.
PAUSED_GAMES = {'KENO'}
GAMES = {key: spec for key, spec in GAMES.items() if key not in PAUSED_GAMES}

def load(name,lo,hi,sha,n,d):
    filename=name+'_all_day.csv'
    if os.getenv('DATA_DIR'):
        raw=(Path(os.environ['DATA_DIR'])/filename).read_bytes()
    else:
        url=f'https://raw.githubusercontent.com/LuongTanDat/VietlotFast/{REV}/data/canonical/{filename}'
        with urllib.request.urlopen(url,timeout=90) as f:
            lines=[next(f)]
            for line in f:
                key=int(line.split(b',',1)[0])
                if lo<=key<=hi: lines.append(line)
                if key==lo: break
        raw=b''.join(lines)
    raw=raw.replace(b'\r\n',b'\n').rstrip(b'\n')+b'\n'
    if hashlib.sha256(raw).hexdigest()!=sha: raise ValueError('Unexpected input '+filename)
    rows=list(csv.reader(io.StringIO(raw.decode())))[1:][::-1]
    draws=[sorted(map(int,r[4].split(','))) for r in rows]
    if [int(r[0]) for r in rows]!=list(range(lo,hi+1)) or any(len(set(a))!=d or len(a)!=d or min(a)<1 or max(a)>n for a in draws): raise ValueError('Invalid data')
    return draws

def run(game,limit):
    name,n,d,k,lo,hi,sha=GAMES[game]
    ds=load(name,lo,hi,sha,n,d)
    out=Path('results')/game
    out.mkdir(parents=True,exist_ok=True)
    path=out/'checkpoint.json'
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    state=json.loads(path.read_text()) if path.exists() else dict(code=code,data=sha,weights=[.25]*4,records=[])
    records=state['records']
    if state['code']!=code or state['data']!=sha or any(r['id']!=lo+100+i or r['actual']!=ds[100+i] for i,r in enumerate(records)): raise ValueError('Incompatible checkpoint')
    end=len(ds)-200
    for i in range(100+len(records),min(end,100+len(records)+limit)):
        weights=state['weights']
        nums=range(1,n+1)
        scores=[[sum(x in row for row in ds[i-w:i])/w for x in nums] for w in (10,30,100)]
        scores.append([1-s for s in scores[1]])
        combined=[sum(a*b for a,b in zip(weights,col)) for col in zip(*scores)]
        picks=[sorted(sorted(nums,key=lambda x:(-s[x-1],x))[:k]) for s in scores+[combined]]
        actual=ds[i]
        hits=[len(set(p)&set(actual)) for p in picks]
        updated=[w*math.exp(.2*(h/k-d/n)) for w,h in zip(weights,hits)]
        state['weights']=[v/sum(updated) for v in updated]
        records.append(dict(id=lo+i,cutoff=lo+i-1,weights=weights,picks=picks,actual=actual,hits=hits,misses=[k-h for h in hits]))
        if len(records)%10==0 or i+1==end:
            state.update(game=game,last=lo+i,total=end-100,random_mean=k*d/n,held_back=[hi-199,hi])
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(state,separators=(',',':')))
            tmp.replace(path)
            print(game,len(records),end-100,lo+i,flush=True)
            if os.getenv('PUSH_PROGRESS')=='1':
                import subprocess
                from datetime import datetime, timezone
                summary=Path('results/status.json')
                current=json.loads(summary.read_text()) if summary.exists() else {}
                current[game]=dict(last=lo+i,count=len(records),total=end-100,run=os.environ.get('GITHUB_RUN_ID',''),updated=datetime.now(timezone.utc).isoformat(),mean=[sum(r['hits'][j] for r in records)/len(records) for j in range(5)],weights=state['weights'],last_record=records[-1])
                summary.write_text(json.dumps(current))
                for args in [['add',str(path),str(summary)],['commit','-m',f'{game} draw {lo+i}'],['push','origin','HEAD:progress']]:
                    subprocess.run(['git',*args],check=True)
if __name__=='__main__':
    for g in GAMES: run(g,int(sys.argv[1]) if len(sys.argv)>1 else 100000)
