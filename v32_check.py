"""Audit replay logs without using the training classes."""
import hashlib,json,sys,os,math,datetime
from pathlib import Path
def js(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def read(p):return json.loads(p.read_bytes())
def audit(g,folder):
    s=read(folder/(g+'.json'))
    src=Path('local'+g+'.jsonl').read_bytes()
    assert hashlib.sha256(src).hexdigest()==s['source']
    lines=src.splitlines()
    d=5 if g=='535' else 6
    last=len(lines)
    assert s['count']==last-200 and s['last']==last
    prev='0'*64
    score={k:[[0]*(min(d,k)+1) for _ in range(25)] for k in (5,7,8,9)}
    tail={k:[[0]*(min(d,k)+1) for _ in range(25)] for k in score}
    special=[0]*25;triple=[[] for _ in range(4)]
    with (folder/(g+'.ndjson')).open() as f:
        for i in range(200,last+1):
            row=json.loads(next(f));pred=row['lock']
            assert pred['prev']==prev and pred['N']==i and pred['target']==i+1
            prev=hashlib.sha256(js(pred).encode()).hexdigest()
            assert prev==row['sha']
            assert len(pred['top'])==25
            for a in pred['top']+[pred['candidate']]:
                assert len(a)==len(set(a))==9 and min(a)>=1 and max(a)<=int(g[1:])
            assert len(pred['params']['extra']['mix'])==3
            for w in pred['params']['extra']['mix']:
                assert len(w)==6 and min(w)>=0 and abs(sum(w)-1)<.00001
            for name in ('ada','hedge'):
                w=pred['params'][name]
                assert len(w)==23 and min(w)>=0 and abs(sum(w)-1)<.00001
            if g=='535':assert len(pred['bonus'])==26 and all(1<=v<=12 for v in pred['bonus'])
            if i==last:
                assert pred==s['future'] and prev==s['head'] and not f.read()
                break
            r=json.loads(next(f));actual=json.loads(lines[i])['result']
            assert r['opened']==i+1 and r['actual']==actual
            if sum(x<10 for x in json.loads(lines[i-1])['result'][:d])==3:
                for z in range(4):triple[z].append(r['hits'][16][z])
            for j,a in enumerate(pred['top']+[pred['candidate']]):
                for b,k in enumerate(score):
                    h=len(set(a[:k]).intersection(actual[:d]))
                    assert r['hits'][j][b]==h
                    if j<25:
                        score[k][j][h]+=1
                        if i>=last-200:tail[k][j][h]+=1
                if g=='535' and j<25:special[j]+=int(pred['bonus'][j]==actual[-1])
    for k in score:
        assert score[k]==s['hist'][str(k)] and tail[k]==s['tail'][str(k)]
    for idx,k in enumerate(score):
        assert [triple[idx].count(h) for h in range(min(d,k)+1)]==s['triple_hist'][str(k)]
        assert len(triple[idx])==s['triples']
    if g=='535':assert special==s['bonus']
    assert s['next_params']==(s['trial'] if s['delta']>max(.001,s['guard']) else s['params'])
    assert s['trial']['window'] in [10,20,30,50,100,200] and .125<=s['trial']['eta']<=4
    print('PASS',g,s['count'],'ordered reveals, 100 histograms, last 200, chain',prev)
    return s
if __name__=='__main__':
    folder=Path(sys.argv[1])
    games={g:audit(g,folder) for g in ('535','645','655')}
    assert len({s['round'] for s in games.values()})==1
    report=dict(games=games,run=os.getenv('GITHUB_RUN_ID','0'),code=os.getenv('GITHUB_SHA','local'),
        input=os.getenv('SOURCE_SHA','local'),version='V3.2',round=games['535']['round'])
    (folder/'latest.json').write_text(js(report))
