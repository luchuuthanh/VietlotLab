"""Independent replay checks. Run with compare.py, train.py and results/v2 present."""
from collections import Counter
import json
from compare import GAMES, ALGS, CODE, SIZES, calculate, load, FOLDER

def check(game):
    name,n,d,_,lo,hi,sha=GAMES[game]
    ds=load(name,lo,hi,sha,n,d)
    obj=json.loads((FOLDER/(game+'.json')).read_text())
    rows=obj['rows']
    s=obj['summary']
    assert s['data']==sha and s['code']==CODE and s['game']==game
    assert s['algorithms']==ALGS and s['sizes']==[5,7,8,9]
    assert len(rows)==s['count']==len(ds)-300
    assert [r['id'] for r in rows]==list(range(lo+100,hi-199))
    assert all(r['fit_end']<=r['cutoff']==r['id']-1 and len(r['top'])==8 for r in rows)
    for r in rows:
        for order in r['top']:
            assert len(set(order))==len(order)==9 and 1<=min(order)<=max(order)<=n
    for k in SIZES:
        for j,model in enumerate(ALGS):
            c=Counter(len(set(ds[r['id']-lo]) & set(r['top'][j][:k])) for r in rows)
            assert [c[i] for i in range(min(d,k)+1)]==s['hist'][str(k)][j], (game,k,model)
    for t in (100,150,199,200):
        # Change the target outcome and remove all later draws.
        changed=ds[:t]+[[v%n+1 for v in ds[t]]]
        assert calculate(changed,n,d,lo,t+1)[-1]==rows[t-100], (game,t)
    print(game,len(rows),'draws, 32 histograms, 4 causality checks passed')

if __name__=='__main__':
    for game in GAMES:check(game)
