"""racelie.py: the race's own runs, lies of the grid against lie 0: force of the last body at t > .35, half range over the lies {0,1,2 turned}, and over all, % of the largest. Reads only."""
import json,glob,numpy as np,collections
G=collections.defaultdict(dict)
for f in glob.glob('seats/r11*/runner_out/**/*.json',recursive=True):
    b=f.split('/')[-1]
    if b.split('_')[0] not in('new','rad','plain','two') or 'SUMMARY' in b: continue
    try: R=json.load(open(f))
    except Exception: continue
    if not isinstance(R,dict) or R.get('race')!=11 or R['end']!='done' or R['kind']!='told': continue
    o={k:v for k,v in R['options'].items() if k not in('lie','who','prog','soft','limit','resume','alarm')}
    G[R['scene'],R['point'],R['step'],R['who'],json.dumps(o)][R['lie']]=R
for k,v in sorted(G.items()):
    if 0 not in v or len(v)<2 or not any(l in v for l in(1,2)): continue
    for nm in('force','push'):
        F={l:np.array([r[nm] for r in R['rows']]) for l,R in v.items()}; t=np.array([r['t'] for r in v[0]['rows']]); j=t>.349; b=F[0].shape[1]-3; S=np.hypot(*F[0][j][:,b:b+2].T).max(); h=lambda L:(lambda A:100*np.hypot(*((A.max(0)-A.min(0))/2)[j][:,b:b+2].T)/S)(np.array([F[l] for l in L]))
        A=h([l for l in v if l<3]); B=h(list(v)); print('%-10s %-8s %-5g %-5s %s %-5s lies %s turned %.2f / %.2f  all %.2f / %.2f'%(*k[:4],k[4] if k[4]!='{}' else '',nm,sorted(v),A.max(),A.mean(),B.max(),B.mean()))
