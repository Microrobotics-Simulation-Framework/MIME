"""python many.py OUT 'args1' 'args2' ...: several runs, one table line each, forces kept"""
import sys, json, time
from relay import *
D = []
for q in sys.argv[2:]:
    a = dict(x.split('=') for x in q.split()); sc = a['scene']; kw = {k: (v if k == 'mode' else int(v) if k in ('steps', 'nq') else float(v)) for k, v in a.items() if k != 'scene'}; t = time.time()
    try: o = march(sc, **kw); r, k, f = kicks(o, .15*kw.get('h', 1.))
    except Exception as e: print(q, 'FAILED', repr(e), flush=True); D.append(dict(a=q, fail=repr(e))); continue
    r['a'] = q; r['shift'] = [sum(x['sh'] for x in o[2:] if x['sh'] > 0), sum(x['P'] for x in o[1:])*(o[1]['s']-o[0]['s'])]; r['joins'] = max(max(x['joins']) for x in o); print(json.dumps(r), round(time.time()-t), flush=True)
    i = np.argsort(-k*(np.arange(len(k))*kw.get('h', 1.)/kw['steps'] > .15*kw.get('h', 1.)))[:9]
    for j in sorted(i): print('   s %.5f kick %.5f F %.3f' % (o[j]['s'], k[j], f[j]), o[j]['ev'], np.round(o[j]['w'], 4))
    D.append(dict(r=r, s=[x['s'] for x in o], P=[x['P'] for x in o], E=[x['E'] for x in o], ev=[x['ev'] for x in o], w=[x['w'] for x in o], sh=[x['sh'] for x in o])); json.dump(D, open(sys.argv[1], 'w'))
