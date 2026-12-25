"""python sweep.py OUT.json "key=value ..." "key=value ..." : several runs, one file"""
import sys, json, cases
out = []
for a in sys.argv[2:]:
    p = dict(cases.D)
    for q in a.split(): k, v = q.split('='); p[k] = v if k in ('case', 'law') else float(v)
    try: o = cases.main(p); print(cases.show(o), flush=True)
    except Exception as e: o = dict(p=p, stop=repr(e)[:300], log={}, snaps=[]); print(a, o['stop'], flush=True)
    out.append(o); json.dump(out, open(sys.argv[1], 'w'))
