"""python sweep.py OUT.json "key=value ..." "key=value ..." : several runs, one file"""
import sys, json, gzip, cases
def rnd(z): return {k: rnd(v) for k, v in z.items()} if isinstance(z, dict) else [rnd(v) for v in z] if isinstance(z, list) else float('%.7g' % z) if isinstance(z, float) else z
out = []
for a in sys.argv[2:]:
    p = dict(cases.D)
    for q in a.split(): k, v = q.split('='); p[k] = v if k in ('case', 'law') else float(v)
    try: o = cases.main(p); print(cases.show(o), flush=True)
    except Exception as e: o = dict(p=p, stop=repr(e)[:300], log={}, snaps=[]); print(a, o['stop'], flush=True)
    E = o['log'].get('E'); o = rnd(o); o['log'].update(E=E) if E else None; out.append(o)
    with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(out, f)
