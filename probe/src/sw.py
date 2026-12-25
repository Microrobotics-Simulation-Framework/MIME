"""python sw.py OUT.jsonl levs key=value ...   runs hc.run at each step level in levs (comma list); one line of numbers a level"""
import sys, json, hc
out, levs, *a = sys.argv[1:]
for L in levs.split(','):
    o = hc.args(a + ['lev=' + L], hc.DEF); r = hc.run(o); r['hist'] = r['hist'][::max(1, len(r['hist']) // 60)]; open(out, 'a').write(json.dumps(r, default=float) + '\n'); print({k: v for k, v in r.items() if k not in ('hist', 'opt')}, flush=True)
