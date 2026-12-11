#!/usr/bin/env python3
"""pick the smallest rung by rule: least pressure rows among candidates that, at BOTH poses, have cut cells, body-held and R-located
hold targets, no target error, dead pressure rows, and a live pressure row read below 0.05 (a dying row). usage: pick_rung.py <probe.jsonl>..."""
import json, sys
C = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if r.get('stage') == 'probe' and r.get('ok') and r['rung'] != 'duct':
            C.setdefault(r['rung'], {})[r['pose']] = r
ok = {k: v for k, v in C.items() if len(v) == 2 and all(p['ncut'] > 0 and p['n_body'] > 0 and p['n_located'] > 0 and p['n_err'] == 0 and
                                                       p['n_dead_p'] > 0 and p['n_p_live_below_0p05'] > 0 for p in v.values())}
for k, v in sorted(C.items()):
    print(k, 'eligible' if k in ok else 'no', {p: (v[p]['n_p'], v[p]['n_dead_p'], round(v[p]['theta_p_min_live'], 5)) for p in v}, file=sys.stderr)
best = min(ok, key=lambda k: ok[k]['centred']['n_p'])
print(json.dumps({'small': ok[best]['centred']['spec'], 'picked': best, 'census': {p: {q: ok[best][p][q] for q in ('M_cells', 'R_cells', 'nz', 'n_p', 'ncut', 'npieces', 'n_body', 'n_located', 'n_dead_p', 'theta_p_min_live', 'n_p_live_below_0p05')} for p in ok[best]}}, indent=1))
