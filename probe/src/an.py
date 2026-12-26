"""python an.py FOLDER..: tables of tests 1, 2 and 4 from out/*.json. Every number is computed here from what the runs wrote."""
def t1_force():
    import scenes; return scenes.FORCE
import sys as _s; _s.path.insert(0, '.')
import sys, json, glob, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H+'/pub'); import t1
F = [f for a in sys.argv[1:] for f in glob.glob(a+'/**/files/out/*.json', recursive=True)]; D = [json.load(open(f)) for f in F]
T = {(d['form'], d['scene'], d['h'], d['a']): d for d in D if d.get('test') == 1}; f = lambda v: '%.2g' % v
print('TEST 1\nform scene h a | S energy, flow | left at 1e-6 cell: energy, flow | judged down to | largest foretold kick, %% of the force from rest | spread of E | noise | verdict')
for k in sorted(T):
    d = T[k]
    if 'zoom' not in d: continue
    base = T.get((k[0], 'corner', k[2], k[3])) if k[1] == 'shift' else None; v = t1.verdict(d, base and base['med'])
    kk = 100*max(t1.kick(d)) if d['a'] and k[1] in t1_force() and not k[0].startswith('toy') else float('nan'); s = max(v['S']); w = 'control' if k[1] == 'carried' else 'PASS' if s <= 5 and not kk > 2 else 'FAIL' if s > 20 or kk > 10 else 'doubt'
    print(*k, '|', *map(f, v['S']), '|', *map(f, v['J']), '|', *map(f, v['judged_to']), '|', f(kk), '|', f(d['spread']), '|', *map(f, d['noise']), '|', w)
for k in sorted(T):
    if 'gaps' in T[k]: print(*k, 'stop', T[k].get('stop'), '\n   gap: energy, flow against the smallest:', '; '.join('%.0e: %.1e, %.1e' % (g[0], *g[2:]) for g in T[k]['gaps']))
print('TEST 2: worst mixture, %, (+ too stiff, - too soft: the one of largest size); cells; cells foretold in 3-D')
G = {}
for d in D:
    if d.get('test') == 2: G.setdefault((d['form']+('+points' if d['more'] else ''), d['scene'], d['h']), []).extend(d['rows'])
for k in sorted(G):
    R = json.load(open(H+'/pub/ref_%s.json' % k[1])); o = []
    for r in sorted(G[k], key=lambda r: -r['gap']):
        if 'stop' in r: o.append('%g: STOP %s' % (r['gap'], r['stop'][:60])); continue
        e = np.linalg.eigvals(np.linalg.solve(np.array(R['%g' % r['gap']]['R']), np.array(r['R']))).real-1; e = 100*e[np.argmax(abs(e))]; a = 100*(np.diag(r['R'])/np.diag(R['%g' % r['gap']]['R'])-1); o.append('%g: %+.2f (x %+.2f y %+.2f spin %+.2f) %d %.2g' % (r['gap'], e, *a, r['cells'], r['cells3']))
    print(*k, '|', ' ; '.join(o))
print('TEST 4, plane'); Q = {}
for d in D:
    if d.get('test') == 4: Q.setdefault((d['scene'], d['gap'], d['lattice']), []).append((d['h'], d['steps'], round(d['matrix']+(d['solver'] or 0))))
for k in sorted(Q): print(*k, sorted(Q[k], reverse=True))
