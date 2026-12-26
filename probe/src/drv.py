"""Runs the frozen soft-body code on the cases of cas.py. python drv.py OUT name:key=value,key=value ... ; keys: k (fluid cells across the thinnest part) or h, n (solid triangles across: 2 = one side each half), dt, el, rule, rg, asp, nk, itmax, acc, soft"""
import sys, json, gzip, time, numpy as np, cas, cs, geo, geo3, sf, sf3, law7, shapes as sh
D = dict(k=0., h=0., n=1., dt=.02, el=7, rule=3, rg=3, asp=0., nk=8, itmax=60, acc=5, soft=0., vac=0, ring=.15, tol=1e-11, budget=2800., mesh=0, T=0., Gf=1.)
def thin(B): return 2 * B['b'] if B['kind'] not in ('L', 'cross') else cas.corner(B)[0] * (1 if B['kind'] == 'L' else 2)
def body(C, i, p):
    B = C['bodies'][i]; el = int(p['el']); t = thin(B); ny = max(1, int(round(2 * p['n'] * (2 if el == 3 else 1)))) ; H = t / ny; o = np.array(B['at']); w = B.get('w', B['a'] / 4)
    if B['kind'] in ('L', 'cross'): P = sh.outline(B['kind'], H, a=B['a'], w=B['w']); X, T, bd = sh.body_mesh(P, H)
    elif p['mesh']: P = sh.outline('strip', H, a=B['a'], b=B['b'], w=w); X, T, bd = sh.body_mesh(P, H, sh.cuts(P, H, w, B['b']))
    else: X, T, bd = cs.regular(B['a'], B['b'], w, ny, p['asp'] or (2. if t / 2 / B['a'] < .03 else 1.))
    loc = X + o; mid = loc[T].mean(1); st = cas.stiff(C, i, mid); fac = np.where(st > 0, B.get('ratio', 1.), 1.); s_ = p['soft'] or B.get('soft', 1.); q = dict(el=el); cu = lambda m, u: cas.place(C, .5 * (loc[u[:, 0]] + loc[u[:, 1]])) - C['c']
    S = cs.solid(q, cas.place(C, loc) - C['c'], T, bd, B['rho'], B['G'] * p['Gf'], B['bulk'] * B['G'] * p['Gf'], s_, fac, st, (), cu); e = cas.ends(C, i, mid); mod = sf if el == 3 else sf3; b = mod.Body(S, C['c']); lm = loc
    if el == 7: E = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); u = np.unique(E, axis=0); lm = np.concatenate([loc, .5 * (loc[u[:, 0]] + loc[u[:, 1]])]); w_ = np.array([-1, -1, -1, 4, 4, 4]) / 9; lm = np.concatenate([lm, np.einsum('a,cak->ck', w_, lm[S.T[:, :6]])])
    return b, (S.partmass(e[:, 0]), S.partmass(e[:, 1])), S.M1 @ cas.load(C, i, lm), S.X.copy()
def main(name, p):
    t0 = time.time(); C = cas.case(name); out = []; stop = 'end'; r = None; el = int(p['el']); mod = sf if el == 3 else sf3; geo3.ACROSS = geo3.ELLIPSE = True; sf.geo = geo; n = int(round((p['T'] or C['T']) / p['dt'])); h = p['h'] or min(thin(B) for B in C['bodies']) / p['k']; m = int(np.ceil(C['L'] / h - 1e-6)); h = C['L'] / m
    try:
        Q = [body(C, i, p) for i in range(len(C['bodies']))]; B = [q[0] for q in Q]; push = lambda r, i, rm, Qm, t: cas.beat(C['bodies'][i], t) * Q[i][2]
        def J(): return [cs.mangle(q[1][1], q[3], b.x()) - cs.mangle(q[1][0], q[3], b.x()) for q, b in zip(Q, B)]
        kw = dict(two=1, rg=int(p['rg']) if el == 7 else 2, ring=p['ring'], vac=int(p['vac']), push=push, tol=p['tol'], itmax=int(p['itmax']), acc=int(p['acc'])); kw.update(dict(damp=1) if el == 3 else dict(rule=int(p['rule']), nk=int(p['nk']))); r = mod.Run(B, [C['L']] * 2, h, p['dt'], C['rhof'], C['mu'], cas.start(C), **kw)
        def row(): j = J(); return [float(r.t)] + [float(z) for b, q in zip(B, j) for z in (*b.c, *b.V, b.L / b.I(), q)]
        out.append(row())
        for i in range(n):
            r.step(); out.append(row())
            if time.time() - t0 > p['budget']: stop = 'budget'; break
    except (sf.Stop, sf3.Stop, AssertionError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as e: stop = repr(e)[:160]
    L = r.log if r else []; g = lambda v: [g(x) for x in v] if isinstance(v, (list, tuple)) else float('%.10g' % v) if isinstance(v, float) else v; keep = [k for k in ('dE', 'dT', 'St', 'E', 'W', 'it', 'true', 'q', 'qb', 'say', 'cells', 'led', 'jmin', 'jall', 'Ee', 'kin', 'cover', 'fit', 'vis', 'area') if L and k in L[0]]
    return dict(case=name, p=p, h=h, stop=stop, want=n, steps=len(L), E0=float(r.E0) if r else 0., mass=[float(b.S.mass) for b in r.B] if r else [], nodes=[int(b.S.N) for b in r.B] if r else [], out=g(out), log={k: g([l[k] for l in L]) for k in keep}, seconds=time.time() - t0)
if __name__ == '__main__':
    res = []
    for a in sys.argv[2:]:
        nm, _, q = a.partition(':'); p = dict(D)
        for z in q.split(','): k, v = z.split('='); assert k in D, k; p[k] = float(v)
        o = main(nm, p); res.append(o); l = o['log']; gzip.open(sys.argv[1], 'wt').write(json.dumps(res)); E = max(o['E0'], np.abs(np.cumsum(l.get('W', [0]))).max(), 1e-300)
        print(a, o['stop'], '%d/%d' % (o['steps'], o['want']), 'nodes', o['nodes'], '%.0fs' % o['seconds'], 'it', max(l.get('it', [0])), 'q %.2f' % max(l.get('q', [0])), 'sum up %.0e' % (max(l.get('dT', [0])) / E), 'E up %.0e' % (max(l.get('dE', [0])) / E), 'store %.0e' % min(l.get('St', [0])), 'say', sorted(set(l.get('say', []))), np.round(o['out'][-1], 5).tolist() if o['out'] else '', flush=True)
