"""js.py PROGRAM SCENE a=flag|0 fine=1|2: how much the forces jump when a function comes or goes. Along the path: at each place where the set of kept functions differs from the last one, both sets are solved AT THE SAME PLACE, so what is left is the jump alone.
Read: force on every body by the motion as told (scene speeds at t .5), share of that body's force. PROGRAM: flm, ga"""
import sys, json, os, time, resource, numpy as np, scipy.sparse as sp, sc
def main(a):
    prog, n = a[:2]; o = dict(v.split('=') for v in a[2:]); tag = o.pop('out', 'j-' + '-'.join(a).replace('=', '')); A = o.pop('a', 'flag'); fine = int(o.pop('fine', 1)); N = int(o.pop('n', 41)); tau = float(o.pop('tau', 0)); t0, t1 = float(o.pop('t0', .3)), float(o.pop('t1', .7)); d = sc.load(n); a_ = d['rho'] / .05 if A == 'flag' else float(A); p, r = sc.motion(d); V = np.array(r(.5)).ravel(); R = [b.get('R') for b in d['bodies']]; os.makedirs('out', exist_ok=True); st = time.time()
    if prog == 'ga':
        import form; form.TAU = tau or form.TAU; h = 8 / (4 * round(2 / (.625 * min(R)))) / fine; P = form.make(R, h=h, nt=48 * fine, ne=8 * fine); g = P.g
        def mats(q): return P.mats([tuple(v) for v in q])
        def keep(M): l = P.alive(M); l[g] = False; return np.flatnonzero(l)
        def solve(K, M, l): B = (K + a_ * M).tocsr(); f = form.solver(B[l][:, l]); z = np.zeros(P.N); z[g] = V; z[l] = -f(B[l][:, g] @ V); f.free(); return (B @ z)[g]
    else:
        import multi as m; o.setdefault('H', '%g' % ((.5 if len(R) == 2 and min(R) > .15 else .25) / fine)); s, *_ = sc.form(d, dict(o)); s.tau = tau or s.tau; s.rho = 1.; g = s.told
        def mats(q): return s.assemble(q)
        def keep(M): return np.setdiff1d(s.on(M), g)
        def solve(K, M, l): B = K + a_ * M; l = l[B[l, l] > 0]; q = m.LU(sp.csr_matrix(B[np.ix_(l, l)]), True); z = np.zeros(s.N); z[g] = V; z[l] = q(-B[np.ix_(l, g)] @ V); q.free(); return (B @ z)[g]
    L = None; out = []; F0 = None
    for t in np.linspace(t0, t1, N):
        Q = mats(p(t)); K, M = (Q[0], Q[1]) if prog == 'ga' else (Q[1], Q[0]); l = keep(M); F = solve(K, M, l); w = dict(t=float(t), F=F.tolist(), n=len(l))
        if L is not None and (len(l) != len(L) or (l != L).any()): G = solve(K, M, L); w.update(change=len(np.setxor1d(l, L)), jump=(F - G).tolist())
        out.append(w); L = l; json.dump(out, open('out/%s.json' % tag, 'w'))
    F = np.array([w['F'] for w in out]); J = np.array([w['jump'] for w in out if 'jump' in w]).reshape(-1, F.shape[1]); nb = len(R); f = lambda A_: np.stack([np.hypot(A_[:, 3 * i], A_[:, 3 * i + 1]) for i in range(nb)], 1); top = f(F).max(0); med = np.median(f(F), 0); tq = abs(F[:, 2::3]).max(0)
    print(tag, 'places', N, 'with a change', len(J), 'functions changed', sum(w.get('change', 0) for w in out), '| worst jump, % of the largest force a body', np.round(100 * f(J).max(0) / top, 5) if len(J) else 0, '% of the median', np.round(100 * f(J).max(0) / med, 5) if len(J) else 0, 'torque %', np.round(100 * abs(J[:, 2::3]).max(0) / tq, 5) if len(J) else 0, 'n', out[-1]['n'], 'sec %.0f GB %.2f' % (time.time() - st, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
