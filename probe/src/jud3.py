"""python jud3.py OUT cell scene ...: the builder's scenes again, on whole meshes (mine.mesh on the same outlines, film places and sizes): form with the builder's points, form with mine, the builder's judge as it is (its own meshes, 100 or 1000 for its extra term), all against my reference"""
from con import *
import mine
from crack import tears
def simple(P): u, v = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; return P[abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]) > 1e-9*np.hypot(*u.T)*np.hypot(*v.T)]       # corner points in the middle of straight sides dropped: same outline
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); f = float(sys.argv[2])
    for t in sys.argv[3:]:
        ring = t[:4] == 'ring'; o = dict(marks='.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6', pose='', gd='1000' if ring else '100'); q0 = .4 if ring else 1.
        r = build(t, f, o); L = lds(r); T = np.eye(len(L))[:, :r.ns]; T = np.c_[T, np.stack([np.isin(np.arange(len(L)), np.arange(a, a+n)).astype(float) for a, n in r.multi], 1)] if r.multi else T; mu = [b.mu for b in r.sc.b]; mm = lambda q, nl: mine.mesh([simple(P) for P in r.W], [F(q) for F in r.films], [(*p, s) for p, s in r.crit], ROOM, q, nl)
        Ms = [mm(1.4, 2), mm(.9, 2)]; Rs = [mine.Ref(M, mu, L, 3) for M in Ms]; P = [T.T@R.P@T for R in Rs]; d = dict(task=t, cell=f, names=r.names, tears=[tears(M)[0] for M in Ms], bad=max(R.bad for R in Rs), own=dp(P[0], P[1]).round(3).tolist(), ownm=mixt(P[0], P[1], r.ns))
        a = msh(r, 1.4 if f == 1 else .8, 1); d['tb'] = tears(a)[0]; b = mm(1.1, 2)
        for nm, M, n in (('build', a, 4 if f == 1 else 6), ('fine', b, 6)): x, w, lab = mpts(M, n); u = solve(r, x, w, lab, L, chol=False); d[nm] = dp(u.P, P[1]).round(3).tolist(); d[nm+'m'] = mixt(u.P, P[1], r.ns)
        r.sc.gd = 1000. if ring else 100.; J = truth(r, L, .8*q0, 4); d['judge'] = dp(J.P, P[1]).round(3).tolist(); d['judgem'] = mixt(J.P, P[1], r.ns)
        m = lambda v: max(v, key=abs); print(t, 'f%g' % f, 'tears mine %s theirs %d bad %.0e own %.2f' % (d['tears'], d['tb'], d['bad'], m(d['own'])), d['ownm'], ' | '.join('%s %s %.2f mix %s' % (z, r.names[max(range(len(d[z])), key=lambda i: abs(d[z][i]))], m(d[z]), d[z+'m']) for z in ('build', 'fine', 'judge')), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
