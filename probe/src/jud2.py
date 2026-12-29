"""python jud2.py OUT cell scene ...: builder's scenes, points, solve and form (con.py path) judged by my reference on meshes of the builder's kind (sizes .9, .5) and by the builder's judge with its extra term at 100, 1000 and 1"""
from con import *
import mine, os
FINE = os.environ.get('FINE')
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); f = float(sys.argv[2])
    for t in sys.argv[3:]:
        ring = t[:4] == 'ring'; o = dict(marks='.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6', pose='', gd='1000' if ring else '100'); 
        if ring: o['q'] = '.4'
        r = build(t, f, o); L = lds(r); T = np.eye(len(L))[:, :r.ns]; T = np.c_[T, np.stack([np.isin(np.arange(len(L)), np.arange(a, a+n)).astype(float) for a, n in r.multi], 1)] if r.multi else T; mu = [b.mu for b in r.sc.b]; P = [T.T@mine.Ref(msh(r, q, 2), mu, L, 3).P@T for q in (.9, .5)]; d = dict(task=t, cell=f, names=r.names, own=dp(P[0], P[1]).round(3).tolist(), ownm=mixt(P[0], P[1], r.ns)); q = float(o.get('q', 1))
        x, w, lab = mpts(msh(r, .6, 2), 6) if FINE else mpts(msh(r, 1.4 if f == 1 else .8, 1), 4 if f == 1 else 6); u = solve(r, x, w, lab, L, chol=False); d['form'] = dp(u.P, P[1]).round(3).tolist(); d['fmix'] = mixt(u.P, P[1], r.ns)
        for gd in (100., 1000., 1.): r.sc.gd = gd; J = truth(r, L, .8*q, 4); d['j%g' % gd] = dp(J.P, P[1]).round(3).tolist(); d['jm%g' % gd] = mixt(J.P, P[1], r.ns)
        m = lambda v: max(v, key=abs); k = [i for i, n in enumerate(r.names) if i >= r.ns or n in ('open', 'shear')]; print(t, 'f%g' % f, 'own %.2f' % m(d['own']), d['ownm'], ' | '.join('%s %.2f pair %s mix %s' % (a, m(d[a]), [d[a][i] for i in k], d[b]) for a, b in (('form', 'fmix'), ('j100', 'jm100'), ('j1000', 'jm1000'), ('j1', 'jm1'))), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
