"""go.py <out> <case> gam=a,b,.. key=val ... pose ...: one record a pose and gam (0 is always run first).
case: cav (box 4 x 4, body force), ring[:R] (disc in a box 8 x 8), film:<gap> (flat-bottomed body over the low wall, box 12 x 6), plate[:t] (thin plate in a box 12 x 12), or a case of drv.py. pose: as drv.py; b<i> 12 fixed random poses; c<s> a line at s cells over the low wall.
keys: q L tol ng m reg split (1: rows on each connected bit) fw (1: side weight, 0: none) str (1: strengths) qr (0/1) r gp (row link's own gam) only"""
import sys, json, time, resource, numpy as np, bz, tie, drv, bench_cases as bc
rng = np.random.default_rng(8); BP = [(*rng.random(2), float(.15 + rng.random() * (np.pi / 2 - .3))) for _ in range(12)]
def case_of(n, q, m, reg):
    k, *z = n.split(':'); no = lambda p, X, hp: np.zeros(len(X), bool)
    if k == 'cav': return dict(box=bc.Box(0, 4, 0, 4), bodies=[], motions={'-': ((0, 0), 0)}, force=lambda x: np.stack([np.cos(1.1 * x[..., 1] + .3), np.sin(.9 * x[..., 0] + .2)], -1)), no
    if k == 'ring': return dict(box=bc.Box(-4, 4, -4, 4), bodies=[bc.Disc((.13, -.21), float(z[0]) if z else 1.7)], motions=dict(slide=((1, 0), 0), squeeze=((0, 1), 0), rotate=((0, 0), 1))), no
    if k == 'plate': return dict(box=bc.Box(-6, 6, -6, 6), bodies=[bc.stadium(3., float(z[0]) if z else .05, (0, 0), np.pi / 4)], motions=dict(slide=((1, 0), 0), squeeze=((0, 1), 0), rotate=((0, 0), 1))), no
    if k == 'film': g = float(z[0]); return dict(box=bc.Box(-6, 6, 0, 6), bodies=[bc.stadium(3., 1., (0, 1 + g), 0.)], motions=dict(slide=((1, 0), 0), squeeze=((0, 1), 0), rotate=((0, 0), 1))), no
    c, s, _ = drv.case_of(n, q, m, 'throat' if reg == 'rule' else reg); return c, (no if reg == 'none' else s)
def pose_of(a, case, h):
    if a[0] == 'b' and a[1:].isdigit(): return BP[int(a[1:])]
    if a[0] == 'c': return .37, 1 - float(a[1:]) if float(a[1:]) > 1e-3 else -float(a[1:]), 0.
    return drv.pose_of(a, case, h)
def one(out, cid, gams, a, q=1., L=6, tol=1e-4, ng=10, m=8., reg='rule', split=1, fw=1, str=0, qr=0, r=1e8, gp=None, xl=1, wl=1, tag='', quiet=0):
    case, sp_ = case_of(cid, q, m, reg); po = pose_of(a, case, q); t0 = time.time(); p = tie.TP(case, q, po, sp_, int(L), tol, int(ng)); U = bz.twists(p) if p.g.nb else np.zeros((p.nl, 1)); ta = time.time() - t0; p.xl = int(xl); p.wl = int(wl); base = None; res = []
    for g in [0.] + [g for g in gams if g > 0]:
        t = time.time(); p.assemble(g, gp if g > 0 else None, int(split), int(fw), keep=bool(qr)); t1 = time.time(); S, mu, xm, rs = tie.lu(p, U); t2 = time.time()
        F = [float(p.fS @ S[:, 0])] if 'force' in case else [-float(v) for v in np.einsum('ij,ij->j', U, p.forces(S, mu, U))] if not p.flux else [float(v[0] @ S[:, 0] + v[1] @ U[:, 0]) for v in p.flux.values()]
        o = dict(tag=tag, case=cid, pose=a, po=po, gam=g, gp=gp, q=q, L=int(L), Lf=p.Lf, reg=reg, split=split, fw=fw, xl=xl, wl=wl, tol=tol, ng=ng, F=F, res=rs, xm=xm, ns=p.ns, nR=p.nR, nleaf=p.nleaf, nq=p.nq, nnz=p.nnz, nlk=len(p.lk_), nbits=int((p.nbit > 1).sum()), tiny=sorted(float(v) for v in p.ar)[:4], tasm=t1 - t, tlu=t2 - t1, tgeo=ta)
        if g == 0: base = (S, mu, F); o['lev'] = 0
        else:
            d = S - base[0]; e = mu[:p.nR] - base[1][:p.nR]; en = np.sqrt(np.einsum('ij,ij->j', d, p.K0 @ d) / np.einsum('ij,ij->j', base[0], p.K0 @ base[0])); f = lambda y: np.einsum('paj,pab,pbj->j', y.reshape(p.nP, 3, -1), p.G, y.reshape(p.nP, 3, -1))
            one_ = np.zeros((p.nR, 1)); one_[::3] = 1; b0 = base[1][:p.nR]; av = lambda y: y - one_ * ((p.ar @ y[::3]) / p.ar.sum()); o.update(dF=[x / y - 1 for x, y in zip(F, base[2])], du=en.tolist(), dp=np.sqrt(f(av(e)) / f(av(b0))).tolist(), lev=sum(p.lv[l[0]] != p.lv[l[2]] for l in p.lk_))
        if str: o['lamK'], o['beta'], o['betaT'] = tie.strength(p)
        if qr and not p.load: v, pv, x, rw = tie.qr(p, U, r); o.update(qr=v[-1], qr1=v[0], piv=pv, xqr=x, row=rw)
        o['rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20; o['lev'] = int(o['lev']); open(out, 'a').write(json.dumps(o) + '\n'); res.append(o)
        if not quiet: j = 0 if len(F) == 1 else 1; print(f"{a[:26]:>18} q{q:g} L{p.Lf} n{p.ns} g{g:7.0e} F {F[j]:.9g}", f"dF {o['dF'][j]:+.2e} du {o['du'][j]:.1e} dp {o['dp'][j]:.1e} lk {o['nlk']}/{o['lev']}" if g else '', f"tiny {o['tiny'][0]:.0e} nb {o['nbits']}", f"lamK {o['lamK']:.1e} beta {o['beta']:.2e} {o['betaT']:.2e}" if str else '', f"qr {100 * (o['qr'][j] / F[j] - 1):+.6f}% piv {o['piv']:.0e}" if 'qr' in o else '', f"res {rs:.0e} {ta:.0f}+{t1 - t:.0f}+{t2 - t1:.0f}s {o['rss']:.1f}G", flush=True)
    return res
if __name__ == '__main__':
    out, cid = sys.argv[1:3]; kw, G, ps = {}, [1e-2], []
    for a in sys.argv[3:]:
        if '=' in a:
            k, v = a.split('=')
            if k == 'gam': G = [float(x) for x in v.split(',')]
            else: kw[k] = v if k in ('tag', 'reg') else float(v)
        else: ps.append(a)
    for a in ps:
        try: one(out, cid, G, a, **kw)
        except Exception as e: import traceback; traceback.print_exc(limit=4); open(out, 'a').write(json.dumps(dict(error=repr(e)[:200], case=cid, pose=a, **kw)) + '\n')
