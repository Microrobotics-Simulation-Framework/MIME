"""arm.py out kind Re key=val ...   kinds: sweep, fast, energy, eig"""
from rep import *
out, kind, Re = sys.argv[1], sys.argv[2], float(sys.argv[3]); k = dict(a.split('=') for a in sys.argv[4:])
ns = [int(x) for x in k.get('n', '5,20,80,320,1280').split(',')]; forms = k.get('forms', 'snap,fade,klin,klin2,kc1,kflat,kflat4,still,coarse').split(',')
Rp, Wd, Nc, tr = float(k.get('Rp', 2.6)), float(k.get('W', 1)), int(k.get('Nc', 12)), int(k.get('tr', 1)) == 1
rig = Rig3(Nc=Nc, Re=Re, transport=tr, beta=float(k.get('beta', 100))); rig.side = k.get('side', 'both'); f = open(out, 'w'); X0 = (Nc/2-1.37, Nc/2+.13)
def put(o): o.update(side=rig.side, beta=rig.beta, Re=Re, kind=kind, Rp=Rp, W=Wd, tr=tr); f.write(json.dumps(o)+'\n'); f.flush(); print(o, flush=True)
if kind == 'sweep':
    for n in ns:
        rig.blk = False; F0, E0, o = one(rig, 'full', n, X0=X0); put(o)
        for m in forms:
            rig.blk = m[:3] in ('blk', 'flx'); rig.flx = m[:3] == 'flx'
            if m == 'still':     # no event: the patch stands still and is wide enough for the whole path
                sv = Rig3.strength; mid = (X0[0]+1.25, X0[1]); rig.strength = lambda X, a, b, c: sv(rig, mid, a+1., b, c)
                F, E, o = one(rig, 'kflat', n, F0, X0=X0); del rig.strength; o['form'] = 'still'
            else: F, E, o = one(rig, m, n, F0, X0=X0, Rp=Rp, Wd=Wd)
            put(o)
if kind == 'fast':
    for n in ns:
        rig.blk = False; F0, E0, o = one(rig, 'full', n, X0=X0); put(o)
        for c in (0, 2, 8, 32):
            for m in forms:
                rig.blk = m[:3] in ('blk', 'flx'); rig.flx = m[:3] == 'flx'
                F, E, o = one(rig, m, n, F0, X0=X0, Wd=Wd, Rfun=lambda t: Rp+.3+.5*np.sin(2*np.pi*c*t)); o['cyc'] = c; put(o)
if kind == 'energy':
    # no body force, a rough divergence-free field, thin fluid: the plain energy is nearly kept, so a false gain shows
    rig.beta = 0.; one_ = np.ones(rig.nc); G = rig.M
    for n in ns:
        for seed in range(int(k.get('seeds', 3))):
            g = np.random.default_rng(seed); u0 = g.standard_normal(rig.nf)*np.where(rig.det[rig.nofr], .3, 1.)
            rig.blk = False; u0, _, _ = rig.step(u0, X0, (0, 0), .02, one_, 0*one_, one_, 0*one_); u0 *= (rig.nc/(u0@(G@u0)))**.5
            for m in forms:
                rig.blk = m[:3] in ('blk', 'flx'); rig.flx = m[:3] == 'flx'
                kd, rate = FORMS[m]; u = u0.copy(); old = None; E = []; g1 = []; Av = sp.csr_matrix((rig.dA, rig.ix, rig.ip), (rig.N, rig.N))[:rig.nf, :rig.nf]
                for i in range(1, int(2.5*n)+1):
                    X = (X0[0]+i/n, X0[1]); th = rig.strength(X, Rp, Wd, kd)
                    if old is None:                  # start inside the first space
                        old = th; u, _, _ = rig.step(u, X, (0, 0), 1./n, *th, *th, 0.); E.append(u@(G@u))
                    w = u
                    if m == 'nodal': u = u*(rig.nodeth(th[0]) > 0)
                    v, _, res = rig.step(u, X, (0, 0), 1./n, *th, *old, rate, coef=(m == 'coef')); old = th; u = v; E.append(u@(G@u)); g1.append((E[-1]-E[-2]+(u-w)@(G@(u-w))+2/n*(u@(Av@u)))/E[-2])
                E = np.array(E); r = np.diff(E)/E[:-1]
                put(dict(form=m, n=n, seed=seed, rises=int((r > 1e-12).sum()), steps=len(r), worst=float(r.max()), left=float(E[-1]/E[0]), gains=int((np.array(g1) > 1e-12).sum()), gain=float(max(g1)), loss=float(-sum(g1)), res=float(res)))
