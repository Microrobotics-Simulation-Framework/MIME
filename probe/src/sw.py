"""sweeps of the bracket model; one group an arm; rows to out/<group>.jsonl"""
import sys, json, os, numpy as np, brk
grp = sys.argv[1]; os.makedirs('out', exist_ok=True); fo = open('out/%s.jsonl' % grp, 'w')
REF = {}
def ref(geo, nr=None, thin=True):
    """fine bracket of the same problem: [Lr, Ur]; and the lubrication value"""
    key = (geo.g0, geo.eps, geo.m, geo.ph, geo.kind)
    if key not in REF:
        if thin:
            nr = nr or 32 * geo.m
            a = brk.bracket(geo, nr, sides='U', wform='cube'); b = brk.bracket(geo, 2 * nr, sides='L')
        else:
            nr = nr or 32 * geo.m
            a = brk.bracket(geo, nr, sides='U', wform='cube'); b = brk.bracket(geo, nr, sides='L')
        REF[key] = (b['Lc'], a['Uc'], brk.lubrication(geo))
    return REF[key]
def put(geo, r, thin=True, nr=None, **kw):
    Lr, Ur, lub = ref(geo, nr, thin); r = {k: v for k, v in r.items() if not k.startswith('_')}
    r.update(g0=geo.g0, eps=geo.eps, m=geo.m, ph=geo.ph, kind=geo.kind, Lr=Lr, Ur=Ur, lub=lub, grp=grp, **kw)
    fo.write(json.dumps(r) + '\n'); fo.flush()
LW = [(8, 1), (4, 1), (2, 1), (1, 1), (1, 2), (1, 4)]
if grp.startswith('thin'):      # thin1: slope 0.008, thin2: 1e-4
    r0 = 0.008 if grp == 'thin1' else 1e-4
    for eps in (0.15, 0.3, 0.6):
        for (n, m) in LW:
            for ph in (0.0, 1.0, 2.1):
                geo = brk.Geo(r0 / m, eps, m, ph)
                for wf in ('harm', 'cube', 'prod'):
                    put(geo, brk.bracket(geo, n, wform=wf, sides='ULA' if wf == 'harm' else 'U'), wform=wf)
if grp == 'cn':
    for (n, m) in ((8, 1), (4, 1), (1, 1)):
        geo = brk.Geo(0.008 / m, 0.3, m, 1.0)
        for wf in ('harm', 'cube'):
            for cn, cv in ((1, 0), (2, 0), (0.5, 0), (4, 0), (1, 0.5)):
                put(geo, brk.bracket(geo, n, wform=wf, cn=cn, cvar=cv, sides='U'), wform=wf, cn=cn, cvar=cv)
            put(geo, brk.bracket(geo, n, wform=wf, blend='quintic', sides='U'), wform=wf, cn=1, cvar=0, blend='quintic')
if grp == 'shift':
    for g0, n in ((0.008, 8), (0.04, 8), (0.3, 8)):          # cell / gap 15.6, 3.1, 0.42
        geo = brk.Geo(g0, 0.3, 1, 1.0); hy = 1.0 / n
        for d in (0, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, -1e-6, 1e-3, -1e-3, -0.1, -0.3, -0.5, -0.7, -0.9):
            put(geo, brk.bracket(geo, n, y0=d * hy, wform='cube'), thin=g0 < 0.1, wform='cube', d=d, what='wall')
        for d in (1e-9, -1e-9, 1e-6, 1e-3):                      # a lattice line just under (d > 0) or over the lid's highest point
            y0 = geo.gmax - d * hy - np.ceil(geo.gmax / hy) * hy
            put(geo, brk.bracket(geo, n, y0=y0, wform='cube'), thin=g0 < 0.1, wform='cube', d=d, what='lidmax')
        gmin = g0 * 0.7
        for d in (1e-9, -1e-9, 1e-6):                            # a lattice line at the lid's lowest point
            y0 = gmin - d * hy - np.ceil(gmin / hy) * hy
            put(geo, brk.bracket(geo, n, y0=y0, wform='cube'), thin=g0 < 0.1, wform='cube', d=d, what='lidmin')
if grp.startswith('thick'):
    r0 = dict(thick1=0.05, thick2=0.2, thick3=0.5, thick4=1.0)[grp]
    for eps in (0.3, 0.6):
        geo = brk.Geo(r0, eps, 1, 1.0)
        for n in (2, 4, 8, 16):
            for wf in ('harm', 'cube'):
                put(geo, brk.bracket(geo, n, wform=wf, sides='ULA' if wf == 'harm' else 'U'), thin=False, nr=32 if r0 < 0.6 else 24, wform=wf)
if grp == 'quad':
    for r0 in (0.008, 0.2):
        for (n, m) in ((8, 1), (2, 1), (1, 1), (1, 2), (1, 4)):
            geo = brk.Geo(r0 / m, 0.3, m, 1.0)
            for (ns, gx, gy) in ((1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 2, 6), (2, 2, 2), (1, 4, 6), (4, 4, 6)):
                put(geo, brk.bracket(geo, n, nsub=ns, ngx=gx, ngy=gy, wform='cube', sides='UL'), thin=r0 < 0.1, wform='cube')
if grp == 'tri':
    for r0 in (0.008, 0.1, 0.3):
        for ph in (0.0, 1.0):
            geo = brk.Geo(r0, 0.5, 1, ph, kind='tri')
            for n in (2, 4, 8, 16):
                for wf in ('harm', 'cube'):
                    put(geo, brk.bracket(geo, n, wform=wf, sides='UL'), thin=r0 < 0.05, wform=wf)
if grp == 'leak':
    for r0 in (0.008, 0.2):
        for n in (4, 8, 16):
            geo = brk.Geo(r0, 0.3, 1, 1.0)
            r = brk.bracket(geo, n, wform='cube', sides='U'); Q = brk.quad(geo, n, 1.0 / n, 0.0, 16, 6, 10)
            for shape in ('gap', 'cos'):
                for dl in (0.0, 1e-3, -1e-3, 1e-2, -1e-2):
                    E, dn = brk.leak_energy(geo, Q, r['_u'], dl, shape, wform='cube')
                    put(geo, dict(n=n, U=r['U'], Uc=r['Uc'], E=E, divnorm=dn), thin=r0 < 0.1, delta=dl, shape=shape)
if grp == 'dual':
    for (n, m) in ((1, 1), (1, 2), (1, 4)):
        for eps in (0.3,):
            geo = brk.Geo(0.008 / m, eps, m, 1.0)
            for k in (1, 2, 4, 8, 16):
                put(geo, brk.bracket(geo, n, sides='L', dual_n=n * k, dual_hy=1.0 / n), dual=k, tall=True)
                put(geo, brk.bracket(geo, n, sides='L', dual_n=n * k), dual=k, tall=False)
if grp == 'unst':
    import brk2
    for r0 in (0.008, 0.2):
        geo = brk.Geo(r0, 0.3, 1, 1.0)
        for sg in (0.1, 1.0, 10.0, 100.0):
            sigma = sg / r0 ** 2
            rf = brk2.bracket(geo, 32, sigma, hy=min(1.0 / 32, r0 / 2))
            for n in (4, 8, 16):
                for hy in (None, r0 / 2):
                    r = brk2.bracket(geo, n, sigma, hy=hy); r.update(g0=r0, sg=sg, hyc=(hy or 1.0 / n) / r0, Lr=rf['Lc'], Ur=rf['Uc'], grp=grp)
                    fo.write(json.dumps(r) + '\n'); fo.flush()
if grp.startswith('exact'):
    import brk3
    brk.DENSE = 7000
    def refs(geo, nr):
        a = brk.bracket(geo, nr, sides='U', wform='cube'); b = brk3.lower_exact(geo, nr, K=16, check=False)
        return dict(Ur=a['Uc'], Lr=b['Lx'])
    if grp == 'exact_s':
        for g0, n in ((0.008, 8), (0.04, 8), (0.3, 8)):
            geo = brk.Geo(g0, 0.3, 1, 1.0); hy = 1.0 / n; rf = refs(geo, 32)
            for d in (0, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, -1e-6, 1e-3, -1e-3, -0.1, -0.3, -0.5, -0.7, -0.9):
                for K in (4, 16):
                    r = brk3.lower_exact(geo, n, y0=d * hy, K=K); r.update(rf, g0=g0, d=d, grp=grp); fo.write(json.dumps(r) + '\n'); fo.flush()
    else:
        r0 = dict(exact_1=0.05, exact_2=0.2, exact_3=0.5, exact_4=1.0)[grp]
        for eps in (0.3, 0.6):
            geo = brk.Geo(r0, eps, 1, 1.0); rf = refs(geo, 32 if r0 < 0.6 else 24)
            for n in (2, 4, 8, 16):
                for K in (4, 16):
                    r = brk3.lower_exact(geo, n, K=K); u = brk.bracket(geo, n, sides='U', wform='cube'); r.update(rf, g0=r0, eps=eps, U=u['U'], Uc=u['Uc'], grp=grp)
                    fo.write(json.dumps(r) + '\n'); fo.flush()
if grp == 'kink':
    import brk3
    brk.DENSE = 7000
    for g0 in (0.2, 0.5):
        geo = brk.Geo(g0, 0.3, 1, 1.0)
        Ur = brk.bracket(geo, 32, sides='U', wform='cube')['Uc']; Lr = brk3.lower_exact(geo, 32, K=16, check=False)['Lx']
        for ck in (0, 1, 4):
            for cv in (0.5, 0.9):
                for n in (4, 8, 16):
                    for wf in ('cube', 'harm'):
                        brk.CK = ck; r = brk.bracket(geo, n, sides='U', wform=wf, cvar=cv); brk.CK = 0
                        r = {k: v for k, v in r.items() if not k.startswith('_')}; r.update(g0=g0, ck=ck, cvar=cv, wform=wf, Ur=Ur, Lr=Lr, grp=grp)
                        fo.write(json.dumps(r) + '\n'); fo.flush()
