"""python run.py OUT.json MODE key=value ...   second-code arms for two equal discs on the closing-gap law"""
import numpy as np, json, sys, time
import fe
import scipy.sparse.linalg as spl
REF = {.01: (-0.0010918039907563324, 0.018818501810592667, 4.5108019475663137e-05), .1: (-0.0006400341094640477, 0.01905359049555381, 0.00044374456931490505), 1.: (0.0002099787182783677, 0.021366815222817002, 0.003809694476375403),
       3.: (0.0013436687031861884, 0.026070603298020675, 0.008827777300933303), 10.: (0.004540628262640115, 0.03879176936911723, 0.01839724746215616), 30.: (0.01210415303787793, 0.06262478728546161, 0.03302257910708727), 100.: (0.0334067582341372, 0.11138240775408083, 0.061063937841212224)}
if __name__ == '__main__':
    out, mode = sys.argv[1:3]; o = dict(a.split('=') for a in sys.argv[3:]); L = lambda k, d: [float(v) for v in o.get(k, d).split(',')]; res = []; t0 = time.time(); sf = float(o.get('sfac', 1)); s = fe.S * sf
    def put(**r): r['secs'] = time.time() - t0; res.append(r); json.dump(res, open(out, 'w'), default=float); print({k: (float('%.5g' % v) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    if mode == 'hp':
        for q in L('q', '1'):
            for m in (500, 1000, 2000): put(mode=mode, q=q, m=m, sfac=sf, **fe.halfplane(q * fe.F1, s=s, m=m))
    if mode == 'cells':
        for q in L('q', '1'):
            for n in L('n', '8'):
                for off in L('off', '0'):
                    d = fe.Disc(q * fe.F1, n, off=off, s_=s, hc=min(2 * fe.wform(q * fe.F1, s) / n, .35))
                    for var in o.get('var', 'plain,term').split(','):
                        d.C = None
                        if var != 'plain': d.comp(var)
                        if var == 'term': ev = np.linalg.eigvalsh(d.C); ex = dict(eigmin=ev[0], eigmax=ev[-1])
                        else: ex = {}
                        u, F, it, ok = d.rest(); put(mode=mode, q=q, n=n, off=off, var=var, sfac=sf, its=it, ok=ok, **d.out(u, F), **ex)
    if mode == 'corner':
        F1c = 1.2597e-6
        for q in L('q', '10'):
            for n in L('n', '8'):
                d = fe.Corner(q * F1c, n, s_=s)
                for var in o.get('var', 'plain,term').split(','):
                    d.comp(var); u, F, it, ok = d.rest(); put(mode=mode, q=q, n=n, var=var, sfac=sf, its=it, ok=ok, **d.out(u, F))
    if mode == 'half':
        prof = o.get('prof', 'disc')
        for q in L('q', '10'):
            for a in L('a', '0'):
                for n in L('n', '8'):
                    for off in L('off', '0'):
                        W = fe.wform(q * fe.F1, s); d = fe.Half(q * fe.F1, n, off=off, prof=prof, a=a * W, kap=float(o.get('kap', 0)), s_=s, hc=min(2 * W / n, .35))
                        for var in o.get('var', 'plain,term').split(','):
                            d.comp(var); u, F, it, ok = d.rest(); put(mode=mode, prof=prof, a=a, q=q, n=n, off=off, var=var, sfac=sf, its=it, ok=ok, **d.out(u, F))
    if mode == 'frozen':
        # the pressure of a fine run, frozen, put on coarser meshes: is the pair's local give (centre against the load-weighted mean) too large (double count) or too small?
        for q in L('q', '10'):
            fn = fe.Disc(q * fe.F1, float(o.get('nfine', 40)), s_=s); u, F, it, ok = fn.rest(); pf = F / fn.w
            def shape(d, C):
                Fc = np.interp(d.x, fn.x, pf) * d.w; Fc *= (q * fe.F1) / Fc.sum(); u = np.zeros(2 * len(d.X)); u[d.free] = __import__('scipy.sparse.linalg').sparse.linalg.spsolve(d.K[d.free][:, d.free].tocsc(), (d.f + d.B.T @ Fc)[d.free]); e = 2 * (d.B @ u) + (C @ Fc if C is not None else 0.)
                e = e - (Fc @ e) / Fc.sum(); return e, Fc
            e0, F0 = shape(fn, None); E0 = F0 @ e0 ** 2
            for n in L('n', '8'):
                for off in L('off', '0'):
                    d = fe.Disc(q * fe.F1, n, off=off, s_=s)
                    for var in ('plain', 'term', 'all'):
                        C = None if var == 'plain' else d.comp(var); e, Fc = shape(d, C); er = np.interp(d.x, fn.x, e0); er -= (Fc @ er) / Fc.sum(); put(mode=mode, q=q, n=n, off=off, var=var, sfac=sf, ratio=(Fc @ (e * er)) / (Fc @ er ** 2), err=np.sqrt((Fc @ (e - er) ** 2) / (Fc @ er ** 2)), n_eff=d.n_eff)
    if mode == 'dyn':
        # implicit (backward) steps from apart and closing, dead load, first touch inside a step; energy ledger and Newton counts
        q = float(o.get('q', 100))
        for n in L('n', '8'):
            for var in o.get('var', 'plain').split(','):
                d = fe.Disc(q * fe.F1, n, s_=s); d.C = None
                if var != 'plain': d.comp(var)
                for dtf in L('dt', '1'):
                    for g0 in L('g0', '4'):
                        for cap in [int(c) for c in L('cap', '0')]:
                            M2 = np.repeat(d.m, 2) * fe.RHO / dtf ** 2; Kd = (d.K + __import__('scipy.sparse').sparse.diags(M2)).tocsr(); u, Fc = d.start(g0); v = np.zeros_like(u); v[1::2] = -(g0 * s / 2) / float(o.get('touch', 1.5))     # per step; first touch after 'touch' steps
                            en = lambda u, v, Fc: sum(d.energy(u, v / dtf, Fc).values()); E = [en(u, v, Fc)]; its = []; oks = []
                            for j in range(int(o.get('steps', 12))):
                                if cap < 0: Fc = d.w * d.p0 * fe.law(d.gap(u, Fc) / s)[0]; un = u.copy(); un[d.free] = spl.spsolve(Kd[d.free][:, d.free].tocsc(), (d.f + M2 * (u + v) + d.B.T @ Fc)[d.free]); it, ok = 1, False      # control: contact force of the old gap
                                else: un, Fc, it, ok = d.newton(u, Fc, d.f + M2 * (u + v), Kd=Kd, cap=cap or None)
                                v = un - u; u = un; E.append(en(u, v, Fc)); its.append(it); oks.append(ok)
                            E = np.array(E); sc = max(abs(E).max(), E.max() - E.min()); put(mode=mode, q=q, n=n, var=var, dt=dtf, g0=g0, cap=cap, its=its, ok=all(oks), up=float(np.diff(E).max() / sc), drop=float((E[0] - E[-1]) / sc), E0=E[0], Eend=E[-1], **d.out(u, Fc))
