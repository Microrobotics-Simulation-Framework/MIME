"""python arms.py OUT.json MODE key=value ...   (lengths over the disc radius, stresses over Young's modulus)"""
import numpy as np, json, sys, time
import two, spec, lawg, sub
S, P0, PM = 1.766e-4, 4.727 / 210, .8 / 210                          # layer: two fitted numbers and the end of the measured range
EPS = 3.74e-8                                                       # density R^2 / (step^2 Young's modulus) for steel, 1 mm, 1 ms
ES = 1 / (2 * (1 - .3 ** 2))
KIND = dict(dd=('disc', 'disc', .5), df=('disc', 'flat', 1.), cf=('corner', 'flat', 0.))
def width(kind, F, s=None):
    """formula for the patch half-width (from the second moment): line contact and layer in quadrature"""
    s = s or S; R = KIND[kind][2]; return np.sqrt(4 * F * R / (np.pi * ES) + 4 * R * s) if R else np.sqrt(8 * s * s + (1.0 * F / ES) ** 2)
def meshes(kind, h, half, **k): h = min(h, .35); a, b, _ = KIND[kind]; return two.Body(a, h, half, 1, **k), two.Body(b, h, half, -1, shift=.5, **k)
def pair(m, kind, F, eps=EPS, s=None, p0=P0, dt=np.float64, shape='true', frames='pair', E0=None):
    s = s or S; W = width(kind, F, s); R = KIND[kind][2]; xm = min(2.2 * W + (np.sqrt(2 * R * 30 * s) if R else 40 * s), .7); E0 = E0 or (1 / EPS if eps == 0 else 1 / eps)
    p = two.Pair(m[0], m[1], s, p0 * E0, np.inf if eps == 0 else E0, xm, shape=shape, frames=frames, width=.25 * width(kind, 0., s)); p.cast(dt); p.E0 = E0; return p
def rest(p, F, Fc=(0., 0.), steps=3, st=None, **k):
    st = st or p.start(4 * p.s, p.dt); its = []
    for j in range(steps): st, it, rows = p.step(st, p.load(F * p.E0, Fc), **k); its.append(it)
    o = p.out(st); o['its'] = its; o['load'] /= p.E0; o['peak'] /= p.E0; o['pc'] /= p.E0; o['tau'] /= p.E0; return st, o
def fm():
    """load at which the reference's peak pressure is the end of the measured range"""
    a, b = 2e-5, 3e-4
    for _ in range(14): c = np.sqrt(a * b); r = spec.stats(spec.solve(c, S, P0, N=2 ** 12, xm=.1), S); a, b = (a, c) if r['peak'] > PM else (c, b)
    return c
FMK = dict(dd=1.0644e-4, df=1.6448e-4, cf=1.2597e-6)                                # load at which the peak pressure reaches the end of the measured range, by kind
if __name__ == '__main__':
    out, mode = sys.argv[1:3]; o = dict(q.split('=') for q in sys.argv[3:]); L = lambda k, d: [float(v) for v in o.get(k, d).split(',')]; res = []; S *= float(o.get('sfac', 1)); kind = o.get('kind', 'dd'); FM = FMK[kind] * float(o.get('ffac', 1)); t0 = time.time()
    def put(**r): r['secs'] = time.time() - t0; res.append(r); json.dump(res, open(out, 'w'), default=float); print({k: (float('%.6g' % v) if isinstance(v, float) else v) for k, v in r.items() if k not in ('rel', 'pair')}, flush=True)
    if mode == 'ref':
        for q in L('F', '1'):
            F = q * FM; W = width('dd', F); m = 60
            for N in (2 ** 12, 2 ** 13, 2 ** 14): 
                xm = min(2.2 * W + .1, .7)
                if xm / (2 * np.pi / N) > 2200: continue
                r = spec.solve(F, S, P0, N=N, xm=xm); put(mode=mode, q=q, N=N, its=r['its'], **spec.stats(r, S))
    if mode == 'cells':
        for q in L('F', '1'):
            F = q * FM; W = width(kind, F)
            for n in L('n', '20'):
                m = meshes(kind, 2 * W / n, 1.3 * W, **(dict(grow=.15 * 20 / n, Hmax=max(.03, .12 * 20 / n)) if n > 20 else {}))
                for sh in o.get('shape', 'true').split(','):
                    for eps in L('eps', str(EPS)):
                        p = pair(m, kind, F, eps=eps, shape=sh); st, r = rest(p, F); fx = m[0].X[m[0].face(.5), 0]; put(mode=mode, kind=kind, q=q, n=n, n_eff=2 * W / np.diff(fx)[np.argmin(abs(fx[1:] + fx[:-1]))], shape=sh, eps=eps, nodes=m[0].n + m[1].n, W=W, **r)
    if mode == 'fm':                                                    # the same load for the other pairs, from the mesh code itself
        a, b = [v for v in L('F', '1e-7,1e-3')]
        for _ in range(16):
            F = np.sqrt(a * b); W = width(kind, F); p = pair(meshes(kind, 2 * W / 40, 1.3 * W), kind, F); st, r = rest(p, F); put(mode=mode, kind=kind, F=F, **r); a, b = (a, F) if r['peak'] > PM else (F, b)
    if mode == 'f32':
        n = L('n', '20')[0]
        for q in L('F', '1'):
            F = q * FM; W = width(kind, F); m = meshes(kind, 2 * W / n, 1.3 * W)
            for eps in L('eps', str(EPS)):
                for E0 in (L('E0', str(1 / EPS)) if eps == 0 else [1 / eps]):
                    ref = None
                    for fr, dt in (('pair', np.float64), ('own', np.float64), ('pair', np.float32), ('own', np.float32)):
                        try:
                            p = pair(m, kind, F, eps=eps, dt=dt, frames=fr, E0=E0); st, r = rest(p, F, Fc=(.3, .1)); z = st['y'][:p.nz].astype(float); zn = np.abs(z).max() if p.nz else 1.; g = p.h + st['g00'] + p.A @ st['y'].astype(float); w = p.w * lawg.pressure(g / p.s); kc = float((p.w * p.p0 / p.s * lawg.pressure(g / p.s) * (1 + lawg.pressure(g / p.s))).sum())
                            c = dict(rel=np.array(r['rel']), pair=np.array(r['pair']), z=z, r=r)
                            if ref is None: ref = c; e = {}
                            else: e = dict(e_pair=float(np.abs(c['pair'] - ref['pair']).max() / np.abs(ref['pair']).max()), e_rel=float(np.abs(c['rel'] - ref['rel']).max() / abs(ref['r']['approach'])), e_gap=float(np.abs(c['rel'] - ref['rel']).max() / p.s), e_z=float(np.abs(z - ref['z']).max() / np.abs(ref['z']).max()) if p.nz else 0., **{'e_' + k: r[k] / ref['r'][k] - 1 for k in ('load', 'width', 'peak', 'tau')})
                            put(mode=mode, kind=kind, q=q, n=n, eps=eps, E0=E0, frames=fr, dt=dt.__name__, kc=kc, its=r['its'], approach=r['approach'], width=r['width'], peak=r['peak'], load=r['load'], **e)
                        except Exception as ex: put(mode=mode, kind=kind, q=q, n=n, eps=eps, E0=E0, frames=fr, dt=dt.__name__, failed=str(ex)[:80])
    if mode == 'cycle':
        for q in L('F', '100'):
            F1 = q * FM; W = width(kind, F1); n = L('n', '20')[0]; m = meshes(kind, 2 * W / n, 1.3 * W); N = int(L('N', '40')[0])
            for eps in L('eps', str(EPS)):
                for dt in (np.float64, np.float32):
                    p = pair(m, kind, F1, eps=eps, dt=dt); F0 = .01 * FM; st, r = rest(p, F0, steps=6); r['stored'] /= p.E0; r['el'] /= p.E0; a = r; e = r['stored'] + r['el'] + r['kin'] / p.E0; W_ = 0.; up = -np.inf; its = []; tr = []; WA = 0.; loss = 0.
                    for j in range(1, 2 * N + 1):
                        F = F0 * (F1 / F0) ** (1 - abs(1 - j / N)); y0 = st['y'].astype(float); f = p.load(F * p.E0); st, it, _ = p.step(st, f); r = p.out(st); e1 = (r['stored'] + r['el'] + r['kin']) / p.E0; dW = float(f @ (st['y'].astype(float) - y0)) / p.E0; up = max(up, (e1 - e - dW)); loss += dW - (e1 - e); WA = max(WA, e1); W_ += dW; e = e1; its.append(it); tr.append((F / FM, r['approach'], r['width'], r['peak'] / p.E0, e1))
                    put(mode=mode, kind=kind, q=q, n=n, N=N, eps=eps, dt=dt.__name__, rise=up / WA, loss=loss / WA, back=[tr[-1][k] / a[v] - 1 for k, v in ((1, 'approach'), (2, 'width'))], updown=max(abs(tr[j][1] - tr[2 * N - 2 - j][1]) / tr[N - 1][1] for j in range(N - 1)), its=its, trace=tr)
    if mode == 'smooth':
        W = width(kind, FM); m = meshes(kind, 2 * W / 20, 1.5 * W); p = pair(m, kind, 2 * FM); st = None; a = []
        for F in FM * np.exp(np.linspace(-.5, .5, 81)): st, r = rest(p, F, st=st, steps=2); a.append((F / FM, r['approach'], r['width'], r['peak'], r['its']))
        put(mode=mode, kind=kind, trace=a)
    if mode == 'law':
        for q in L('F', '1'):
            F = q * FM; W = width('dd', F); N = 2 ** 13; xm = min(2.2 * W + .1, .7); a = spec.solve(F, S, P0, N=N, xm=xm); put(mode=mode, q=q, law='own', **spec.stats(a, S))
            for nm in ('linear', 'soft', 'hard'):
                r = spec.solve_law(F, S, spec.laws(nm, S, P0, PM), a, N, xm); put(mode=mode, q=q, law=nm, err=r['err'], its=r['its'], **spec.stats(r, S))
            x = np.linspace(-xm, xm, 400001); h = 2 * (1 - np.sqrt(1 - x * x)); dx = x[1] - x[0]                      # the same laws between rigid discs
            for nm in ('own', 'linear', 'soft', 'hard'):
                fl = (lambda g: (P0 * lawg.pressure(g / S), 0)) if nm == 'own' else spec.laws(nm, S, P0, PM); a, b = -40 * S, (1e-9 * S if nm == 'own' else 60 * S)          # approach; gap = h - approach
                if nm == 'own': a, b = -40 * S, -1e-9 * S
                for _ in range(100): c = .5 * (a + b); F1 = fl(h - c)[0].sum() * dx; a, b = (c, b) if F1 < F else (a, c)
                p = fl(h - a)[0]; put(mode=mode, q=q, law='rigid ' + nm, load=p.sum() * dx, approach=a, width=2 * np.sqrt((p * x * x).sum() / p.sum()), peak=p.max(), gc=-a / S)
    if mode == 'mark':
        for q in L('F', '1'):
            F = q * FM; W = width(kind, F); m = meshes(kind, 2 * width(kind, 0.) / 40, 1.3 * W); R = pair(m, kind, F, eps=0.); T = pair(m, kind, F); sr, rr = rest(R, F); se, re = rest(T, F); a, b = R.spread(sr, T); c, d = R.spread(sr, T, sub.compliance(T)); put(mode=mode, kind=kind, q=q, mark=a, give=b, mark_sub=c, give_sub=d, peak_r=rr['peak'], peak_e=re['peak'], width_r=rr['width'], width_e=re['width'], app_r=rr['approach'], app_e=re['approach'], pc_r=rr['pc'], pc_e=re['pc'])
    if mode == 'count':
        for mu in L('mu', '1.3e-4'):
         for n in L('n', '20'):
            for q in L('F', '1'):
                F = q * FM; W = width(kind, F); m = meshes(kind, 2 * W / n, 1.3 * W)
                for eps in L('eps', str(EPS)):
                    p = pair(m, kind, F, eps=eps); st, r = rest(p, F); p.set_film(st, mu); c = {k: p.count(st, **a) for k, a in dict(solid=dict(layer=False), solid_layer=dict(), all=dict(film=True), nolayer=dict(layer_on=False)).items()}; p.Fh = None; c['dry_solid'] = p.count(st, layer=False); put(mode=mode, kind=kind, q=q, n=n, eps=eps, mu=mu, its=r['its'], gc=r['gmin'], **c)
    if mode == 'film':
        mu = L('mu', '1.3e-4')[0]; g0 = L('g0', '10')[0]; N = int(L('N', '200')[0])
        for q in L('F', '1'):
            F = q * FM; W = width(kind, F); m = meshes(kind, 2 * W / L('n', '20')[0], 1.3 * W)
            for eps in L('eps', str(EPS) + ',0'):
                p = pair(m, kind, F, eps=eps); fin = rest(p, F)[1]; st = p.start(g0 * p.s); T = 0.; tr = []; up = -1.; e = p.out(st); e = e['stored']; WA = 0.; its = []
                for j in range(N):
                    p.set_film(st, mu); y0 = st['y']; f = p.load(F * p.E0); st, it, _ = p.step(st, f); r = p.out(st); e1 = r['stored'] + r['el'] + r['kin']; dW = float(f @ (st['y'] - y0)); WA += abs(dW); up = max(up, (e1 - e - dW)); e = e1; its.append(it)
                    if j < 20 or j % 10 == 9: tr.append((j + 1, r['approach'], r['load'] / p.E0 / F, r['gmin'], r['width']))
                put(mode=mode, kind=kind, q=q, eps=eps, mu=mu, rise=up / WA, app_end=r['approach'], app_rest=fin['approach'], share=r['load'] / p.E0 / F, its=[its[0], max(its), its[-1]], trace=tr)
    if mode == 'sub':
        for q in L('F', '1'):
            F = q * FM; W = width(kind, F)
            for n in L('n', '20'):
                m = meshes(kind, 2 * W / n, 1.3 * W); p = pair(m, kind, F); r = sub.rest(p, p.load(F * p.E0), sub.compliance(p), 4 * p.s)
                for k in ('load', 'peak'): r[k] /= p.E0
                put(mode=mode, kind=kind, q=q, n=n, nodes=m[0].n + m[1].n, nq=p.nq, **r)
    if mode == 'ripple':
        for q in L('F', '1'):
            F = q * FM; W = width('dd', F); xm = min(2.2 * W + .1, .7); rf = spec.stats(spec.solve(F, S, P0, N=2 ** 13 if S > 1e-4 else 2 ** 14, xm=xm if S > 1e-4 else min(xm, .35)), S); put(mode='rref', q=q, S=S, **rf)
            for n in L('n', '1,2,4,8'):
                for j in range(8):
                    a = j / 8; h = min(2 * W / n, .35); m = two.Body('disc', h, 1.3 * W, 1, shift=a), two.Body('disc', h, 1.3 * W, -1, shift=(.5 + .618 * a) % 1); p = pair(m, 'dd', F)
                    try: r1 = rest(p, F)[1]
                    except Exception as e: r1 = dict(approach=np.nan, width=np.nan, peak=np.nan, its=[-1])
                    r2 = sub.rest(p, p.load(F * p.E0), sub.compliance(p), 4 * p.s); r2['peak'] /= p.E0; put(mode=mode, q=q, S=S, n=n, a=a, plain=[r1[k] for k in ('approach', 'width', 'peak')] + [r1['its'][0]], sub=[r2[k] for k in ('approach', 'width', 'peak')] + [r2['its'][0]])
