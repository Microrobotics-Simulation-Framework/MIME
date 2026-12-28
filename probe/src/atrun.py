"""python atrun.py FORM h offx offy out.jsonl scene ..  : form beside my own truth. Also: my own energy of the form's flow (does the reported work equal the energy of the flow it shows?), and jumps of that flow"""
import sys, json, time, traceback, importlib, numpy as np, mscene as ms, atfem as af, atscene
def energy(sc, f, flow):      # step .003 of a triangle: .02 (first launch) reached over the outline and spoilt the energy at high contrast
    """work and energy of the shown flow by differences on the points of the fitted mesh; volume change inside"""
    X = f.xq.reshape(-1, 2); e = (.003*np.sqrt(f.A)[:, None]*np.ones(f.w.shape[1])).ravel(); M = [sc['fluid']]+[b['mat'] for b in sc['bodies']]; mu = np.array([m['mu'] or 0. for m in M])[f.tag]; lam = np.array([m['lam'] or 0. for m in M])[f.tag]; k = np.array([m['k'] for m in M])[f.tag]; w = f.w; m = len(sc['loads']); E = 0; F = np.zeros((m, m)); dv = []
    g = lambda d: np.concatenate([flow(X[i:i+40000]+d*e[i:i+40000, None]) for i in range(0, len(X), 40000)], 1)[:m]
    dx = (g(np.array([1., 0]))-g(np.array([-1., 0])))/(2*e)[None, :, None]; dy = (g(np.array([0, 1.]))-g(np.array([0, -1.])))/(2*e)[None, :, None]; v = g(np.zeros(2)); W = lambda a: (a[:, None]*w).ravel()
    D = [dx[..., 0], dy[..., 1], (dx[..., 1]+dy[..., 0])/np.sqrt(2)]; E = sum(2*np.einsum('in,jn,n->ij', a, a, W(mu)) for a in D); d = D[0]+D[1]; E += np.einsum('in,jn,n->ij', d, d, W(lam))+np.einsum('ind,jnd,n->ij', v, v, W(k)); hard = np.array([1. if q['lam'] is None else 0. for q in M])[f.tag]
    for i, l in enumerate(sc['loads']): j = np.repeat(f.tag == l['body']+1, w.shape[1]); q = np.array(l['f0'])+(X[j]-np.array(l['c']))@np.array(l['A']).T; F[i] = np.einsum('jnd,nd,n->j', v[:, j], q, w.ravel()[j])
    dens = sum(2*a*a for a in D); return E, F, np.sqrt(np.einsum('in,n->i', d*d, W(hard))/np.maximum(np.einsum('in,n->i', dens, W(hard)), 1e-300))
def jumps(sc, flow, N=6000):
    """rings round each body, inside and outside: largest jump of the flow over 1e-9 .. as a share of the largest speed"""
    o = []; m = len(sc['loads'])
    for b in sc['bodies']:
        P = np.array(b['poly']); c = P.mean(0); s = np.linspace(0, 1, N, endpoint=False); l = np.hypot(*(np.roll(P, -1, 0)-P).T); a = np.r_[0, np.cumsum(l)]/l.sum(); Q = np.concatenate([P, P[:1]]); Y = np.stack([np.interp(s, a, Q[:, i]) for i in (0, 1)], 1); w = ms.width(P)
        t = np.roll(Y, -1, 0)-np.roll(Y, 1, 0); t /= np.hypot(*t.T)[:, None]; n = np.stack([t[:, 1], -t[:, 0]], 1)
        for r in (-.2*w, .02, .1, .3):
            Z = Y+r*n; fl = lambda X: flow(X)[:m]; V = fl(Z); top = np.sqrt((V**2).sum(2)).max(1); lo, hi = Z, np.roll(Z, -1, 0); R = np.array(sc['room']); ok = ms.inpoly(Z, R) & ms.inpoly(hi, R) & (ms.segd(Z, R) > 1e-3) & (ms.segd(hi, R) > 1e-3); own = ms.inpoly(Z, P)
            for bb in sc['bodies']: q = np.array(bb['poly']); ok &= ms.inpoly(Z, q) == ms.inpoly(hi, q)
            ok &= own == (r < 0); d = np.sqrt(((np.roll(V, -1, 1)-V)**2).sum(2)); d = (d/top[:, None]).max(0)*ok; i = np.argsort(-d)[:40]; a_, b_ = lo[i].copy(), hi[i].copy()
            for _ in range(24):                                          # halve towards the larger half
                c_ = (a_+b_)/2; A, C, B = fl(a_), fl(c_), fl(b_); x = (np.sqrt(((A-C)**2).sum(2))/top[:, None]).max(0) > (np.sqrt(((B-C)**2).sum(2))/top[:, None]).max(0); b_ = np.where(x[:, None], c_, b_); a_ = np.where(x[:, None], a_, c_)
            z = (np.sqrt(((fl(a_)-fl(b_))**2).sum(2))/top[:, None]).max(0); k = z.argmax(); o.append([round(r, 4), float('%.3g' % z[k]), a_[k].round(5).tolist(), int((z > 1e-6).sum())])
    return o
def main():
    form = importlib.import_module(sys.argv[1]); h = float(sys.argv[2]); off = (float(sys.argv[3]), float(sys.argv[4])); out = open(sys.argv[5], 'a'); r_ = lambda a, k=5: [float('%.*g' % (k, x)) for x in np.ravel(a)]
    for n in sys.argv[6:]:
        full = not n.startswith('~'); n, *q = n.lstrip('~').split('@'); base = locals().get('base') or dict(form.OPT); form.OPT.update(base); form.OPT.update({k: float(v) if '.' in v else int(v) for k, v in (x.split('=') for x in q)}); sc, fine = atscene.get(n); d = dict(scene='@'.join([n]+q), h=h, off=off); t = time.time()
        try:
            o = form.solve(sc, h=h, off=off); d['sec'] = round(time.time()-t, 1); d['N'] = o.info.get('unknowns'); d['warn'] = bool(o.warn); d['P'] = r_(np.diag(o.P), 9)
            if 'step' in n: V = o.flow(ms.points(sc)[0]); d['speed'] = r_(np.sqrt((V**2).mean((1, 2))), 9)
            f = af.Fem(sc, .7 if full else 1., fine, corner=.005).solve(); T = np.diag(f.Pm); d['T'] = r_(T, 9); d['err%'] = r_(100*(np.diag(o.P)/T-1), 3); d['tri'] = len(f.T)
            if full:
                E, F, dv = energy(sc, f, o.flow); d['mywork%'] = r_(100*(np.diag(F)/np.diag(o.P)-1), 3); d['myenergy%'] = r_(100*(np.diag(E)/np.diag(o.P)-1), 3); d['div'] = r_(dv, 2); d['bound%'] = r_(100*(np.diag(F)**2/np.diag(E)/T-1), 3); d['jump'] = jumps(sc, o.flow)
                X, Y = ms.points(sc); m = len(sc['loads'])
                for k, Z in (('flow%', X), ('near%', Y)): A, B = o.flow(Z)[:m], f.flow(Z); d[k] = r_(100*np.sqrt(((A-B)**2).sum((1, 2))/(B**2).sum((1, 2))), 3)
                sq = [i for i, b in enumerate(sc['bodies']) if b['mat']['lam'] is not None and b['mat']['mu'] is not None]
                for i in sq: P = np.array(sc['bodies'][i]['poly']); a, b = ms.divergence(lambda X: o.flow(X)[:m], P), ms.divergence(f.flow, P); q = np.sqrt((b**2).mean(1)); d['squeeze%'] = r_(100*np.sqrt(((a-b)**2).mean(1))/np.maximum(q, .1*q.max()), 3)
        except NotImplementedError as e: d['cannot'] = str(e)
        except Exception: d['crash'] = traceback.format_exc()[-500:]
        d['all'] = round(time.time()-t, 1); print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
if __name__ == '__main__': main()
