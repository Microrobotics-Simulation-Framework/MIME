"""python go.py out.jsonl refdir "form case h shift [degree]" / .."""
import sys, json, time, os, traceback, numpy as np, cases, own
F = {'P': own.PF, 'Z': own.ZF}
def one(f, name, h, sh=0., p=6, cutit=True, bad=1., lay=False):
    c = cases.case(name); c.update({q: c[q]*bad for q in ('G', 'lam', 'k', 'P') if q in c}); off = (.13+sh, .27+.61*sh); K = F[f]; info = {}
    if c['kind'] == 'soft':
        b = own.Body(c['V'], c['G'], c['lam'], c['kb'], cases.pull, p, pot=f == 'Z', q=max(p, 6)); s = K(cases.scene(V=c['V']), h, off, body=b).solve(); out = b.tell(s.outline())
    elif c['kind'] == 'por':
        V = c['V']; k = lambda X: cases.kpump(X)+c['k']*own.inside(V, X); g = lambda X: cases.pump(X)*(cases.kpump(X)/np.maximum(k(X), 1e-300)); s = K(cases.scene(), h, off, cut=V if cutit else None, **(dict(lay=c['k']**-.5) if lay else {})).solve(k=k, g=g); X = own.fan(V, 10); u = s.at(X[:, :2]+1e-9*(V.mean(0)-X[:, :2])); out = (c['k']*(X[:, 2]@u)).tolist()
    else:
        s = K(cases.scene(cases.slot(c['w'], c['t'])), h, off); m = cases.carreau(c['n']); mu = None; last = None; P = np.array([c['P'], 0.])
        for it in range(80):
            s.solve(mu=mu, P=P, last=False); d = 1 if last is None else float(np.linalg.norm(s.r2-last)/np.linalg.norm(s.r2)); last = s.r2
            if d < 1e-6: break
            mu = m(s.r2)
        s.solve(mu=mu, P=P)
        info = dict(passes=it, last=d); out = [float(s.Q[0])]; info['ends'] = s.Q.tolist()
    return c, s, out, info
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for l in ' '.join(sys.argv[3:]).split('/'):
        a = l.split(); t = time.time(); sh = float(a[3]) if len(a) > 3 else 0.; p = int(a[4]) if len(a) > 4 else 6; r = dict(form=a[0], case=a[1], h=float(a[2]), shift=sh, p=p)
        try:
            c, s, out, info = one(a[0], a[1], r['h'], sh, p, not (len(a) > 5 and a[5] == 'nocut'), 1.1 if len(a) > 5 and a[5] == 'bad' else 1., len(a) > 5 and a[5] == 'layer'); r.update(out=out, J=float(s.J), n=int(s.nun), stored=s.held, factor=float(s.fac), setup=s.work, points=int(s.np), res=float(s.res), warn=bool(s.warn), marks={k: float(v) for k, v in s.marks.items()}, way=a[5] if len(a) > 5 else '', **info); A, B = cases.probes(c)
            va, vb = s.at(A), s.at(B); z = sys.argv[2]+a[1]+'.npz'
            if os.path.exists(z): R = np.load(z); rms = lambda v: float(np.sqrt(np.nanmean(v**2))); m = np.isfinite(R['A']).all(1); r.update(vel=rms((va-R['A'])[m])/rms(R['A'][m]), top=float(np.nanmax(np.hypot(*(va-R['A'])[m].T))/np.nanmax(np.hypot(*R['A'][m].T))), gap=rms(vb-R['B'])/rms(R['B']), eout=(np.abs(np.array(out)-R['out'])/np.abs(R['out'][:3]).max()).tolist(), dJ=float((s.J-R['J'])/abs(R['J'])), self=[float(R['self_vel']), float(R['self_gap']), float(R['self_out'].max())])
        except Exception: r['bad'] = traceback.format_exc()[-900:]
        r['sec'] = round(time.time()-t); print(json.dumps(r), flush=True); fo.write(json.dumps(r)+'\n'); fo.flush()
