"""own.py out.jsonl load spec ...: the builder's own checks. spec: kind,key=val,...  truth: sparse LU of the saddle with the dependent rows dropped, refined with long-double residuals.
E over truth along the run, and over the span of all errors met (least and largest eigenvalue of a small pencil)."""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from bound import Bound, XM, LD
import cases
def truth(S, it=8):
    lu = spl.splu(sp.bmat([[S.K, S.Bk.T], [S.Bk, None]]).tocsc()); n = S.n; Bk = XM(S.Bk); b = np.vstack([-S.f.astype(LD), S.c[S.keep].astype(LD)]); z = np.zeros_like(b); best = None
    res = lambda z: b - np.vstack([S.RTX @ (S.RX @ z[:n]) + S.BTX @ z[n:], Bk @ z[:n]])
    for k in range(it): z = z + lu.solve(np.asarray(res(z), float)).astype(LD)
    x = z[:n]; return x, float(np.abs(res(z)).max() / np.abs(b).max()), float(np.abs((S.BX @ x - S.c)[S.dropped]).max() / np.abs(x).max()) if len(S.dropped) else 0.
en = lambda S, d: np.sqrt(((S.RX @ d) ** 2).sum(0))
def pencil(S, B, errs):
    """E^2 = |Q t(e)|^2 + |v|^2 is a form of the error: its least and largest value against |e|_K^2 over the span; errs: list of (n, m)"""
    D = np.hstack([np.asarray(e / np.maximum(en(S, e), LD(1e-4000)), float) for e in errs]); W = np.asarray(S.RX @ D, float); r, t, p = B.loads(S.RTX @ (S.RX @ D)); d = S.BX @ D; v, _ = B.lift(d); V = np.vstack([B.Q @ t, np.asarray(S.RX @ v, float)])
    U, s, Vt = np.linalg.svd(W, full_matrices=False); k = int((s > 1e-7 * s[0]).sum()); T = V @ (Vt[:k].T / s[:k]); w = np.linalg.svd(T, compute_uv=False); return float(w[-1]), float(w[0]), k
def spec(a):
    k, *z = a.split(','); kw = {}
    for q in z: i, v = q.split('='); kw[i] = v if i in ('which', 'where', 'body', 'loop') or (i == 'pose' and ':' not in v) else tuple(float(u) for u in v.split(':')) if i == 'pose' else int(v) if i == 'levels' else float(v)
    return k, kw
def one(out, load, a, tol=1e-8, after=0, kmax=3000):
    t0 = time.time(); k, kw = spec(a); C = cases.build(k, **kw); S = C.S; B = Bound(S); C.set_load(load, bound=B); xs, tr, dr = truth(S); xs_ = np.asarray(en(S, xs), float); errs, rat, rel, ld, relK = [], [], [], [], []
    def see(j, x, r):
        e = en(S, x - xs)
        if len(errs) < 60 or j % 10 == 0: errs.append(x - xs)
        relK.append(np.asarray(e / xs_, float).tolist())
        if r is not None: rat.append(np.asarray(r['E_raw'] / e, float).tolist()); rel.append(np.asarray(e / xs_, float).tolist())
    x, o = cases.certify(C, B, tol, kmax, see=see, after=after); r = np.array(rat); q = np.array(rel); lo, hi, m = pencil(S, B, errs[:60]); R = o['rec']; g = lambda i: np.array([z[i] for z in R])
    first = next((i for i, v in enumerate(relK) if max(v) <= tol), None); E0 = B(x)['E'] if x is not None else None; E1 = B(x, leaf='ld')['E'] if x is not None else None; by = B.bytes(); w = B.worst(); V = B.least(); V = V / float(en(S, V)[0]); r_, t_, _ = B.loads(S.RTX @ (S.RX @ V)); dl = [float(np.sqrt(B.eta2(t_, i)[0])) for i in ('double', 'ld')]; r_, t_, _ = B.loads(S.RTX @ (S.RX @ w[1])); dw = [float(np.sqrt(B.eta2(t_, i)[0])) for i in ('double', 'ld')]
    o.update(spec=a, truth_res=tr, truth_dropped=dr, ratio=rat, rel=rel, least=float(r.min()), median=float(np.median(r)), worst=float(r.max()), last=float(r[o['k'].index(o['stop'])].max()) if o['stop'] else None, under=int((r < 1).sum()), of=r.size, span=m, span_least=lo, span_largest=hi, all_worst=w[0], all_least=dl, worst_check=dw, true_step=first, ld_change=float(np.abs(E1 / E0 - 1).max()) if x is not None else None,
             voids=int(g('void').sum()), floors=int(g('floor').sum()), sum=float(g('sum').max()), row=float(g('row_rel').max()), rem=float(g('lift_rem_rel').max()), sig=[float(B.sig[:, 0].min()), float(B.sig[:, 1].max()), float(np.nanmin(B.sig[:, 2]))], bytes=by, sec=round(time.time() - t0, 1)); del o['rec']
    open(out, 'a').write(json.dumps(o, default=float) + '\n')
    print(f"{a} {load}: lev {o['levels']} n {S.n} {o['loop']} tiny {o['tiny']:.0e} true {tr:.0e}/{dr:.0e} | E/true least {o['least']:.4f} med {o['median']:.3f} worst {o['worst']:.3f} at stop {o['last'] or 0:.3f} under {o['under']}/{o['of']} | span({m}) {lo:.5f} {hi:.2f} | all dirs {dl[0]:.6f} (ld {dl[1]:.6f}) {w[0]:.2f} (ld {dw[1]:.2f}) | stop {o['stop']} cert {o['stop_certified']} true step {first} end {o['end']} | void {o['voids']} floor {o['floors']} sum {o['sum']:.0e} row {o['row']:.0e} rem {o['rem']:.0e} | ld {o['ld_change'] or 0:.0e} | bytes/K {by['over_K']:.2f} (+R {by['over_K_with_leaf_squares']:.2f}, held {by['over_K_as_held_here']:.2f}) fill {by['fill_rows']:.1f} {by['fill_moments']:.1f} | sig {o['sig']} | {o['sec']} s", flush=True)
if __name__ == '__main__':
    kw = {k: float(v) for k, v in (z.split('=') for z in sys.argv[3:] if z.count('=') == 1 and ',' not in z)}
    for a in [z for z in sys.argv[3:] if not (z.count('=') == 1 and ',' not in z)]:
        try: one(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as e: import traceback; traceback.print_exc(limit=5); open(sys.argv[1], 'a').write(json.dumps(dict(spec=a, load=sys.argv[2], error=repr(e))) + '\n')
