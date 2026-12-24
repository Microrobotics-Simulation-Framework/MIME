"""one.py out.jsonl case pose [key=val]: L cap on the levels, tr trace arm, base (copied build as control), nest (additive nested), ex (dense spectrum), nu (list 2,3,4 of polynomial degrees), form (a, b), pk (declared pair number), nc (no coarse part), rex (spectrum of the recursion)"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, rigsys, kern, nest, resource
def spec(s):
    """spectrum on the kernel of any symmetric M given by its action"""
    par, order, _ = kern.forest(s.np_, [z[:2] for z in s.face]); gk = s.n - 3 * s.np_ + sum(par[k] is None for k in range(s.np_)); Lk = np.linalg.cholesky(s.K.toarray()); A = np.empty((s.n, s.n))
    for a in range(0, s.n, 256): A[:, a:a + 256] = Lk.T @ s.M(Lk[:, a:a + 256])
    asym = float(abs(A - A.T).max()); w = sl.eigvalsh((A + A.T) / 2, overwrite_a=True, check_finite=False); return w[s.n - gk:], (float(abs(w[:s.n - gk]).max()) if s.n > gk else 0.), asym
def go(out, cid, pose, L=0., tr=0, base=0, nest_=1, ex=0, nu='', form='b', pk=2., nc=0, rex=0, tag=''):
    t0 = time.time(); p = rigsys.make(cid, pose, int(L), 1e-4, 10, 'none'); q = rigsys.RigSys(p); hd = dict(case=cid, pose=pose, cap=int(L), Lf=p.Lf, tr=int(tr), n=q.n, leaves=p.nleaf, byl=np.bincount(p.lv).tolist(), big_jumps=int(q.big_jumps), tiny=float(p.pc.min()), ncut=int((p.pc < 1 - 1e-9).sum()), h3=len(q.h3), tag=tag); arms = []
    if nest_ or nu: arms.append(('nest', lambda: nest.Nest(q, tr=int(tr))))
    if nc: arms.append(('nocoarse', lambda: nest.Nest(q, tr=int(tr), coarse=False))); arms.append(('leafonly', lambda: nest.Nest(q, tr=int(tr), mid=False)))
    if base: arms.append(('base', lambda: None))
    ref = None
    for nm, mk in arms:
        t = time.time()
        if nm == 'base':
            if tr: q.keep_trace()
            s = kern.Solver(q, q.patch)
        else: s = mk()
        s.build(); tb = time.time() - t
        if ref is None:
            U = np.zeros((p.nl, 3)); U[:3, :3] = np.eye(3); c = -q.CL @ U; f = q.KL @ U; LLU = U.T @ q.LLm @ U; big = int(np.argmax([l['area'] for l in q.lf])); keep = np.arange(3 * s.np_) != 3 * big; Bn = sp.diags(1 / s.nrm) @ s.B; A = sp.bmat([[s.K, Bn[keep].T], [Bn[keep], None]]).tocsc(); lu = sp.linalg.splu(A); rh = np.r_[-f, (c / s.nrm[:, None])[keep]]; z = lu.solve(rh)
            for _ in range(4): z += lu.solve(rh - A @ z)
            xs = z[:s.n]; del lu
            S_of = lambda x: x.T @ (s.K @ x) + x.T @ f + f.T @ x + LLU
            Sx = S_of(xs); sc3 = np.sqrt(np.diag(Sx)); aB = abs(Bn); cn = c / s.nrm[:, None]; ref = 1; x0 = s.start(c); hd.update(lu_res=float(abs(rh - A @ z).max() / abs(rh).max()), direct=np.diag(Sx).tolist())
            rowoff = lambda x: float(abs(Bn @ x - cn).max() / (aB @ abs(x) + abs(cn)).max())
        runs = [(nm, None)] if nm != 'nest' or nest_ else []
        if nm == 'nest': runs += [('rec' + a, int(a)) for a in str(nu).split(',') if a]
        for rn, deg in runs:
            t = time.time(); o = dict(hd, arm=rn)
            if nm == 'base': o['mem'] = {}; [o['mem'].setdefault(str(k_), [0, 0, 0]) for k_ in s.slv]; [(o['mem'][str(k_)].__setitem__(0, o['mem'][str(k_)][0] + 1), o['mem'][str(k_)].__setitem__(1, o['mem'][str(k_)][1] + L_.size), o['mem'][str(k_)].__setitem__(2, max(o['mem'][str(k_)][2], L_.shape[1]))) for k_, L_ in zip(s.slv, s.Ls) if L_ is not None]; o['cdim'] = s.cdim
            else: o.update(mem=s.mem, cdim=s.cdim, crow=s.crow, gst=s.gst, lres=s.lres2, one=max(l.get('one', 0) for l in s.lv), ncol=[l['ncol'] for l in s.lv])
            if deg: s.recursion(deg, pk, form); o.update(nu=deg, form=form, pk=pk, mu=[float(a) for a in s.mu])
            elif nm != 'base': s.rec = None
            if nm != 'base': o['work'] = s.work()
            hist = []
            def watch(k, x): hist.append((S_of(x), rowoff(x)))
            x, k3, H = kern.bcg(s, x0, f, xs, watch); D = [h[0] for h in hist]; Tr = np.array([np.trace(d / sc3[:, None] / sc3) for d in D])
            def stop(j): d = D[j] - Sx; w = np.linalg.eigvalsh((d + d.T) / 2 / sc3[:, None] / sc3); return dict(k=j, up=float(w[-1]), lo=float(w[0]), asym=float(abs(D[j] - D[j].T).max() / abs(D[j]).max()), rows=hist[j][1])
            y, k1, H1 = kern.bcg(s, x0, f, xs, one=True); g = np.random.default_rng(3).standard_normal((s.n, 1)); xr = s.M(s.K @ s.M(s.K @ g)); _, kr, Hr = kern.bcg(s, np.zeros((s.n, 1)), -(s.K @ xr), xr); g2 = np.random.default_rng(4).standard_normal((s.n, 2)); m2 = s.M(g2); sy = float(abs(g2[:, 0] @ m2[:, 1] - g2[:, 1] @ m2[:, 0]) / abs(g2[:, 0] @ m2[:, 0])); D1 = S_of(y)
            o.update(k3=k3, k1=k1, kr=kr, last=float(H1[-1].max()), symM=sy, rows=max(h[1] for h in hist), rise=float(np.diff(Tr).max()) if k3 else 0., off=float(abs(np.diag(D1) / np.diag(Sx) - 1).max()), stops={str(a): stop(int(round(a * k3 / 100))) for a in (25, 50, 75, 100)}, tb=round(tb), trun=round(time.time() - t))
            if (ex and not deg) or (rex and deg): w, z0, asy = spec(s); o.update(lo=float(w[0]), hi=float(w[-1]), exact=kern.steps(w[-1] / w[0]), zero=z0, asymM=asy)
            o['gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2); open(out, 'a').write(json.dumps(o) + '\n'); mm = {k: (v if isinstance(v, list) else [v['stars'], round(v['full'] / s.n, 2), v['big'], v['dim'], round(v['P'] / s.n, 1), v['units'], f"{v['rowoff']:.0e}"]) for k, v in o['mem'].items()}
            print(f"{cid} {pose} {o['byl']} n {s.n} tr {int(tr)} {rn}: one {k1} block {k3} rand {kr} (last {o['last']:.0e}) exact {o.get('exact')} [{o.get('lo', 0):.3f} {o.get('hi', 0):.2f}] rows {o['rows']:.0e} rise {o['rise']:.0e} symM {sy:.0e} off {o['off']:.0e} cdim {s.cdim} crow {o.get('crow', 0):.0e} gst {o.get('gst', 0):.0e} work {o.get('work')} mem {mm} stops " + ' '.join(f"{a}%:{v['up']:.0e}/{v['lo']:.0e}/{v['asym']:.0e}" for a, v in o['stops'].items()) + f" tb {o['tb']} t {o['trun']} {o['gb']} GB", flush=True)
if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[3:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k in ('tag', 'nu', 'form') else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=sys.argv[2], pose=a, error=repr(E), **kw)) + '\n')
