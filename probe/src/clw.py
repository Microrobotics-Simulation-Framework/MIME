"""python -W ignore clw.py OUT key=val,... scene ...   options beside att.py's: s, c0 the law (c0=0: none); noise: relative disturbance of every row; hot: halvings of small splines at the contact, hb: which bodies (01)"""
import att; from att import *; import law, foot, con
OPT = {}
_F = foot.Foot
def Foot2(shape, mp, mu, **kw):
    n = int(OPT.get('hot', 0)); i = Foot2.k; Foot2.k += 1
    if n and str(i) in OPT.get('hb', '01'): kw |= dict(hot=np.stack([z[0] for z in mp.inv(np.array(OPT['at'])[None])], 1), nhot=n, rf=5.)
    return _F(shape, mp, mu, **kw)
Foot2.k = 0; att.Foot = Foot2
def mk(t, o):
    OPT.clear(); Foot2.k = 0; r = build(t, o, 1.)
    if int(o.get('hot', 0)): a, b = r.jp[0]; OPT.update(hot=o['hot'], hb=o.get('hb', '01'), at=((np.array(a)+b)/2).tolist()); Foot2.k = 0; r = build(t, o, 1.); OPT.clear()
    return r
def solve2(r, x, w, lab, L, delta, noise, La, chunk=4000):
    s = r.sc; R = np.zeros((0, s.N)); F = np.zeros((s.N, len(L))); rg = np.random.default_rng(5)
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
        gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu)
        for i, b in enumerate(s.b): mu[lab[q] == i+1] = b.mu
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).tocsr()
        if noise: A.data *= 1+noise*rg.standard_normal(len(A.data))
        c = np.flatnonzero(np.diff(A.tocsc().indptr)); D = A[:, c].toarray(); D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)] if len(D) > len(c) else D; E = np.zeros((len(D), s.N)); E[:, c] = D; R = np.r_[R, E]
        if len(R) > 3*s.N: R = la.qr(R, mode='r', overwrite_a=True, check_finite=False)[0][:s.N]
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
    dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(~s.dead_ & (dg > 1e-13*dg.max())); R = np.r_[R, La]; dg = np.sqrt((R**2).sum(0)); d = 1/dg[i]; n = len(i); U = la.qr(np.r_[R[:, i]*d, delta*np.eye(n)], mode='r', check_finite=False)[0][:n]; b = d[:, None]*F[i]; y = la.solve_triangular(U, b, trans='T'); z = la.solve_triangular(U, y)
    o = O(); o.P = y.T@y; o.n = n; o.c = np.zeros((s.N, len(L))); o.c[i] = d[:, None]*z; o.big = float(abs(z).max()); return o
def fam(r, c, j):                                  # what carries the difference: each family's share of the normal speed of either face at the contact's middle, load j
    s = r.sc; a, b = map(np.array, r.jp[0]); n = (b-a)/np.hypot(*(b-a)); f = {}
    for i, y in ((0, a-.01*(b-a)), (1, b+.01*(b-a))):
        if i >= len(s.b): continue
        G = s.rows(y[None], np.array([i+1])); g = (n[0]*G[1]-n[1]*G[0]).toarray()[0]*c[:, j]; B = s.b[i]; nr = s.nroom; k = B.nt
        e = {'small+cubic': g[s.oS[i]:s.oS[i]+B.nt], 'square': g[s.oQ[i]:s.oQ[i]+B.nq]}
        if s.marks: e |= {'mark%.0e' % L: g[s.oM[i]+m*nr:s.oM[i]+(m+1)*nr] for m, L in enumerate(s.marks)}
        for z, v in e.items(): f['%d %s' % (i, z)] = [float(v.sum()), float(abs(v).sum())]
    return f
def run(t, o):
    t0 = time.time(); r = mk(t, o); L = lds(r); S, c0 = float(o.get('s', .003)), float(o.get('c0', 0)); prs = law.pairs(r.W, S, ROOM); T = r.T; A = []
    ad = (lambda R: law.add_ref(R, prs, S, c0)) if c0 else None
    for q in [float(z) for z in o.get('q', '1.6/1.2').split('/')]:
        R = Ref(msh(r, t, o, q, 2), [z.mu for z in r.b], L, 3, add=ad); s = Tr(); s.P = T.T@R.P@T; s.nt = R.nt; s.bad = R.bad; s.last = R.last; s.off = getattr(R, 'off', 0.); a, b = [np.array([z[c] for z in r.jp], float) for c in (0, 1)]; V = [R.at(a+(b-a)*z)@T for z in (.001, .5, .999)]; s.J = jumps(r, extr(V[0], V[2], V[1], 0), extr(V[0], V[2], V[1], 1)); s.flux = leak(r, lambda x: R.at(x)@T); s.C = close_(r, lambda x: R.at(x)@T); s.D = law.dif_ref(R, prs); A.append(s)
    R = A[-1]; t1 = time.time(); d = dict(task=t, set=o, names=r.names, ns=r.ns, T=np.diag(R.P).tolist(), own=dp(A[0].P, R.P).round(3).tolist(), ownm=mixt(A[0].P, R.P, r.ns), bad=R.bad, off=R.off, last=R.last, tri=R.nt, JT=R.J.tolist(), J0=A[0].J.tolist(), CT=R.C.tolist(), C0=A[0].C.tolist(), npr=[len(p[2]) for p in prs]); DT = R.D
    if not int(o.get('ref', 0)):
        x, w, lab = mpts(msh(r, t, o, float(o.get('qp', 1.2)), int(o.get('nl', 1))), int(o.get('ng', 5))); La = law.rows_form(r.sc, prs, S, c0) if c0 else np.zeros((0, r.sc.N)); u = solve2(r, x, w, lab, L, float(o.get('delta', 1e-12)), float(o.get('noise', 0)), La); c = u.c@T; P = T.T@u.P@T
        def vel(y, l=None): G = r.sc.rows(y, np.zeros(len(y), int) if l is None else l); return np.stack([G[1]@c, -(G[0]@c)], 1)
        ab = r.jp; v = [vel(np.array([np.array(a)+(np.array(b)-a)*z for a, b in ab])) for z in (.001, .999, .5)]; J = jumps(r, extr(v[0], v[1], v[2], 0), extr(v[0], v[1], v[2], 1)); C = close_(r, vel)
        fb = []                                        # normal difference of the bodies' own speeds at the middle beside the water's reading
        for (a, b), Jw in zip(ab, J):
            a, b = np.array(a), np.array(b); n_ = (b-a)/np.hypot(*(b-a)); e = .01*(b-a)+1e-13; q = lambda p, l: vel(p[None], np.array([l]))[0]; fb.append((n_@(2*q(b+e, 2)-q(b+2*e, 2)-2*q(a-e, 1)+q(a-2*e, 1))).tolist() if len(r.b) > 1 else [])
        j = r.names.index('press'); d |= dict(err=dp(P, R.P).round(3).tolist(), mix=mixt(P, R.P, r.ns), n=u.n, pts=len(x), J=J.tolist(), C=C.tolist(), fb=fb, fam=fam(r, c, j), big=u.big); DF = [[q@u.c for q in p] for p in law.rows_form(r.sc, prs, S, c0, 1)]; d['fc'] = {}
        for m, k, f in (('press', 0, law.cn), ('slide', 1, law.ct)):   # on the faces: difference of speeds averaged over the inner part (closeness < 2 x least) and by the law's own weight; the law's share of the load
            j_ = r.names.index(m); o_ = []
            for p, a, b in zip(prs, DT, DF): h, w_ = p[5], p[4]; i = h < 2*h.min(); W_ = w_*f(h, S, 1.); a, b = (a[k]@T)[:, j_], (b[k]@T)[:, j_]; av = lambda v, g, q=slice(None): float((v*g)[q].sum()/g[q].sum()); o_.append([p[0], p[1], av(a, w_, i), av(b, w_, i), av(a, W_), av(b, W_), float(abs(b-a)[i].max()), float(abs(b-a)@W_/W_.sum()), 2*c0*float(a@W_), 2*c0*float(b@W_), float(abs(b-a)@W_/(abs(a)@W_)), float((abs(b-a)*w_)[i].sum()/(abs(a)*w_)[i].sum())])
            d['fc'][m] = o_
        if int(o.get('prof', 0)): d['prof'] = [[p[2].tolist(), p[5].tolist(), (a[0]@T)[:, j].tolist(), (b[0]@T)[:, j].tolist()] for p, a, b in zip(prs, DT, DF)]
    d['sec'] = [round(t1-t0), round(time.time()-t1)]; return d
def show(d):
    n = d['names']; p, q = n.index('press'), n.index('slide'); T = d['CT'][0][p] if d['CT'] else np.nan; sT = d['JT'][0][1][q]; m = lambda v: max(v, key=abs); s = '%-22s %-34s closing %.3e (own %.1f%%) slip %.3e (%.1f%%) load own %.2f off %.0e bad %.0e' % (d['task'], ','.join(f'{a}={b}' for a, b in d['set'].items() if a not in 'q'), T, 100*(d['C0'][0][p]/T-1) if d['CT'] else 0, sT, 100*(d['J0'][0][1][q]/sT-1), m(d['own']), d['off'], d['bad'])
    if 'C' in d: s += ' | FORM closing x%.3f slip x%.3f load %.2f mix %.2f n%d' % (d['C'][0][p]/T if d['CT'] else np.nan, d['J'][0][1][q]/sT, m(d['err']), m(d['mix']), d['n'])
    if 'fc' in d: s += '\n      '+' | '.join('%s faces %d%d: inner T %.2e F x%.2f, weighted T %.2e F x%.2f (scatter %.2f), law force T %.3f F %.3f' % (k, *v[0][:3], v[0][3]/v[0][2], v[0][4], v[0][5]/v[0][4], v[0][7]/abs(v[0][4]), *v[0][8:10]) for k, v in d['fc'].items())
    print(s, d['npr'], d['sec'], flush=True)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(z.split('=') for z in sys.argv[2].split(',') if z)
    for t in sys.argv[3:]:
        for so in o.get('law', '-').split('+'):    # several laws in one go: s/c0+s/c0
            p = dict(o); p.pop('law', None); p |= dict(zip(('s', 'c0'), so.split('/'))) if so != '-' else {}
            try: d = run(t, p)
            except Exception as e:
                import traceback; traceback.print_exc(); d = dict(task=t, set=p, fail=repr(e)[:200]); print(t, 'FAIL', flush=True)
            out.write(json.dumps(d)+'\n'); out.flush(); 'fail' in d or show(d)
