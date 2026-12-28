"""makes mform_sf.py from the frozen mform_srf.py (r6srf): all cures in together"""
t = open('mform_srf.py').read()
def rep(a, b, n=1):
    global t; assert t.count(a) == n, (t.count(a), a); t = t.replace(a, b)
rep("win=E_('WIN', 0.))", "win=E_('WIN', 0.), vb=E_('VB', 1), tip=E_('TIP', 1), cg=E_('CG', 30), stop=E_('STOP', 1e-8), ring=E_('RING', 0))")
# rigid bodies may share points with walls and with each other: at every shared point the potentials and their slopes are equal
rep("""                    if und(a, b) in s.own: raise NotImplementedError('rigid body on a wall or another rigid body')
                    s.own[und(a, b)] = ('r', k)
                for a in c[:-1]:
                    if a in s.vown: raise NotImplementedError('rigid body touches a wall or another rigid body')
                    s.vown[a] = ('r', k)
""", """                    s.own.setdefault(und(a, b), ('r', k))
                for a in c[:-1]:
                    if a in s.vown: s.same.append((a, s.vown[a], ('r', k)))
                    else: s.vown[a] = ('r', k)
""")
rep("        loops = list(s.chains)\n", "        loops = list(s.chains); s.same = []\n")
# points: small boxes at every place where the filling changes its slope, on a corner or not
rep("                for i in range(len(u)-1): Pa.append(", "                if o is None and OPT['vb']: l_ = np.hypot(*(V[b]-V[a])); near.setdefault(a, []).append(l_*(u[1]-u[0])); near.setdefault(b, []).append(l_*(u[-1]-u[-2]))\n                for i in range(len(u)-1): Pa.append(")
rep("        g.mono = []; g.nod = []\n", "        g.mono = []; g.nod = []; near = {}\n")
rep("        I = lambda x: np.array(x, np.int64); g.tab", "        g.nod += [(V[a], min(q)) for a, q in near.items()]\n        I = lambda x: np.array(x, np.int64); g.tab")
# squeezing functions that vary along the outline as finely as its own points do
rep("                ix = np.array(ix); q, iv = np.unique", """                if bub and OPT['tip'] and len(g.tab[0]):
                    for (c, k), q in g.keys.items():
                        for m in range(OPT['nk'] if OPT['tip'] > 1 else 1):
                            z = mulj(B[:, c*OPT['nk']+m].T, K[:, q].T); y = [z[i][:, None] for i in range(3)]; o_ = 0*y[0]; ix += [s.new(('t', d, m, r, c, *k), 1, ('t', d, m, r)) for d in (0, 1)]
                            v = np.concatenate([v, np.stack([y[0], o_]), np.stack([o_, y[0]])], 2); e = np.c_[e, y[1], -y[2]]; gg = np.c_[gg, y[2], y[1]]; dv = np.c_[dv, y[1], y[2]]
                ix = np.array(ix); q, iv = np.unique""")
# one place for all ties: x = x0 + T y
rep("        fq = [s.col[('q', k)] for k in s.ql if s.col[('q', k)] not in pres]; tie = None\n", "        fq = [s.col[('q', k)] for k in s.ql if s.col[('q', k)] not in pres]; ties = []\n")
rep("            x0[fq[0]] = -sum(x0[s.col[('q', k)]] for k in s.ql); tie = fq[0]; pres.append(tie)\n", "            ties.append({s.col[('q', k)]: 1. for k in s.ql})\n        for a, o, k in s.same:\n            (i1, J1), (i2, J2) = (s.owner(o_, s.G.V[a][None]) for o_ in (o, k))\n            for q in range(3): ties.append({**{i: float(z)*s.h**(q > 0) for i, z in zip(i1, J1[q, 0])}, **{i: -float(z)*s.h**(q > 0) for i, z in zip(i2, J2[q, 0])}})\n        tied = np.array(sorted({i for q in ties for i in q}-set(pres)), int); T = np.eye(N)\n        if ties:                                                               # numbers that must agree: solved for once, so the matrix stays symmetric and positive\n            C = np.zeros((len(ties), N))\n            for i, q in enumerate(ties): C[i, list(q)] = list(q.values())\n            U_, S_, Vt = np.linalg.svd(C[:, tied]); n_ = int((S_ > 1e-9*max(S_.max(initial=0), 1e-300)).sum()); b_ = -C@x0; y_ = Vt[:n_].T@((U_.T@b_)[:n_]/S_[:n_])\n            if abs(C[:, tied]@y_-b_).max() > 1e-9*max(1., abs(x0).max()): raise ValueError('the told speeds pull touching bodies apart')\n            x0[tied] = y_; T[np.ix_(tied, tied)] = 0; T[np.ix_(tied, tied[:len(tied)-n_])] = Vt[n_:].T; pres += tied[len(tied)-n_:].tolist()\n")
i = t.index("            if tie is not None and len(fq) > 1:"); j = t.index("            k = k[np.ix_(free, free)]"); t = t[:i]+"            k = T.T@K@T if ties else K; b = F_-(K@x0)[:, None]*last; b = T.T@b if ties else b\n"+t[j:]
i = t.index("            c = sl.cho_factor("); j = t.index("            return z+x0[:, None]*last"); t = t[:i]+"""            A = k[np.ix_(ok, ok)]*q*q[:, None]; c = sl.cho_factor(A+np.diag(rg), lower=True, check_finite=False); y = polish(A, c, b[ok]*q[:, None], s); z = np.zeros((N, b.shape[1])); z[free[ok]] = q[:, None]*y
            if ties: z = T@z
"""+t[j:]
rep("class Answer: warn", '''def polish(A, c, b, s):
    """corrects with the matrix itself; the factor with its small helper only guides. Stops when the energy won in a round is under OPT stop of the energy found; keeps what is still being won as a mark"""
    x = sl.cho_solve(c, b, check_finite=False); s.cg = getattr(s, 'cg', 0); s.left = getattr(s, 'left', 0.); e = np.maximum(abs((b*x).sum(0)), 1e-300)
    for it in range(OPT['cg']):
        r = b-A@x; z = sl.cho_solve(c, r, check_finite=False); g = abs((r*z).sum(0))/e; x += z; s.cg = max(s.cg, it+1)
        if g.max() < OPT['stop']: break
    if OPT['cg']: s.left = max(s.left, float(g.max()))
    return x
class Answer: warn''')
rep("o = Answer(); o.form = s;", "o = Answer(); o.form = s; o.mark = s.left; o.warn = bool(s.left > 1e-4);")
rep("helpers=len(s.at))", "helpers=len(s.at), cg=s.cg, left=float('%.2g' % s.left))")
rep("import geom, unik as uk, leanb as lb", "import geom, leanb as lb, importlib; uk = importlib.import_module(os.environ.get('UNI_KERN', 'unic'))")
rep("ring=E_('RING', 0))", "ring=E_('RING', 0), nkb=E_('NKB', 0), nkl=E_('NKL', 3))")
rep("H, S, B = uk.still(x, g.seg, g.cur, g.nc, OPT['nk'],", "nk = OPT['nkb'] or OPT['nk'] if r else OPT['nk']; H, S, B = uk.still(x, g.seg, g.cur, g.nc, nk,")
rep("OPT['pair'], bub, h)", "OPT['pair'], bub, h, min(nk, OPT['nkl']))")
rep("for m in range(OPT['nk'] if OPT['tip'] > 1 else 1):", "for m in range(nk if OPT['tip'] > 1 else 1):")
rep("z = mulj(B[:, c*OPT['nk']+m].T", "z = mulj(B[:, c*nk+m].T")
rep("nkl=E_('NKL', 3))", "nkl=E_('NKL', 3), chk=E_('CHK', 16), line=E_('LINE', .025))")
rep("o.mark = s.left; o.warn = bool(s.left > 1e-4);", "s.again = s.reread(K) if OPT['chk'] and not nl else 0.; o.mark = max(s.again, s.left); o.warn = bool(s.left > 1e-4 or s.again > OPT['line']);")
rep("cg=s.cg, left=", "cg=s.cg, again=float('%.2g' % s.again), left=")
rep("    def flow(s, Y):\n", '''    def reread(s, K):
        """the energy of the flows found, summed again on finer points: the largest change over all mixtures of columns. A sum gone wrong shows here"""
        Z = s.Z; A = Z.T@(K@Z); B = np.zeros_like(A)
        for r in range(s.nb+1):
            M = s.mat[r]; ar = s.a*M['rho'] if s.giv[r] is None else 0.
            if s.rigid[r]: continue
            X, W, _ = quad(s.reg[r], s.off, s.h, min(s.Ls[r].min(), s.h/16) if len(s.Ls[r]) else s.h/16, OPT['chk'], OPT['small'], OPT['fac'])
            for p, ix, v, e, gg, dv in s.cells(X, r):
                k = ix < len(Z); w = W[p][:, None]; z = Z[ix[k]]; f = lambda a, c: (lambda q: q.T@(q*w*c))(a[:, k]@z)
                B += f(e, M['mu'])+f(gg, M['mu'])
                if dv is not None and r and r in s.Q: B += f(dv, M['mu']+(M['lam'] or 0.))
                if M['k']+ar: B += f(v[0], M['k']+ar)+f(v[1], M['k']+ar)
        for r in range(1, s.nb+1):                                             # a rigid body's own mass is summed exactly already
            if s.rigid[r] and s.giv[r] is None and s.a: c = s.col[('r', r)]; G = s.massr[r]; B += Z[c:c+3].T@G@Z[c:c+3]
        d = np.sqrt(np.maximum(np.diag(A), 1e-300)); i = np.flatnonzero(d > 1e-9*d.max(initial=0)); A = (A/d/d[:, None])[np.ix_(i, i)]; B = (B/d/d[:, None])[np.ix_(i, i)]; w, V = np.linalg.eigh(A); q = w > 1e-7; Q = V[:, q]/np.sqrt(w[q]); return float(abs(np.linalg.eigvalsh(Q.T@B@Q)-1).max(initial=0))
    def flow(s, Y):
''')
rep("                    put(ix, np.concatenate([v[0], v[1]])*np.sqrt(np.tile(W, 2)*ar)[:, None])\n", "                    R_ = np.concatenate([v[0], v[1]])*np.sqrt(np.tile(W, 2)*ar)[:, None]; put(ix, R_); s.massr[r] = R_.T@R_\n")
rep("rw = {}; rr = {}\n", "rw = {}; rr = {}; s.massr = {}\n")
rep("                    for (c, k), q in g.keys.items():\n                        if k[0] not in 'wr': continue\n", '''                    if OPT['both']:                                            # the same numbers' functions filled in by the sides that face the point alone, less the first filling: still on the outline, and not blind to which side of a thin body they are on
                        for c, cols, Y in jets.gather(s, g, uf.fill(x, g.nc, *g.tab[:9], *g.tab[9:], s.tz, s.tc, 0)[0]-K, x): ix += [s.new(('f', c, i), 1, ('f',)) for i in cols]; J.append(pr(H[c], Y))
                    for (c, k), q in g.keys.items():
                        if k[0] not in 'wr': continue
''')
rep("chk=E_('CHK', 16)", "both=E_('BOTH', 0), chk=E_('CHK', 16)")
rep("import geom, leanb as lb, importlib;", "import geom, leanb as lb, importlib, unicf as uf;")
open('mform_sf.py', 'w').write(t)
