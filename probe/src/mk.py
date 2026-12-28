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
open('mform_sf.py', 'w').write(t)
