"""one.py out.jsonl case pose [key=val]: build at one level, exact spectrum, proof, runs, stopped iterates. keys: stiff (factor on one cell), ex (0/1 exact spectrum), pr (0/1 proof), tol, ng"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, bz, rigsys, kern, proof
def go(out, cid, pose, L=0., arms=0, tr=0, tag='', stiff=0., ex=1, pr=1, tol=1e-4, ng=10, reg='none', where='far'):
    t0 = time.time(); p = rigsys.make(cid, pose, int(L), tol, int(ng), reg); st = None
    if stiff:
        i = np.array([p.g.W(b[[0, 2]] / 2 + b[[1, 3]] / 2) for b in p.bx]); full = p.pc > 1 - 1e-9; d = np.hypot(*(i - (np.array([10., 12.]) if where == 'far' else np.array([1.5, .6]))).T); d[~full & (where == 'far')] = 1e9; st = (int(d.argmin()), stiff)
    q = rigsys.RigSys(p, st); o = dict(case=cid, pose=pose, stiff=stiff, tol=tol, ng=int(ng), n=q.n, leaves=p.nleaf, tag=tag, cap=int(L), Lf=p.Lf, byl=np.bincount(p.lv).tolist(), big_jumps=int(q.big_jumps), comp=sum(len(e['fine']) > 1 for e in q.seg), **{k: v for k, v in q.cen_.items() if k != 'leaves'}, h3=len(q.h3), tiny=float(p.pc.min()), ncut=int((p.pc < 1 - 1e-9).sum()), tasm=round(time.time() - t0)); t = time.time()
    if tr: q.keep_trace(); o['nunit'] = q.nunit
    o['tr'] = int(tr); s = kern.Solver(q, q.patch)
    for x, b in zip(range(9), q.h3): pass
    o['nojoin'] = [dict(leaf_lv=int(p.lv[s.seg[k]['sides'][1][0]]), at=[float(a) for a in p.g.W(p.bx[f[0]][[0, 2]])], pc=[float(p.pc[c]) for c in f]) for k, f in s.nojoin]
    s.build(); [x.__setitem__('body', b) for x, b in zip(s.x, q.h3)]; o.update(kernel_rows=s.kres, star_gram=float(s.gstar), coarse_gram=float(s.gcoarse), coarse_dim=s.cdim, coarse_row_pivot=s.crow, coarse_rows=float(s.cviol), svd=len(s.crefuse), piv=float(min((s.dg / np.array([np.linalg.norm(e['F'][1]) for e in s.seg])).min(), 9)),  mpiv=float(s.piv.min()), patch_rows=float(s.lres), patch_orth=float(s.orth), clres=s.clres, corth=s.corth, nflag=len(s.flags), flags=s.flags[:4], parts_cc=int(sum(v > 1 for v in s.ncomp.values())), tbuild=round(time.time() - t)); t = time.time()
    # three rigid motions of body 0; answer of the same system by a pivoted solve of the whole saddle
    U = np.zeros((p.nl, 3)); U[:3, :3] = np.eye(3); c = -q.CL @ U; f = q.KL @ U; LLU = U.T @ q.LLm @ U
    def S_of(x): return x.T @ (s.K @ x) + x.T @ f + f.T @ x + LLU
    big = int(np.argmax([l['area'] for l in q.lf])); keep = np.arange(3 * s.np_) != 3 * big; Bn = sp.diags(1 / s.nrm) @ s.B; A = sp.bmat([[s.K, Bn[keep].T], [Bn[keep], None]]).tocsc(); lu = sp.linalg.splu(A); rh = np.r_[-f, (c / s.nrm[:, None])[keep]]; z = lu.solve(rh)
    for _ in range(4): z += lu.solve(rh - A @ z)
    xs = z[:s.n]; Sx = S_of(xs); o.update(lu_rows=float(abs(Bn @ xs - c / s.nrm[:, None]).max() / abs(xs).max()), S=Sx.tolist(), direct=np.diag(Sx).tolist())
    lam = np.zeros((3 * s.np_, 3)); lam[keep] = z[s.n:]; o['lu_res'] = float(abs(rh - A @ z).max() / abs(rh).max())
    x0 = s.start(c); x1 = s.start(c, 'tree'); sc3 = np.sqrt(np.diag(Sx)); nS = lambda D: float(np.linalg.norm(D / sc3[:, None] / sc3, 2)); o.update(start_net=nS(S_of(x0) - Sx), start_tree=nS(S_of(x1) - Sx), start_rows=float(abs(Bn @ x0 - c / s.nrm[:, None]).max() / abs(x0).max()))
    # the load: K-projection onto the kernel is what the method does; its error is read against the direct answer
    aB = abs(Bn); cn = c / s.nrm[:, None]; rel = lambda x: float((abs(Bn @ x - cn).max(1) / ((aB @ abs(x) + abs(cn)).max(1) + 1e-300)).max()); B1 = s.B[::3]; ff = abs(s.F @ x0).max(0); vol = lambda x: float((abs(B1 @ x - c[::3]) / ff).max())
    nrm_ = lambda x: float(abs(Bn @ x - cn).max() / (aB @ abs(x) + abs(cn)).max()); hist = []
    def watch(k, x):
        D = S_of(x); hist.append((k, x.copy() if False else None, D, rel(x), vol(x), nrm_(x)))
    x, k, H = kern.bcg(s, x0, f, xs, watch); Tr = np.array([np.trace(h[2] / sc3[:, None] / sc3) for h in hist]); D = [h[2] for h in hist]
    def stop(j): d = D[j] - Sx; w = np.linalg.eigvalsh((d + d.T) / 2 / sc3[:, None] / sc3); return dict(k=j, err=float(H[j].max()), up_max=float(w[-1]), up_min=float(w[0]), asym=float(abs(D[j] - D[j].T).max() / abs(D[j]).max()), rows=hist[j][3], vol=hist[j][4], nrm=hist[j][5])
    o.update(k3=k, last=float(H[-1].max()), rows_max=max(h[3] for h in hist), nrm_max=max(h[5] for h in hist), nrm_0=hist[0][5], vol_max=max(h[4] for h in hist), rows0=hist[0][3], vol_lu=vol(xs), rows_lu=rel(xs), rise=float(np.diff(Tr).max()) if k else 0., stops={str(a): stop(int(round(a * k / 100))) for a in (25, 50, 75, 100)}, tcg=round(time.time() - t)); t = time.time()
    # energy error <= sqrt(r'Mr / least eigenvalue): the computed stop, read against the true error
    rz3 = np.array(s.rz); e00 = np.sqrt(np.maximum(((x0 - xs) * (s.K @ (x0 - xs))).sum(0), 0))
    # each motion alone (its own space): the count a single load needs; and the symmetry of the drag so read
    y, k1, H1 = kern.bcg(s, x0, f, xs, one=True); o.update(k1=k1)
    rng = np.random.default_rng(3); g = rng.standard_normal((s.n, 1)); xr = s.M(s.K @ s.M(s.K @ g)); _, kr, Hr = kern.bcg(s, np.zeros((s.n, 1)), -(s.K @ xr), xr); o.update(k_rand=kr, last_rand=float(Hr[-1].max()))
    o['vectors'] = dict(length=s.n, block=5 * 3, single=5, patch_factor=int(s.LL.nnz), coarse=int(s.Lc.size), K=int(s.K.nnz))
    lvl = {}
    for k_, S_, L_ in zip(s.slv, s.S, s.Ls):
        z_ = lvl.setdefault(str(k_), [0, 0, 0, 0]); z_[0] += 1; z_[1] += 0 if L_ is None else int(L_.size); z_[2] = max(z_[2], 0 if L_ is None else L_.shape[1]); z_[3] += 0 if L_ is None else L_.shape[1] * (L_.shape[1] + 1) // 2
    o['mem'] = lvl; o['colour'] = int(np.bincount(np.concatenate(s.sR), minlength=s.np_).max())
    if arms:
        for nm, kw in (('nocoarse', dict(coarse=False)), ('leafstars', dict(stars='leaf'))):
            t_ = kern.Solver(q, q.patch, **kw); t_.build(); _, a1, h1 = kern.bcg(t_, x0, f, xs, one=True); _, a3, h3 = kern.bcg(t_, x0, f, xs); o[nm] = [a1, a3, float(h1[-1].max()), float(h3[-1].max())]
    if ex: w = s.spec(); bd = np.sqrt(np.maximum(rz3, 0) / w[0]) / e00; ok = H > 1e-7; o['stop_ratio'] = [float((bd / np.maximum(H, 1e-300))[ok].min()), float((bd / np.maximum(H, 1e-300))[ok].max())]; j_ = np.flatnonzero(bd.max(1) < 1e-6); o['stop_1e6'] = [int(j_[0]), float(H[j_[0]].max())] if len(j_) else None; j_ = np.flatnonzero(H.max(1) < 1e-6); o['true_1e6'] = int(j_[0])
    if ex: w = s.w; o.update(ker=s.gk, zero=s.zero, lo=float(w[0]), hi=float(w[-1]), exact=kern.steps(w[-1] / w[0]), asymM=s.asym, low5=w[:5].tolist(), tex=round(time.time() - t)); t = time.time()
    if pr and p.Lf == 0 and not tr:
        try:
            v = proof.Proof(s); G = rng.standard_normal((s.n, 4)); G = s.M(s.K @ G); G = s.M(s.K @ G); r, e = v.check(G); C0 = v.bound(); wst = max(v.st, key=lambda z: z[1][0]); valid = not v.bad and e < 1e-6 and r < 1e-8 and v.ncert == 0
            o.update(split_rows=r, split_sum=e, C0=C0, proved=kern.steps(v.top * C0), top=v.top, valid=bool(valid), bad=v.bad[:4], nbad=len(v.bad), null=v.nul, uncert=v.ncert, lomin=v.lomin, grown=v.grown, worst=[str(wst[0]), wst[1][0], wst[1][3]], big=[(str(z[0]), round(z[1][0], 1), len(z[2])) for z in sorted(v.st, key=lambda z: -z[1][0])[:6]], cell=list(v.cw), cloc=[float(a) for a in p.g.W((np.array(v.cw) * 2 + 1 + p.i0) * p.h0)], loadq=np.quantile(list(v.load.values()), [.5, .9, .99]).tolist())
        except Exception as E: import traceback; o.update(proof_error=repr(E), tb=traceback.format_exc()[-300:])
        o['tpr'] = round(time.time() - t)
    import resource; o['gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
    o['sec'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o) + '\n'); g = o.get
    print(f"{cid} {pose} stiff {stiff:g} levels {p.Lf + 1} {o['byl']} comp {o['comp']} nojoin {len(s.nojoin)} jumps {q.big_jumps} arms {g('nocoarse')} {g('leafstars')} mem {lvl} stop {g('stop_ratio')} {g('stop_1e6')} {g('true_1e6')} patch rows {s.lres:.0e} orth {s.orth:.0e} coarse {s.clres:.0e} {s.corth:.0e} coarse row {s.crow:.0e} rows {s.cviol:.0e} kres {s.kres:.0e}: n {s.n} H1 {o['h1_faces']} H2 {o['h2_cells']} H3 {o['h3']} svd {o['svd']} tiny {o['tiny']:.0e} | proved {g('proved')} ({'valid' if g('valid') else 'VOID'}) C0 {g('C0', 0):.0f} exact {g('exact')} [0+-{g('zero', 0):.0e} {g('lo', 0):.4f} {g('hi', 0):.2f}] actual rand {kr} one {k1} block {k} (last {o['last']:.0e}) | rows {o['nrm_max']:.0e} rowwise {o['rows_max']:.0e} vol {o['vol_max']:.0e} (start {o['rows0']:.0e}, LU {o['rows_lu']:.0e}) rise {o['rise']:.0e} start {o['start_net']:.1e}/{o['start_tree']:.1e} | stops " + ' '.join(f"{a}%: +{z['up_max']:.0e} (min {z['up_min']:.0e}, asym {z['asym']:.0e})" for a, z in o['stops'].items()) + f" | split {g('split_rows', 9):.0e} {g('split_sum', 9):.0e} unc {g('uncert')} lo {g('lomin', 0):.0e} {g('bad')} {g('proof_error', '')} worst {g('worst')} at {np.round(g('cloc', [0]), 1)} gram {o['star_gram']:.0e} {o['coarse_gram']:.0e} {o['flags']} | {o['tasm']}+{o['tbuild']}+{o['tcg']}+{g('tex')}+{g('tpr')} s {o['gb']} GB", flush=True); return o
if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[3:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k in ('reg', 'where', 'tag') else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=sys.argv[2], pose=a, error=repr(E), **kw)) + '\n')
