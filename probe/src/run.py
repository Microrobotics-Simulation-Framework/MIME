"""run.py CASE...: one leaf system, two choices of functions, two maps, several loads. Case: th:KIND:PLACE:WIDTH[:WIDTH2] or a sphere case s:NAME."""
import sys, json, time, os, argparse, resource, traceback, numpy as np, scipy.sparse as sp
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case', nargs='+'); A('--modes', default='lat,wet'); A('--maps', default='face,cell'); A('--limit', type=int, default=45); A('--T', type=float, default=.7); A('--loads', default='body,lift,unit'); A('--out', default='out/r.jsonl'); A('--tol', type=float, default=1e-9); A('--kcut', type=float, default=1e-10); A('--restart', type=int, default=0); A('--cutref', type=int, default=0); A('--soft', type=float, default=0.)
a = ap.parse_args(); os.makedirs('out', exist_ok=True); nr = np.linalg.norm; TH = a.case[0].startswith('th')
import box
if TH: box.install()
import leafsys, flow, truth, gcase, core
import mg2
mg2.KEEP = False; mg2.KCUT = a.kcut; mg2.SOFT = a.soft
def geometry(c):
    q = c.split(':')
    if q[0] == 'th':
        kind, pl, w = q[1], q[2], [float(x) for x in q[3:]]; h = [box.AT[pl](w[0]) + (w[0],)]
        if len(w) > 1: h.append((h[0][0] - 1.1, h[0][1] + .03, w[1]))
        return box.channels(kind, h, a.T), h
    if q[0] == 'g': z = gcase.case(c[2:]); reg = gcase.regions(z['off'], z['d'], z['ecc'], z['L']); reg = [(o // 2, n // 2) for o, n in zip(reg[0][1:], reg[1][1:])]; h = 1.
    else: z = json.load(open('rigs3.json'))[c]; reg = [(np.array(o), n) for o, n in z['reg']]; h = z['h']
    off, d = np.array(z['off'], float), np.array(z['d'], float); return box.Grid(np.array([off + z['ecc'] * d, off]), np.array([3., 7.]), reg, h, quad=core.cell_quad), None
def loop(Y, M, P, d, f, limit, tr):
    """each load by itself: start and read through P, each correction put back by P; stop by the correction's own energy"""
    pj = lambda p: p; m = f.shape[1]; u = flow.start(P, d); K = lambda x: Y.Dt @ (Y.D @ x); en = lambda x: nr(Y.D @ x, axis=0); h = []; done = np.full(m, -1); Q = QK = None; best = [None] * m; neg = np.zeros(m, bool); res = np.zeros(m); X = u.copy(); st = en(u); rowz = np.zeros(m)
    for k in range(limit + 1):
        r = f - K(u); p = flow.read(P, r); r = r - P.Bt(p); z = mg2.cyclec(M, r); z = z + P.T(P.res((np.zeros_like(p[0]), np.zeros_like(p[1])), z)); t = (r * z).sum(0); e = np.maximum(en(u), 1e-300); dn = np.sqrt((r * r / Y.kd[:, None]).sum(0)) / e; q = np.sqrt(abs(t)) / e; h.append(q.tolist())
        if not np.isfinite(t).all(): break
        new = (done < 0) & (q < a.tol); done[new] = k; res[new] = dn[new]; neg |= new & (t < 0)
        if new.any(): rowz[new] = (P.rows(P.res(d, u)) / e)[new]
        X[:, new] = u[:, new]
        if (done >= 0).all(): break
        if Q is not None: z = z - Q * ((QK * z).sum(0) / np.maximum((QK * Q).sum(0), 1e-300))
        Q, QK = z, K(z); w = (Q * QK).sum(0); al = np.where(w > 0, (Q * r).sum(0) / np.where(w > 0, w, 1), 0); al[done >= 0] = 0; u = u + Q * al; u = u + 0 * P.T(P.res(d, u))
    X[:, done < 0] = u[:, done < 0]; return X, done, dict(res=res.tolist(), neg=neg.tolist(), rows=rowz.tolist(), start=(st / np.maximum(en(X), 1e-300)).tolist(), last=h[-1])
def symmetry(Y, M, P):
    g = np.random.default_rng(4).standard_normal((Y.n, 2)) * np.sqrt(Y.kd)[:, None]; r = g - P.Bt(flow.read(P, g)); z = mg2.cyclec(M, r); z = z + P.T(P.res((np.zeros((P.res((0, 0), z)[0].shape)), np.zeros((3 * Y.nl, 2))), z)); q = g.T @ z; return float(abs(q[0, 1] - q[1, 0]) / np.sqrt(abs(q[0, 0] * q[1, 1])))
def one(c):
    t0 = time.time(); S, holes = geometry(c); LV = leafsys.Leaves(S, load=not TH); nl = LV.nl; g = np.random.default_rng(11); Yw = leafsys.System(LV, 'wet'); Pw = flow.Face(Yw); o = dict(case=c, T=a.T, kcut=a.kcut, soft=a.soft, tol=a.tol, leaves=nl, n=Yw.n, parts=LV.np, sets=int(Pw.fo.ns), least_piece=float((LV.vol / LV.h**3).min()), wet_asm=time.time() - t0, runs=[]); names = a.loads.split(',') if TH else ['six']
    mid = (S.org + LV.h[:, None] * LV.I + LV.h[:, None] / 2); dat = {}; zero = lambda m: np.zeros((LV.np, m)); xx = (LV.lo + LV.hi) / 2
    # data without a choice of functions: dual values in each leaf's Bernstein functions; flows by part; raw moments by leaf
    if TH:
        fe = g.standard_normal((nl, 81)) * nr(LV.Re, axis=1); z = g.standard_normal((Yw.n, 1)) / np.sqrt(Yw.kd)[:, None]; lift = (Yw.F @ z, Yw.Bmraw @ z)
        # leaves nearest to the mouth of the last (weakest) channel, one a side
        y0, z0, w0 = holes[-1]; far = [int(np.argmin(np.where(LV.lo[:, 0] * sg_ >= 0, 0, 0) + nr((mid - np.array([sg_ * 1.5, y0 + w0 / 2, z0 + w0 / 2])), axis=1) + LV.k * 1e-3)) for sg_ in (-1, 1)]
        def unit(way): y = zero(1); [y.__setitem__((p, 0), y[p, 0] + s_) for p, s_ in way]; return y
        fo = Pw.fo; dat['body'] = (fe, zero(1), np.zeros((3 * nl, 1))); dat['lift'] = (0 * fe, *lift); w_ = fo.way(*far); dat['unit'] = (0 * fe, unit(w_), np.zeros((3 * nl, 1))); o['forest_least'] = float(min(Pw.cap[[p for p, _ in w_]]) / Pw.cap.max())
        if {'forest', 'short', 'alone', 'loop'} & set(names):
            import collections
            adj = [[] for _ in range(nl)]
            for p in range(LV.np): adj[fo.a[p]].append((fo.b[p], p, 1.)); adj[fo.b[p]].append((fo.a[p], p, -1.))
            pre = {far[0]: None}; Q = collections.deque([far[0]])
            while Q:
                i = Q.popleft()
                for j, p, s_ in adj[i]:
                    if j not in pre: pre[j] = (i, p, s_); Q.append(j)
            way = []; j = far[1]
            while pre[j]: way.append(pre[j][1:]); j = pre[j][0]
            am = .7313; dat['forest'] = (0 * fe, lift[0] + am * unit(w_), lift[1]); dat['short'] = (0 * fe, lift[0] + am * unit(way), lift[1]); o['short_least'] = float(min(Pw.cap[[p for p, _ in way]]) / Pw.cap.max()); dat['alone'] = (0 * fe, am * unit(way), 0 * lift[1]); dat['loop'] = (0 * fe, lift[0] + am * unit(way) - am * unit(w_), lift[1])      # a circulation through both channels: the same net flows as 'lift'
            # the exact flows of 'short' are those of 'forest' with another way: the same net flows, so the same answer
        f3, yy, mm = np.stack([dat[k][0] for k in names], 2), np.concatenate([dat[k][1] for k in names], 1), np.concatenate([dat[k][2] for k in names], 1)
        yt = yy.copy()
        if 'short' in names: yt[:, names.index('short')] = dat['forest'][1][:, 0]
        if 'loop' in names: yt[:, names.index('loop')] = lift[0][:, 0]
    else:
        f3 = LV.fe; net = LV.ge[:, 0]; y_, left = Pw.fo.route(net - np.outer(np.ones(nl) / nl, net.sum(0))); yy = yt = y_; mm = LV.ge[:, 1:].reshape(-1, 6); o['net'] = float((abs(net.sum(0)) / abs(net).sum(0)).max())
    def dual(Y): f = np.zeros((Y.n, f3.shape[2])); [np.add.at(f, q, X.T @ f3[i]) for i, (q, X) in enumerate(Y.loc)]; return f
    bs = lambda Y: sp.bsr_matrix((Y.R3, np.arange(nl), np.arange(nl + 1)), shape=(3 * nl, 3 * nl)); fw = dual(Yw); U, hist = truth.solve(Yw, Pw, fw, yt, bs(Yw) @ mm, cut=TH or a.cutref); o['truth'] = hist; ref = [X @ U[q] for q, X in Yw.loc]; scale = np.sqrt(sum((LV.Re[i] @ ref[i])**2 for i in range(nl)).sum(0)); o['truth_s'] = time.time() - t0
    if not TH: E_ = Yw.D @ U; D = LV.D0 - fw.T @ U - U.T @ fw + E_.T @ E_; o['drag'] = D.tolist()
    ins = np.zeros(nl, bool)
    if TH: ins = (LV.lo[:, 0] > -a.T) & (LV.hi[:, 0] < a.T)
    o['inside'] = int(ins.sum())
    first = None                                                              # each answer also against the first one, without the reference
    for mode in a.modes.split(','):
        try:
            t1 = time.time(); Y = Yw if mode == 'wet' else leafsys.System(LV, mode); M = mg2.MG(Y); f = dual(Y); m_ = bs(Y) @ mm; F_ = Pw if mode == 'wet' else flow.Face(Y); st = M.stored(); q = dict(mode=mode, n=Y.n, stored=st, short=[[int(l.M.K), len(l.badT)] for l in M.lev if l.badT], merge=float(max([abs(l.Tt).max() for l in M.lev[:-1] if l.Tt.nnz], default=0)), cut_patches=int(sum((v[:, 6] > 0).sum() for v in M.info.values() if len(v))), least_sv=float(min(v[:, 7].min() for v in M.info.values() if len(v))), koo=float(Y.koo.min()), face_bytes=F_.size(), levels=[[l.M.K, l.M.nc, l.n] for l in M.lev], build=time.time() - t1); o.setdefault('modes', []).append(q)
            if ins.any(): c_ = set(Y.cell[ins].tolist()); J = Y.sp.cols([i for i, g_ in enumerate(Y.sp.g) if g_.supp <= c_]); J = (3 * J[:, None] + np.arange(3)).ravel(); A_ = Y.D.tocsc()[:, J].tocsr(); A_ = A_[np.flatnonzero(np.diff(A_.indptr))].toarray(); A_ = A_ / nr(A_, axis=0); v_ = np.linalg.svd(A_, compute_uv=False); q['inside_sv'] = [len(J), float(v_[-1] / v_[0]), int((v_ < 1e-10 * v_[0]).sum())] + [float(x) for x in v_[::-1][:12] / v_[0]]
            for mp in a.maps.split(','):
                e = dict(mode=mode, map=mp); o['runs'].append(e)
                try:
                    P = F_ if mp == 'face' else flow.Cell(Y, F_.fo)
                    if mp == 'cell' and P.bad: e['fail'] = 'pivot'; continue
                    d = (yy, m_) if mp != 'cell' else P.leaf((yy, m_)); X, done, inf = loop(Y, M, P, d, f, a.limit, None); er = [LV.Re[i] @ (x @ X[q_] - ref[i]) for i, (q_, x) in enumerate(Y.loc)]; el = np.array([(x * x).sum(0) for x in er]); err = np.sqrt(el.sum(0)) / scale; now = [LV.Re[i] @ (x @ X[q_]) for i, (q_, x) in enumerate(Y.loc)]; first = first or now; e['apart'] = (np.sqrt(np.array([((a_ - b_)**2).sum(0) for a_, b_ in zip(now, first)]).sum(0)) / scale).tolist()
                    if a.restart and mode == 'wet': U3, h3 = truth.solve(Yw, Pw, fw, yt, bs(Yw) @ mm, cut=TH or a.cutref, U0=X); r3 = [LV.Re[i] @ (x @ U3[q_]) for i, (q_, x) in enumerate(Yw.loc)]; gap = lambda A_, B_: (np.sqrt(np.array([((a_ - b_)**2).sum(0) for a_, b_ in zip(A_, B_)]).sum(0)) / scale).tolist(); e['restart'] = dict(hist=h3, to_answer=gap(r3, now), to_first=gap(r3, [LV.Re[i] @ ref[i] for i in range(nl)])); print('restart', c, e['restart']['hist'][-1], ['%.0e' % x for x in e['restart']['to_answer']], ['%.0e' % x for x in e['restart']['to_first']])
                    e.update(loads=names if TH else list(range(6)), steps=done.tolist(), err=err.tolist(), inside=(el[ins].sum(0) / np.maximum(el.sum(0), 1e-300)).tolist(), worst_leaf=[[int(i), float(el[i, k] / el[:, k].sum()), float(LV.vol[i] / LV.h[i]**3), int(LV.k[i])] for k in range(el.shape[1]) for i in [int(el[:, k].argmax())]], sym=symmetry(Y, M, P), **inf)
                    if not TH: U2 = X; E_ = Y.D @ U2; D2 = LV.D0 - f.T @ U2 - U2.T @ f + E_.T @ E_; e['drag'] = D2.tolist()
                except Exception as x: e['fail'] = type(x).__name__ + ' ' + str(x)[:150]; traceback.print_exc()
        except Exception as x: o['runs'].append(dict(mode=mode, map='*', fail=type(x).__name__ + ' ' + str(x)[:200])); traceback.print_exc()
    o['wall'] = time.time() - t0; o['gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; open(a.out, 'a').write(json.dumps(o) + '\n'); print(c, 'T', a.T, 'n', o['n'], 'leaves', nl, 'inside', o['inside'], 'truth', hist[-1], '%.0f s %.1f GiB' % (o['wall'], o['gib']))
    for q in o.get('modes', []): print('  ', q['mode'], 'least sv %.1e' % q['least_sv'], 'cut', q['cut_patches'], 'merge %.1e' % q['merge'], 'short', q['short'], 'inside', q.get('inside_sv', [])[:3], q['stored'], 'face bytes', q['face_bytes'])
    for e in o['runs']: print('  ', e['mode'], e['map'], e.get('fail') or (e['steps'], ['%.0e' % x for x in e['err']], 'in', ['%.2f' % x for x in e['inside']], 'res', ['%.0e' % x for x in e['res']], 'rows', ['%.0e' % x for x in e['rows']], 'sym %.0e' % e['sym'], 'start', ['%.1f' % x for x in e['start']]), flush=True)
for c in a.case:
    try: one(c)
    except Exception as x: traceback.print_exc(); open(a.out, 'a').write(json.dumps(dict(case=c, T=a.T, fail=str(x)[:300])) + '\n')
