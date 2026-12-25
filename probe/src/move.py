"""move.py out.jsonl fam:i shift .. : what of a tile's numbers survives a small move of the body
number: largest (energy of a piece) / (tile energy) once the selected functions are taken out; value: least value of the tile's cycle once its slow vectors are out"""
import sys, json, time, numpy as np, scipy.linalg as sl, scipy.sparse as sp, scipy.sparse.linalg as ss
import cnt, rigs, score
TAU, LAM = score.TAU, score.LAM

def pencil(s, t):
    """roots A1 (tile energy, corners and fluxes free) and A2 (energy of the pieces) on the tile's face values, columns as s.sel[t]"""
    T = s.T[t]; r = s.rr(T['cs']); Rr = s.R[r]; F = T['F']; tc = s.l.closing(s.rw(T['cs']))[0]; Gr = s.G[s.rw(T['cs'])]
    fa = lambda k: s.fc[k]
    Wa = Rr[:, F] @ T['Ha']; Wb = Rr[:, F] @ T['Hb']; nc = len(T['co']); Wb[:, :nc] += Rr[:, T['co']].toarray(); p = nc; cr = [tc @ Gr[:, T['co']].toarray()]
    for k, (a, b) in zip(T['fs'], T['ia']): Wa[:, a:b] += Rr[:, fa(k)] @ s.Z[k]; q = s.Qb[k]; Wb[:, p:p + q.shape[1]] += Rr[:, fa(k)] @ q; cr.append((tc @ Gr[:, fa(k)].toarray()) @ q); p += q.shape[1]
    cr = np.hstack(cr); _, sv, Vt = np.linalg.svd(cr); Nt = Vt[int((sv > 1e-10 * sv[0]).sum()):].T; Wn = Wb @ Nt; Wn = Wn / np.maximum(np.linalg.norm(Wn, axis=0), 1e-300); q, d, _ = np.linalg.svd(Wn, full_matrices=False); q = q[:, d > 1e-12 * d[0]]; A1 = Wa - q @ (q.T @ Wa); A1 -= q @ (q.T @ A1)
    So = [Wa]
    for k, (a, b) in zip(T['fs'], T['ia']): o = k[0] if k[1] == t else k[1]; W = s.S[k, o]['W']; Z = np.zeros((len(W), T['na'])); Z[:, a:b] = W; So.append(Z)
    A2 = np.vstack([.5 * np.linalg.qr(np.vstack(So), mode='r'), np.sqrt(TAU / (TAU - 1)) * np.linalg.qr(Rr[:, F] @ T['z'], mode='r')]); return np.linalg.qr(A1, mode='r'), A2

def left(A1, A2, S):
    """numbers left when span S is taken out by the tile energy; trace and row-sum bounds of the same matrix"""
    U, d, Vt = np.linalg.svd(A1); k = d > 1e-11 * d[0]; B = Vt[k].T / d[k]; J = np.diag(d[k]) @ Vt[k] @ S if S.shape[1] else np.zeros((k.sum(), 0)); q = sl.qr(J)[0][:, np.linalg.matrix_rank(J) if J.size else 0:]; C = A2 @ (B @ q); M = C.T @ C; w = np.linalg.eigvalsh(M)[::-1]
    return w, float(np.trace(M)), float(abs(M).sum(1).max()), int((~k).sum())

def lookm(s, t, c, X):
    """the cycle's matrix on the patch (as cnt.look) -> its eigenvalues, and the least value left when span X is taken out"""
    T = s.T[t]; cells = np.array(T['cells']); allu = np.unique(np.concatenate([s.l.cols[a] for a in cells])); pos = np.full(s.n, -1); pos[allu] = np.arange(len(allu)); st = [s.S[k, k[0] if k[1] == t else k[1]] for k in T['fs']]
    P = [np.zeros((len(allu), T['Y'].shape[1]))] + [np.zeros((len(allu), q['Y'].shape[1])) for q in st] + [np.zeros((len(allu), T['Li'].shape[1]))]; P[0][pos[T['F']]] = T['Y']
    for i, q in enumerate(st): P[i + 1][pos[q['F']]] = q['Y']
    for u, v in s.lift(t, T['Li']): P[-1][pos[u]] = v
    P = np.hstack(P); R = s.R[s.rr(cells)][:, allu]; AP = R.T @ (R @ P); m = P.shape[1]; g = np.zeros((m, m))
    for a in range(0, m, 256): r = np.zeros((s.n, min(256, m - a))); r[allu] = AP[:, a:a + 256]; u, v = c.solve(r, 1); x = np.zeros((s.n, v.shape[1])); x[u] = v; g[:, a:a + 256] = AP.T @ x[allu]
    w, Q = np.linalg.eigh((g + g.T) / 2); o = [None, None]
    if X is not None:
        J = AP.T @ X[allu]; rk = np.linalg.matrix_rank(J) if J.size else 0; q = sl.qr(J)[0][:, rk:] if J.size else np.eye(m); H = (q.T @ Q) / np.sqrt(np.maximum(w, 1e-14)); v = 1 / np.linalg.eigvalsh(H @ H.T); o = [float(v.min()), int((v < LAM).sum())]
    k = w < LAM; Xn = np.zeros((s.n, int(k.sum()))); Xn[allu] = P @ Q[:, k]; return w, o, Xn

def leafwise(s0, s1):
    """for a leaf in both poses with the same functions: least and largest energy ratio, change of its rows in its own energy; else None"""
    d0, d1 = s0.dc, s1.dc; out = {}; k0, k1 = d0.keys, d1.keys
    for I, i in d0.leafid.items():
        j = d1.leafid.get(I)
        if j is None: continue
        c0, c1 = d0.cols[i], d1.cols[j]
        if len(c0) != len(c1) or [k0[a // 3] for a in c0[::3]] != [k1[a // 3] for a in c1[::3]]: continue
        D0, D1 = d0.D[i], d1.D[j]; sc = np.linalg.norm(D0, axis=0); U, w, Vt = np.linalg.svd(D0 / sc, full_matrices=False)
        if w[-1] < 1e-9 * w[0]: continue
        Ri = (Vt.T / w) / sc[:, None]; sv = np.linalg.svd(D1 @ Ri, compute_uv=False); B0 = d0.B[i]; q0 = np.linalg.svd(B0 @ Ri, compute_uv=False); out[I] = (float(sv[-1]**2), float(sv[0]**2), float(np.linalg.norm((d1.B[j] - B0) @ Ri, 2) / q0[-1]))
    return out

def carry(s0, s1, t, V, faces=True):
    """face values (or whole vectors) of pose 0 written in pose 1 by the names of the functions"""
    ix = {k: i for i, k in enumerate(s1.dc.keys)}; mp = np.array([ix.get(k, -1) for k in s0.dc.keys]); mp3 = np.where(np.repeat(mp, 3) >= 0, 3 * np.repeat(mp, 3) + np.tile(np.arange(3), len(mp)), -1); W = np.zeros((s1.n, V.shape[1])); ok = mp3 >= 0
    if faces:
        x = np.zeros((s0.n, V.shape[1])); T = s0.T[t]
        for k, (a, b) in zip(T['fs'], T['ia']): x[s0.fc[k]] = s0.Z[k] @ V[a:b]
        W[mp3[ok]] = (x.T * s0.sc).T[ok]; W = (W.T / s1.sc).T; T = s1.T[t]; return np.vstack([s1.Z[k].T @ W[s1.fc[k]] for k in T['fs']])
    W[mp3[ok]] = (V.T * s0.sc).T[ok]; return (W.T / s1.sc).T

def flops(s, t):
    """arithmetic of one sparse factor of a tile's inner system (rows included), and of its face matrix"""
    T = s.T[t]; F = T['F']; r = s.rr(T['cs']); R = s.R[r][:, F]; G = s.Gn[s.rw(T['cs'])][:, F]; M = sp.bmat([[R.T @ R + 1e-12 * sp.identity(len(F)), G.T], [G, -1e-6 * sp.identity(G.shape[0])]]).tocsc()
    lu = ss.splu(M, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); c = np.diff(lu.L.indptr).astype(float); return dict(n=len(F), rows=G.shape[0], nnzL=float(c.sum()), factor=float((c**2).sum()), face=int(T['na']), solves=float(4 * c.sum() * T['na']))

def go(out, cid, shifts, cyc=True):
    t0 = time.time(); fam, i = cid.split(':'); rig, pl, H, words = rigs.scene(fam, i); s0 = score.setup(rig, pl, H); r = np.random.default_rng([rigs.SEED, 5, int(i)]); d = r.standard_normal(3); d /= np.linalg.norm(d); o = dict(case=cid, words=words, dir=d.tolist(), leaves=s0.nl, n=s0.n, poses=[])
    o['flops'] = flops(s0, s0.mid); X0 = []
    if cyc: c0 = [cnt.Cyc(s0, T['cells']) for T in s0.T]; X0 = [lookm(s0, t, c, None)[2] for t, c in enumerate(c0)]; o['cycle_work'] = cnt.Cyc(s0, range(s0.nl)).work; del c0
    tid0 = {k: j for j, k in enumerate(s0.txy)}; print(cid, words, round(time.time() - t0), flush=True)
    for h in shifts:
        rig, pl, H, _ = rigs.scene(fam, i); s1 = score.setup(rigs.move(rig, h * d), pl, H); lw = leafwise(s0, s1); P = dict(shift=h, tiles=[])
        cut = lambda s, c: s.dc.leaves[c].vol < 1 - 1e-12
        for t, k in enumerate(s1.txy):
            j = tid0[k]; cs = s1.T[t]['cs']; ce = s1.T[t]['cells']; lf = s1.dc.leaves; near = [lw.get((lf[c].k, lf[c].I)) for c in ce]; same = all(v is not None for v in near); A1, A2 = pencil(s1, t); own = left(A1, A2, s1.sel[t]); S = carry(s0, s1, j, s0.sel[j]); w, tr, rs, nul = left(A1, A2, S); allw = left(A1, A2, np.zeros((s1.T[t]['na'], 0)))
            q = dict(tile=k, cut=sum(cut(s1, c) for c in cs), same=same, a=min((v[0] for v in near if v), default=None), b=max((v[1] for v in near if v), default=None), e=max((v[2] for v in near if v), default=None), lost=sum(v is None for v in near), nsel=int(s1.sel[t].shape[1]), nsel0=int(s0.sel[j].shape[1]), own=float(own[0][0]), all_max=float(allw[0][0]), all_trace=allw[1], carried=float(w[0]), more=int((w > TAU).sum()), trace=tr, rowsum=rs, own_trace=own[1], own_rowsum=own[2], nul=nul, na=int(s1.T[t]['na']))
            if cyc: c = cnt.Cyc(s1, s1.T[t]['cells']); v, (lc, mc), _ = lookm(s1, t, c, carry(s0, s1, j, X0[j], False)); q.update(cyc=float(v[0]), slow=int((v < LAM).sum()), slow0=X0[j].shape[1], cyc_carried=lc, cyc_more=mc)
            P['tiles'].append(q)
        T = P['tiles']; tm = max(max(q['carried'] for q in T), 1.); lm = min(q.get('cyc_carried', 1.) for q in T); P.update(steps_exact=cnt.steps(1 / tm, 4), steps_cycle=cnt.steps(lm / tm, 4), num=tm, val=lm); o['poses'].append(P)
        print(h, 'number', tm, 'value', lm, 'steps', P['steps_exact'], P['steps_cycle'], 'more', sum(q['more'] for q in T), sum(q.get('cyc_more', 0) for q in T), 'same', sum(q['same'] for q in T), round(time.time() - t0), flush=True)
    open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')

if __name__ == '__main__':
    sh = [float(a) for a in sys.argv[2:] if ':' not in a]
    for c in [a for a in sys.argv[2:] if ':' in a]:
        try: go(sys.argv[1], c, sh)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
