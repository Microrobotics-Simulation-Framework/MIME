"""two wedges fixed to the side walls with an opening g between the tips; unit flux from bottom to top.
Start: graph elimination over the wet cells (all three rows of a cell are met by functions of the cell and its parent).
Loop: conjugate gradients in the rows' kernel, additive patches (2x2 and 4x4 cells) with their own rows.   args: seed0 seed1"""
import sys, json, numpy as np, scipy.linalg as sl
from bx import *
def pose(seed, g):
    r = np.random.default_rng(700 + seed); x = 4 + r.uniform(-1.4, 1.4); kind = seed % 3
    y = 4 + (0. if kind == 0 else r.uniform(.05, .45) if kind == 1 else 0.); h1, h2 = r.uniform(.8, 1.9, 2); a = r.uniform(-.3, .3)
    if kind == 2: h1 = h2 = r.uniform(.25, .45)                                       # blunt ends: a short channel over one lattice line
    L = np.array([[-1, y - h1], [x - g / 2, y], [-1, y + h1]]); R = np.array([[9, y - h2], [9, y + h2], [x + g / 2, y]])
    if kind == 2: L = np.array([[-1, y - h1], [x - g / 2, y - h1], [x - g / 2, y + h1], [-1, y + h1]]); R = np.array([[9, y - h2], [9, y + h2], [x + g / 2, y + h2], [x + g / 2, y - h2]])
    return L, R, kind
def flow(x, y): return np.array([0., 6 * (x / 8) * (1 - x / 8) / 8])
def qr_min(A, B, r):
    """least energy c with B c = r, unit-diagonal functions"""
    d = 1 / np.sqrt(np.diag(A)); L = np.linalg.cholesky(A * d[:, None] * d + 0 * A); G = sl.solve_triangular(L, (B * d).T, lower=True)   # B L^-T transposed
    s = np.sqrt((G ** 2).sum(0)); s[s == 0] = 1; Q, R = np.linalg.qr(G / s); y = sl.solve_triangular(R.T, r / s, lower=True)
    return sl.solve_triangular(L.T, Q @ y, lower=False) * d
def facerows(m):
    """net flux through every inner face as a row"""
    T = {}
    for key, f in m.face.items():
        if f.bd: continue
        r = np.zeros(m.ndof); c = 0 if f.ax == 'x' else 1; l = m.leaf[f.bb]
        for d, c1, c2 in l.sc: r[2 * d + c] += f.ws @ (f.w * (pval(c1, 0 * f.s)[0] * pval(c2, f.s)[0] if c == 0 else pval(c1, f.s)[0] * pval(c2, 0 * f.s)[0]))
        if hasattr(f, 'dof'):
            for o in range(2 if m.form[:3] == 'two' else 1): r[f.dof + o] = f.ws @ (f.w * 4 * f.s * (1 - f.s) * ((f.s - f.c) / f.len if o else 1))
        T[key] = r
    return T
def treerows(m, S, T, cap):
    """mean rows of the cells S written as net fluxes through the cuts of a forest of largest capacity (inner faces of S only)"""
    F = sorted([(cap[k], k) for k in T if m.face[k].a in S and m.face[k].bb in S], reverse=True)
    comp = {c: c for c in S}; adj = {c: [] for c in S}
    def root(c):
        while comp[c] != c: c = comp[c]
        return c
    E = []
    for q, k in F:
        a, b = root(m.face[k].a), root(m.face[k].bb)
        if a != b: comp[a] = b; E.append(k); adj[m.face[k].a].append((m.face[k].bb, k)); adj[m.face[k].bb].append((m.face[k].a, k))
    out = []
    for k in E:
        side = {m.face[k].a}; st = [m.face[k].a]
        while st:
            c = st.pop()
            for d, kk in adj[c]:
                if kk != k and d not in side: side.add(d); st.append(d)
        r = 0
        for _, kk in F:
            a, b = m.face[kk].a in side, m.face[kk].bb in side
            if a != b: r = r + (T[kk] if a else -T[kk])
        out.append(r)
    return np.array(out).reshape(len(out), m.ndof)
def solve(m):
    """returns steps, energy error against the direct solve"""
    U = np.zeros(2); m.solve(U); cd = m.c.copy(); n = m.ndof; T = facerows(m); cap = {k: m.face[k].ws @ m.face[k].w for k in T}; mom = np.setdiff1d(np.arange(len(m.B)), np.arange(0, len(m.B), 3)); fix = np.zeros(n, bool); c0 = np.zeros(n)
    for nd, d in m.bnode.items(): c0[2 * d:2 * d + 2] = m.extra(nd[0] / 2, nd[1] / 2); fix[2 * d:2 * d + 2] = True
    A, B = m.A, m.B; g = -B @ c0; fr = np.where(~fix)[0]
    sup = [[] for _ in range(n)]
    for lf, l in m.leaf.items():
        for d, _, _ in l.sc: sup[2 * d].append(lf); sup[2 * d + 1].append(lf)
        for f in l.f:
            if f is not None and hasattr(f, 'dof') and not f.bd:
                for o in range(2 if m.form[:3] == 'two' else 1): sup[f.dof + o].append(lf)
    sup = [set(z) for z in sup]
    # forest of largest capacity (wet length), root = largest cell
    root = max(m.leaf, key=lambda k: (m.leaf[k].wet, k)); par = {root: None}; order = [root]; F = [f for f in m.face.values() if not f.bd]
    while len(par) < len(m.leaf):
        best = None
        for f in F:
            if (f.a in par) != (f.bb in par):
                q = f.ws @ f.w
                if best is None or q > best[0]: best = (q, f)
        if best is None: return dict(stop='two rooms')
        f = best[1]; p, k = (f.a, f.bb) if f.a in par else (f.bb, f.a); par[k] = p; order.append(k)
    c = c0.copy(); r = g.copy(); flux_need = {}
    for k in order[::-1]:
        S = {k} | ({par[k]} if par[k] else set()); I = np.array([d for d in fr if sup[d] <= S]); R = m.lrow[k] + np.arange(3)
        if par[k] is None:
            I = np.array([d for d in fr if sup[d] <= S]); R = R[1:]
        try: x = qr_min(A[np.ix_(I, I)], B[np.ix_(R, I)], r[R])
        except Exception as e: return dict(stop='start fails', why=str(e)[:60], cell=list(map(int, k)), funcs=len(I))
        c[I] += x; r = r - B[:, I] @ x; r[R] = 0 if False else r[R]
    bn = np.maximum(np.sqrt((B[:, fr] ** 2 / np.diag(A)[fr]).sum(1)), 1e-300); rows0 = float(np.abs(r / bn).max()); size = float(np.sqrt(c @ A @ c))
    # reference: direct, rows by cuts, right side = the start's own rows
    Af = A[np.ix_(fr, fr)]; d = 1 / np.sqrt(np.diag(Af)); L = np.linalg.cholesky(Af * d[:, None] * d); C = np.vstack([B[mom], treerows(m, set(m.leaf), T, cap)])[:, fr] * d
    G = sl.solve_triangular(L, C.T, lower=True); G = G / np.sqrt((G ** 2).sum(0)); Q, Rq = np.linalg.qr(G); t = -sl.solve_triangular(L, (A @ c)[fr] * d, lower=True); t -= Q @ (Q.T @ t); t -= Q @ (Q.T @ t)
    lu = cd.copy(); cd = c.copy(); cd[fr] += sl.solve_triangular(L.T, t, lower=False) * d; least = float(np.linalg.svd(Rq, compute_uv=False)[-1])
    # patches
    pat = []
    for w, st in ((2, 1), (4, 2)):
        for i in range(-w + 1, m.N, st):
            for j in range(-w + 1, m.N, st):
                S = {(a, b) for a in range(i, i + w) for b in range(j, j + w)} & set(m.leaf)
                if not S: continue
                I = np.array([d for d in fr if sup[d] <= S], int)
                if len(I) == 0: continue
                R = np.concatenate([m.lrow[k] + np.arange(3) for k in S]); Ai = A[np.ix_(I, I)]; d = 1 / np.sqrt(np.diag(Ai)); Ai = Ai * d[:, None] * d; Bi = np.vstack([B[np.ix_(R[R % 3 > 0], I)], treerows(m, S, T, cap)[:, I]]) * d
                try: L = np.linalg.cholesky(Ai)
                except Exception: return dict(stop='patch factor fails')
                G = sl.solve_triangular(L, Bi.T, lower=True); q = np.sqrt((G ** 2).sum(0)); G = G[:, q > 0] / q[q > 0]
                u, sv, _ = np.linalg.svd(G, full_matrices=False); u = u[:, sv > 1e-10 * sv[0]]
                pat.append((I, d, L, u))
    def prec(r):
        z = np.zeros(n)
        for I, d, L, u in pat:
            t = sl.solve_triangular(L, r[I] * d, lower=True); t -= u @ (u.T @ t); t -= u @ (u.T @ t); z[I] += sl.solve_triangular(L.T, t, lower=False) * d
        return z
    en = lambda e: float(np.sqrt(max(e @ A @ e, 0))); nd = en(cd); r = -A @ c; r[fix] = 0; z = prec(r); p = z.copy(); rz = r @ z; r0 = rz; hist = []
    for it in range(1, 401):
        q = A @ p; q[fix] = 0; a = rz / (p @ q); c += a * p; r -= a * q; z = prec(r); rn = r @ z
        if rn < 0: return dict(stop='breaks', it=it, err=en(c - cd) / nd, rows0=rows0)
        if np.sqrt(rn) < 1e-9 * max(np.sqrt(r0), 1e-6 * nd): break
        p = z + rn / rz * p; rz = rn
    rr = np.abs((B @ (c - c0) - g) / bn).max()
    return dict(stop='ok' if it < 400 else 'no stop', it=it, err=en(c - cd) / nd, rows0=rows0, rows=float(rr), start=size / nd, diss=float(cd @ A @ cd), diss_it=float(c @ A @ c), res=m.res, least=least, lu=en(lu - cd) / nd)
if __name__ == '__main__':
    a0, a1 = int(sys.argv[1]), int(sys.argv[2]); out = open('thr_%d.jsonl' % a0, 'w')
    for seed in range(a0, a1):
        for g in (.3, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            L, R, kind = pose(seed, g); rec = dict(seed=seed, g=g, kind=kind)
            for form in ('none', 'own1', 'two', 'twov'):
                try:
                    m = Model(8, [Body(L), Body(R)], form=form, extra=flow)
                    rec[form] = solve(m)
                    if hasattr(m, 'ff'): rec[form]['nf'] = len(m.ff)
                except Exception as e: rec[form] = dict(stop='error ' + repr(e)[:80])
            out.write(json.dumps(rec) + '\n'); out.flush()
            print(seed, kind, g, {f: (rec[f].get('stop'), rec[f].get('it'), '%.0e' % rec[f].get('err', 9), '%.0e' % rec[f].get('rows0', 9), '%.3g' % rec[f].get('diss', 0)) for f in ('none', 'own1', 'two', 'twov')}, flush=True)
