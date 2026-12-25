"""Steps of conjugate gradients on (velocity, tie flow) with rows held exactly; two or three levels; stars or a polynomial of the diagonal."""
import sys, json, numpy as np, scipy.linalg as la
from geo import *; from one import *; from ev import rect


def pinvh(A, tol=1e-12):
    d = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300)); w, v = np.linalg.eigh(d[:, None] * A * d); k = w > tol * w[-1]
    return lambda r: d[:, None] * (v[:, k] @ ((v[:, k].T @ (d[:, None] * r)) / w[k][:, None]))


class Cyc:
    def __init__(s, f, levels=2, sm='star', deg=5):
        s.pair = sm[:1] == 'q'; sm = 'poly' if s.pair else sm
        G = f.geo; N = G.N; h = G.h; n = 2 * f.n; m = f.B.shape[0]
        Yc = []; yf = []                                           # columns of tie flow, each with unit energy
        for ro, Q in f.Cl:
            w, v = np.linalg.eigh(Q)
            for a in np.where(w > 1e-10 * max(w[-1], 1e-300))[0]:
                c = np.zeros(3 * G.nbit); c[ro] = v[:, a] * np.sqrt(w[a]); Yc.append(c); yf.append(tuple(sorted({G.bcell[r // 3] for r in ro})))
        if f.Dp is not None:
            D = f.Dp.toarray()
            for a in range(len(D)): Yc.append(D[a] * np.sqrt(f.kp[a])); yf.append((G.bcell[int(np.argmax(np.abs(D[a]))) // 3],))
        Y = np.array(Yc).T if Yc else np.zeros((m, 0)); ny = Y.shape[1]
        K = f.K.toarray()
        if f.DU is not None: D = f.DU.toarray(); K = K + D.T @ (f.kU[:, None] * D)
        Tr = np.eye(n)                                 # pairs tied by the depth rule: their common value, and the weaker one's own part, as unknowns
        ow = f.K.diagonal()
        for a, b_, k in sorted(f.ntie, key=lambda z: z[2]) if s.pair else []:
            for c in (0, f.n): A1 = Tr[:, a + c].copy(); A2 = Tr[:, b_ + c].copy(); wa, wb = ow[a + c], ow[b_ + c]; i, j = (a + c, b_ + c) if wa >= wb else (b_ + c, a + c); Tr[:, i] = A1 + A2; Tr[:, j] = A2 if j == b_ + c else A1; ow[i] = wa + wb
        s.Tr = Tr; K = Tr.T @ K @ Tr; K = la.block_diag(K, np.eye(ny)); B = np.hstack([f.B.toarray() @ Tr, Y]); s.scale = d = 1 / np.sqrt(np.diag(K)); K = d[:, None] * K * d; B = B * d
        e = 1 / np.linalg.norm(B, axis=1); B = e[:, None] * B; s.K, s.B = K, B; s.nu = K.shape[0]
        S = pinvh(B @ B.T, 1e-14); s.proj = lambda r: r - B.T @ S(B @ r); s.S = S
        g = -np.r_[d[:n, None] * (Tr.T @ f.KL), np.zeros((ny, 3))]; b = -e[:, None] * f.bL; s.x0 = B.T @ S(b); s.g = g; s.E = np.diag(f.R)
        w, v = np.linalg.eigh(B @ B.T); s.rowmin = float(w[w > 1e-13][0])
        # exact answer in the kernel
        q, r_ = np.linalg.qr(np.c_[B.T]); w_, u_, vt = None, None, None
        U_, sv, _ = np.linalg.svd(B.T, full_matrices=True); r = int((sv > 1e-12).sum()); Z = U_[:, r:]; s.Z = Z; A = Z.T @ K @ Z
        s.xs = s.x0 + Z @ la.solve(A, Z.T @ (g - K @ s.x0), assume_a='pos')
        # coarse functions: weight times coarse Q2, unknowns by connected fluid
        T = G.T; I, J = T[:, 0].astype(int), T[:, 1].astype(int); s.lev = []; Pp = np.eye(f.n)[:, :]; idx = None
        for l in range(1, levels):
            c = 2 ** l; Nc = N // c; lab = {}; bycell = {}
            for t, (i, j) in enumerate(G.cell): bycell.setdefault((i // c, j // c), []).append(t)
            dc = np.zeros((len(T), 9), int); cnt = 0; nodes = []
            for ni in range(2 * Nc + 1):
                for nj in range(2 * Nc + 1):
                    cs = [(a, b_) for a in {(ni - 1) // 2, ni // 2} for b_ in {(nj - 1) // 2, nj // 2} if 0 <= a < Nc and 0 <= b_ < Nc and 0 <= ni - 2 * a <= 2 and 0 <= nj - 2 * b_ <= 2]
                    ts = [t for z in cs for t in bycell.get(z, [])]
                    if not ts: continue
                    u = {t: k for k, t in enumerate(ts)}; q = UF(len(ts))
                    if f.o['split']:
                        for t in ts:
                            for r2, _ in G.nb[t]:
                                if r2 in u: q.u(u[t], u[r2])
                    rt = {}
                    for t in ts: dc[t, (ni - 2 * (I[t] // c)) * 3 + nj - 2 * (J[t] // c)] = cnt + rt.setdefault(q.f(u[t]) if f.o['split'] else 0, len(rt))
                    nodes += [(ni, nj)] * len(rt); cnt += len(rt)
            P = np.zeros((f.n, cnt))
            for t in range(len(T)):
                for a in range(3):
                    for b_ in range(3):
                        X = ((I[t] + a / 2) / c) - I[t] // c; V = ((J[t] + b_ / 2) / c) - J[t] // c
                        P[f.dof[t, 3 * a + b_]] = 0; P[f.dof[t, 3 * a + b_], dc[t]] = np.outer(q2(X)[0], q2(V)[0]).ravel()
            PP = np.linalg.solve(Tr, la.block_diag(P, P)) / d[:n, None]; PP = np.vstack([PP, np.zeros((ny, 2 * cnt))]); PP = s.proj(PP); A2 = PP.T @ K @ PP
            lv = dict(P=PP, A=A2, n=cnt, nodes=nodes)
            if l < levels - 1:
                lv['st'] = []
                for vi in range(Nc + 1):
                    for vj in range(Nc + 1):
                        ix = [k for k, (a, b_) in enumerate(nodes) if abs(a - 2 * vi) <= 1 and abs(b_ - 2 * vj) <= 1]
                        if ix: ix = np.array(ix + [k + cnt for k in ix]); lv['st'].append((ix, pinvh(A2[np.ix_(ix, ix)])))
            else: lv['inv'] = pinvh(A2)
            s.lev.append(lv)
        # fine smoother
        s.sm = sm; s.deg = deg
        if sm == 'star':
            s.st = []; nd = f.node; nb_ = f.n - G.nbit if f.o['bub'] else f.n; keep = np.ones(s.nu, bool); s.stored = 0
            nodeat = {}
            for k, (a, b_, _) in enumerate(nd): nodeat.setdefault((a, b_), []).append(k)
            for vi in range(N + 1):
                for vj in range(N + 1):
                    ce = {(a, b_) for a in (vi - 1, vi) for b_ in (vj - 1, vj)}
                    ix = [k for a in range(2 * vi - 1, 2 * vi + 2) for b_ in range(2 * vj - 1, 2 * vj + 2) for k in nodeat.get((a, b_), [])]
                    if not ix: continue
                    if f.o['bub']: ix += [nb_ + z for z in range(G.nbit) if G.bcell[z] in ce]
                    ix = ix + [k + f.n for k in ix] + [n + k for k, cs in enumerate(yf) if set(cs) <= ce]; ix = np.array(ix)
                    Bl = B[:, ix]; ro = np.abs(Bl).max(1) > 0; Bl = Bl[ro]; Bl = Bl / np.linalg.norm(Bl, axis=1)[:, None]
                    _, sv, vt = np.linalg.svd(Bl); r = int((sv > 1e-9).sum()); Zl = vt[r:].T
                    if Zl.shape[1]: s.st.append((ix, Zl, pinvh(Zl.T @ K[np.ix_(ix, ix)] @ Zl))); s.stored += Zl.shape[1] * (Zl.shape[1] + 1) // 2
        else:
            x = np.random.default_rng(0).normal(size=(s.nu, 1))
            for _ in range(60): x = s.proj(K @ s.proj(x)); lm = np.linalg.norm(x); x /= lm
            s.lm = 1.05 * lm; s.stored = s.nu

    def smooth(s, x, r, rev):
        K = s.K
        if s.sm == 'star':
            for ix, Z, inv in (s.st[::-1] if rev else s.st):
                d = Z @ inv(Z.T @ (r[ix] - K[ix] @ x)); x[ix] += d
            return x
        a, b = s.lm / 10, s.lm; th, de = (a + b) / 2, (b - a) / 2; sig = th / de; rho = 1 / sig; res = s.proj(r - K @ x); p = res / th   # Chebyshev on the projected unit diagonal
        for k in range(s.deg):
            x = x + p
            if k == s.deg - 1: break
            res = s.proj(r - K @ x); rn = 1 / (2 * sig - rho); p = rn * rho * p + 2 * rn / de * res; rho = rn
        return x

    def coarse(s, l, r):
        lv = s.lev[l]
        if 'inv' in lv: return lv['inv'](r)
        A = lv['A']; x = np.zeros_like(r)
        for ix, inv in lv['st']: x[ix] += inv(r[ix] - A[ix] @ x)
        nx = s.lev[l + 1]
        if 'T' not in nx: nx['T'] = np.linalg.lstsq(lv['P'], nx['P'], rcond=1e-12)[0]
        x = x + nx['T'] @ s.coarse(l + 1, nx['T'].T @ (r - A @ x))
        for ix, inv in lv['st'][::-1]: x[ix] += inv(r[ix] - A[ix] @ x)
        return x

    def prec(s, r):
        x = s.smooth(np.zeros_like(r), r, False); P = s.lev[0]['P']; x = x + P @ s.coarse(0, P.T @ (r - s.K @ x)); return s.smooth(x, r, True)

    def solve(s, mode=0, tol=1e-6, mx=120):
        K = s.K; x = s.x0[:, [mode]].copy(); xs = s.xs[:, [mode]]; en = np.sqrt(abs(s.E[mode])); r = s.proj(s.g[:, [mode]] - K @ x); z = s.prec(r); p = z; rz = (r.T @ z).item(); al, be = [], []; hist = []
        for k in range(mx):
            q = K @ p; a = rz / (p.T @ q).item(); x = x + a * p; r = s.proj(r - a * q); e = x - xs; hist.append(float(np.sqrt(abs((e.T @ (K @ e)).item())) / en))
            z = s.prec(r); rn = (r.T @ z).item(); al.append(a); be.append(rn / rz); 
            if hist[-1] < tol: break
            p = z + rn / rz * p; rz = rn
        m = len(al); T = np.zeros((m, m))
        for i in range(m):
            T[i, i] = 1 / al[i] + (be[i - 1] / al[i - 1] if i else 0)
            if i < m - 1: T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
        w = np.linalg.eigvalsh(T); return (m if hist[-1] < tol else -1), float(w[0]), float(w[-1])


def scene(kind, e, sl, N, sd=0):
    h = 1 / N; j = 2 * (N // 8) + (1 if 'odd' in kind else 0)
    if kind[:5] == 'layer':
        y = j * h - e * h; return [(0, np.array([[-.1, -.1], [1.1, -.1], [1.1, y + .6 * sl], [-.1, y - .6 * sl]])), (1, disc((.47, .62), .15))], 1
    if kind == 'block':                                     # an aligned block with slivers at its four sides
        a = 3 * N // 8 * h; b = 5 * N // 8 * h; q = e * h; return [(1, rect(a + q, b - q, a + q, b - q))], 1
    if kind == 'film':                                      # disc over a wall
        y = j * h - .37 * h; return [(0, rect(-.1, 1.1, -.1, y)), (1, disc((.47, y + e * h + .15), .15))], 1
    if kind == 'throat':                                    # piston with a slit between blunt ends
        y0 = (N // 2 + .4) * h; x = .47; return [(1, rect(-.0, x - e * h / 2, y0, y0 + .3 * h)), (1, rect(x + e * h / 2, 1., y0, y0 + .3 * h))], 1
    if kind == 'wedge':
        y0 = (N // 2 + .4) * h; x = .47; W = .25; return [(1, np.array([[0, y0 - W / 3], [x - e * h / 2, y0], [0, y0 + W / 3]])), (1, np.array([[1, y0 - W / 3], [1, y0 + W / 3], [x + e * h / 2, y0]]))], 1
    if kind == 'cut':
        p = box((0, 0), .27, .2, .7 + .1 * sd); t = p[np.argmin(p[:, 1])]; return [(1, p - t + [(N // 2 + .4) * h, (N // 4 + 1) * h - e * h])], 1
    if kind == 'pose':
        from acc import pose
        return [(1, pose(('disc', 'box', 'plate')[sd % 3], sd)[1])], 1


if __name__ == '__main__':
    out, N, kind, es, sls, fms, sms = sys.argv[1:8]; N = int(N); res = []
    for sl in map(float, sls.split(',')):
        for e in map(float, es.split(',')):
            b, mov = scene(kind, e, sl, N, int(sl) if kind in ('pose', 'cut') else 0)
            for fm in fms.split(','):
                f = run(N, b, fm, mov=mov, nq=8)
                for sm in sms.split(','):
                    lv = int(sm[-1]); 
                    try: c = Cyc(f, lv, sm[:-1]); r = c.solve(1); row = dict(steps=r[0], lmin=r[1], lmax=r[2], n=c.nu, stored=c.stored, rowmin=c.rowmin)
                    except (np.linalg.LinAlgError, ZeroDivisionError) as x: row = dict(steps=-9, lmin=0, lmax=0, n=0, stored=0, rowmin=0)
                    row.update(kind=kind, N=N, e=e, sl=sl, form=fm, sm=sm, R=float(f.R[1, 1]), res=float(f.res)); res.append(row)
                    print(kind, N, e, sl, fm, sm, 'steps', row['steps'], 'least %.1e largest %.2f' % (row['lmin'], row['lmax']), 'n', row['n'], 'stored', row['stored'], 'rows %.1e' % row['rowmin'], 'F %.6e' % row['R'], flush=True)
            json.dump(res, open(out, 'w'))
