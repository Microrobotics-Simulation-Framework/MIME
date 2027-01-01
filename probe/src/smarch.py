"""A soft round body (fluid K times stiffer, own density) pushed along a wall from rest, in water with inertia: its skin corners go with its own flow, every cell is split anew. Carried by the skew rule (two inner times, one pass),
then the friction solve. Rates of the functions at fixed places: differences of the whole moved layout. Books of the ordinary energy."""
import numpy as np, sys, time, json
from scipy.linalg import lu_factor, lu_solve
from at3 import J, I3, LC, h5
from soft import Shape, SoftBody, SoftScene
from march import full
from wf import WF, EDGE, SUB
import chol
class Moved:
    """a layout made from skin corners, normals, inner corners and a middle"""
    def __init__(s, b0, c, skin, nr, inn):
        s.__dict__.update({k: v for k, v in b0.__dict__.items() if k not in ('w', 'q', 'skin', 'c')}); nv = len(skin); s.c = c; s.skin = skin; s.nr = nr; s.inn = inn
        P = np.concatenate([skin + d * nr for d in s.lev] + [inn]); s.w = WF(c + P, b0.w.T); nl = len(s.lev); q = np.zeros(s.nT); npt = nl * nv
        for l, d in enumerate(s.lev): i = np.arange(nv) + l * nv; q[4 * i] = d; q[4 * i[:, None] + 1 + np.arange(3)] = nr
        nP = len(P); ue = s.ue; ok = (ue < npt).all(1); g = np.zeros((len(ue), 3)); g[ok] = nr[ue[ok, 0] % nv] + nr[ue[ok, 1] % nv]; g[ok] /= np.linalg.norm(g[ok], axis=1)[:, None]
        d = P[ue[:, 1]] - P[ue[:, 0]]; th = d / np.linalg.norm(d, axis=1)[:, None]; ref = np.eye(3)[np.argmin(np.abs(th), 1)]; n1 = np.cross(th, ref); n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 = np.cross(th, n1)
        q[4 * nP::2] = (g * n1).sum(1); q[4 * nP + 1::2] = (g * n2).sum(1); s.q = q
    way_at = SoftBody.way_at; dist2 = SoftBody.dist2; ray = lambda s, d: 1.
class SM(SoftScene):
    fixed = False
    def points_f(s, *a, **k):
        if not s.fixed: return super().points_f(*a, **k)
        b = s.B[0]; gx, gw = np.polynomial.legendre.leggauss(s.dq[3])
        if not hasattr(s, 'lay0'):                           # triangles kept as shares of each facet's corners: the same points of every facet for ever
            hm, k1, k2 = s.dq[:3]; Y = b.skin / np.linalg.norm(b.skin, axis=1)[:, None]; dl = (2 * s.gap) ** .5; s.lay0 = []; e = np.array([0, 0, -1.]); a_, b_, wa, wb = .445948490915965, .091576213509771, .223381589678011, .109951743655322
            s.tr = np.array([[a_, a_, 1 - 2 * a_], [a_, 1 - 2 * a_, a_], [1 - 2 * a_, a_, a_], [b_, b_, 1 - 2 * b_], [b_, 1 - 2 * b_, b_], [1 - 2 * b_, b_, b_]]); s.tw = np.array([wa] * 3 + [wb] * 3)
            for f in b.F:
                m = np.ones(3) / 3; st = [np.array([I3[i], I3[(i + 1) % 3], m]) for i in range(3)]
                while st:
                    L = st.pop(); v = L @ Y[f]; m = v.sum(0); m /= np.linalg.norm(m); u = v / np.linalg.norm(v, axis=1)[:, None]; h = max(np.linalg.norm(u[i] - u[(i + 1) % 3]) for i in range(3)); th = max(np.arccos(np.clip(m @ e, -1, 1)) - .4 * h, 0)
                    if h > min(hm, max(k1 * dl, k2 * th)): q = [.5 * (L[i] + L[(i + 1) % 3]) for i in range(3)]; st += [np.array([L[0], q[0], q[2]]), np.array([q[0], L[1], q[1]]), np.array([q[2], q[1], L[2]]), np.array(q)]; continue
                    s.lay0.append((f, L))
        Y = b.skin / np.linalg.norm(b.skin, axis=1)[:, None]; out = []
        for f, L in s.lay0:
            v = L @ Y[f]; n = np.cross(v[1] - v[0], v[2] - v[0]) / 2
            for t, w in zip(s.tr, s.tw): x = t @ v; r = np.linalg.norm(x); out.append(s.ray(b, [], x / r, gx, gw, w * abs(n @ x) / r ** 3, s.far))
        s.rays = len(out); return tuple(np.concatenate([o[i] for o in out]) for i in range(3))
    def fields(s, x, tt, b, ins):
        n = len(x); L = []
        if ins: t, u = tt // 12, tt % 12; N, G, H = b.w.eval(t, u, x); U, dU = full(H, G); return [(np.arange(n), (4 + k) * b.nT + b.w.dof[t], U[:, :, k], dU[:, :, k]) for k in range(3)]
        s.b = b; w, g, w0 = s.weights2(x, tt); mul = lambda al, N, G, H: (al.v[:, None, None] * G + al.g[:, None, :] * N[:, :, None], al.v[:, None, None, None] * H + (al.g[:, None, :, None] * G[:, :, None, :]) + (al.g[:, None, None, :] * G[:, :, :, None]) + al.h[:, None] * N[:, :, None, None]); m = np.nonzero(tt >= 0)[0]
        if len(m):
            t, u = tt[m] // 12, tt[m] % 12; N, G, H = b.w.eval(t, u, x[m]); sub = lambda q: J(q.v[m], q.g[m], q.h[m]); id = b.w.dof[t]; g1, h1 = mul(sub(w), N, G, H); U, dU = full(h1, g1); L += [(m, (4 + k) * b.nT + id, U[:, :, k], dU[:, :, k]) for k in range(3)]
            g1, h1 = mul(sub(g), N, G, H); U, dU = full(h1, g1); L += [(m, k * b.nT + id, U[:, :, k], dU[:, :, k]) for k in range(3)]
        m = s.rm; N, G, H, id = s.R.eval(x[m], s.R.cell(x[m])); g1, h1 = mul(J(w0.v[m], w0.g[m], w0.h[m]), N, G, H); U, dU = full(h1, g1); L += [(m, s.or_ + k * s.R.ndof + id, U[:, :, k], dU[:, :, k]) for k in range(3)]; return L
    def setup(s):
        b = s.b; ok = np.zeros(s.N, bool); d = np.unique(b.w.dof); dc = np.unique(b.w.dof[:b.ncoat])
        for k in range(3): ok[(4 + k) * b.nT + d] = True; ok[k * b.nT + dc] = True; ok[s.or_ + k * s.R.ndof:s.or_ + (k + 1) * s.R.ndof] = s.R.free
        s.cols = np.nonzero(ok)[0]; s.new = -np.ones(s.N, int); s.new[s.cols] = np.arange(len(s.cols)); s.n = len(s.cols)
    def sums(s, b, want='MK', bp=None, bm=None, h=1., amounts=None, chunk=2200):
        s.b = b; s.B = [b]
        if getattr(s, 'pk', None) is not b: s.pts = s.points_f(*s.dq, axis=[0, 0, -1.], deg=s.deg, far=s.far); s.pk = b
        X, W, TT = s.pts; c = s.R.cell(X); blk = (c[:, 0] // 2) * 400 + (c[:, 1] // 2) * 20 + c[:, 2] // 2; assert (TT[TT[:, 1] == 1, 0] >= 0).all(); blk = np.where(TT[:, 1] == 1, -2 - TT[:, 0] // 12 // 24, blk); key = np.lexsort([np.maximum(TT[:, 0], 0), blk]); X, W, TT, blk = X[key], W[key], TT[key], blk[key]
        cuts = np.concatenate([[0], np.nonzero(np.diff(blk))[0] + 1, [len(X)]]); out = {a: np.zeros((s.n, s.n)) for a in want}; s.f = np.zeros((s.n, 6)); s.V = 0.; s.npt = len(X)
        for p0, q0 in zip(cuts[:-1], cuts[1:]):
            k = max(1, int(np.ceil((q0 - p0) / chunk))); e = np.linspace(p0, q0, k + 1).astype(int)
            for p, q in zip(e[:-1], e[1:]):
                x, tt, r, ins = X[p:q], TT[p:q, 0], np.sqrt(W[p:q]), bool(TT[p, 1]); rho, mu = (s.rb, s.Kb) if ins else (s.rho, 1.)
                if not ins: s.b = b; w0 = s.weights2(x, tt)[2]; s.rm = np.nonzero((np.abs(w0.v) + np.abs(w0.g).sum(1)) > 0)[0]
                L = s.fields(x, tt, b, ins); cols = np.unique(np.concatenate([np.unique(l[1]) for l in L])); cols = cols[s.new[cols] >= 0]; loc = -np.ones(s.N, int); loc[cols] = np.arange(len(cols)); j = s.new[cols]; nc = len(cols); ij = np.ix_(j, j)
                def put(comps, L):
                    B = np.zeros((len(comps), q - p, nc + 1))
                    for l in L:
                        for a, f in enumerate(comps): B[a][l[0][:, None], loc[l[1]]] = f(l) * r[l[0], None]
                    return B[:, :, :-1]
                spd = [lambda l, i=i: l[2][:, :, i] for i in range(3)]; BU = put(spd, L); BUr = BU.reshape(-1, nc)
                if ins:
                    O = np.zeros((3, q - p, 6)); O[0, :, 0] = O[1, :, 1] = O[2, :, 2] = 1; rr = x - b.c
                    for m in range(3): O[:, :, 3 + m] = np.cross(I3[m], rr).T
                    s.f[j] += np.einsum('inm,ing->mg', BU, O * r[None, :, None]); s.V += W[p:q].sum()
                if 'M' in want: out['M'][ij] += BUr.T @ BUr * rho
                if 'K' in want: BE = put([lambda l, i=i: 2 ** .5 * l[3][:, :, i, i] for i in range(3)] + [lambda l, a=a, c=c: l[3][:, :, a, c] + l[3][:, :, c, a] for a, c in ((1, 2), (0, 2), (0, 1))], L).reshape(-1, nc); out['K'][ij] += BE.T @ BE * mu
                if 'N' in want:
                    cv = np.einsum('inm,m->ni', BU, amounts[j]) / r[:, None]; BA = put([lambda l, i=i: np.einsum('nml,nl->nm', l[3][:, :, i], cv[l[0]]) for i in range(3)], L)
                    BA = BA + (put(spd, s.fields(x, tt, bp, ins)) - put(spd, s.fields(x, tt, bm, ins))) / (2 * h); s.b = b; out['N'][ij] += BUr.T @ BA.reshape(-1, nc) * rho
        return out
def corners(s, b, x):
    """speeds and mean speed slopes at the corners from the matter's table"""
    a = np.zeros(s.N); a[s.cols] = x; nT = b.nT; nP = len(b.w.P); A1 = np.stack([np.stack([a[(4 + c) * nT + 4 * np.arange(nP) + 1 + d] for d in range(3)], 1) for c in range(3)], 1); V = np.einsum('ijk,nkj->ni', LC, A1); G = np.zeros((nP, 3, 3)); cnt = np.zeros(nP); T = np.arange(b.ncoat, len(b.w.T))
    for u, S in enumerate(SUB):
        for loc in range(4):
            q = T[[loc in S] * len(T)] if loc in S else []
            if len(q): N, g, H = b.w.eval(q, np.full(len(q), u), b.w.X[q][:, loc]); _, dU = full(H, g); d = b.w.dof[q]; g1 = sum(np.einsum('nmil,nm->nil', dU[:, :, k], a[(4 + k) * nT + d]) for k in range(3)); np.add.at(G, b.w.T[q, loc], g1); np.add.at(cnt, b.w.T[q, loc], 1)
    return V, G / np.maximum(cnt, 1)[:, None, None]
def run(p, save=None):
    t0 = time.time(); g = p['gap']; c0 = np.array([0, 0, 1 + g]); b0 = SoftBody(c0, Shape((1, 1, 1)), p['K'], n=p.get('n', 2), layers=p.get('lay', []), inner=p.get('inner', [.5]), way='table', sides='mean', turn=1); nv = len(b0.skin); nl = len(b0.lev); P0 = b0.w.P - c0
    E = np.array([[b0.w.T[t][list(e)] for e in EDGE] for t in range(len(b0.w.T))]).reshape(-1, 2); b0.ue = np.unique(E, axis=0); b = Moved(b0, c0, P0[:nv], (P0[nv:2 * nv] - P0[:nv]) / b0.lev[1], P0[nl * nv:])
    S = SM(b, True, H=p.get('H', .6), L=p.get('L', 5.), gr=p.get('gr', 1.7), rb=[[-1.8, -1.8], [1.8, 1.8]]); S.gap = g; S.rho = p['rho']; S.rb = p.get('rhob', p['rho']); S.Kb = p['K']; S.deg = p.get('deg', 4); S.far = p.get('far', 1.7); S.dq = (p.get('hm', .7), .6, .5, p.get('nr', 3)); S.setup(); S.fixed = bool(p.get('fixed', 0)); n = S.n; eps = p.get('eps', 1e-6); dt = p['dt']; push = np.array(p['push'], float); rows = []
    A = S.sums(b); M0 = A['M']; dM, dK = np.diag(M0).copy(), np.diag(A['K']).copy(); pos = dM > 0; fl = np.median(dM[pos]) * 1e-3; wM = eps * np.maximum(dM, fl); wK = eps * np.maximum(dK / np.where(S.cols < S.or_, 1, 1), np.median(dK[pos]) * 1e-3); i = np.arange(n); hold = lambda A, d: (A.__setitem__((i, i), A[i, i] + d), A)[1]; hold(M0, wM); x0 = np.zeros(n); V0 = S.V; print('unknowns', n, 'points', S.npt, '%.0f s' % (time.time() - t0), flush=True)
    for k in range(p['steps']):
        V, G = corners(S, b, x0); nrm = np.linalg.solve(np.eye(3) + dt * G[:nv].transpose(0, 2, 1), b.nr[..., None])[..., 0]; nrm /= np.linalg.norm(nrm, axis=1)[:, None]; Vs, Vi = V[:nv], V[nl * nv:]; vc = Vs.mean(0)
        lay = lambda s: Moved(b0, b.c + s * dt * vc, b.skin + s * dt * (Vs - vc), (lambda m: m / np.linalg.norm(m, axis=1)[:, None])(b.nr + s * (nrm - b.nr)), b.inn + s * dt * (Vi - vc)); b1 = lay(1.); y = x0; st1 = 0.; A1 = S.sums(b1); M1, K1, f = hold(A1['M'], wM), hold(A1['K'], wK), S.f @ push; Vol = S.V
        if k:
            Aaa, Aab, Aba, Abb = .5 * M0, np.zeros((n, n)), np.zeros((n, n)), .5 * M1; h = 1e-5
            for q in (.5 - 12 ** -.5, .5 + 12 ** -.5):
                o = S.sums(lay(q), 'MN', lay(q + h), lay(q - h), h * dt, x0); M = hold(o['M'], wM); Sk = .5 * (o['N'] - o['N'].T); del o
                for (R, w1, sg) in ((0, 1 - q, -1), (1, q, 1)):
                    Ca = .5 * (.5 * (-w1 - sg * (1 - q)) * M + dt * w1 * (1 - q) * Sk); Cb = .5 * (.5 * (w1 - sg * q) * M + dt * w1 * q * Sk)
                    if R == 0: Aaa += Ca; Aab += Cb
                    else: Aba += Ca; Abb += Cb
            Z = np.block([[Aaa, Aab], [Aba, Abb]]); sc = 1 / np.sqrt(np.concatenate([np.diag(M0), np.diag(M1)])); Z *= sc[:, None]; Z *= sc; xx = sc * lu_solve(lu_factor(Z, overwrite_a=True, check_finite=False), np.concatenate([M0 @ x0, 0 * x0]) * sc); a, y = xx[:n], xx[n:]; st1 = .5 * (a - x0) @ M0 @ (a - x0); del Z
        C = np.asfortranarray(M1 + dt * K1); sc = 1 / np.sqrt(np.diag(C)); C *= sc[:, None]; C *= sc; chol.factor(C); x1 = sc * chol.solve(C, sc * (M1 @ y + dt * f)); del C
        E0, E1 = .5 * x0 @ M0 @ x0, .5 * x1 @ M1 @ x1; loss = dt * x1 @ K1 @ x1; st2 = .5 * (x1 - y) @ M1 @ (x1 - y); work = dt * f @ x1; weak = .5 * wM @ (x1 * x1); wl = dt * wK @ (x1 * x1); mv = S.f.T @ x1 / Vol; z0 = (b1.c + b1.skin)[:, 2].min(); sz = np.linalg.eigvalsh(b1.skin.T @ b1.skin / nv)
        o = dict(rays=S.rays, t=(k + 1) * dt, speed=mv[:3].tolist(), turn=mv[3:].tolist(), E=E1 - weak, Eweak=weak, loss=loss - wl, weakloss=wl, step_loss=st1 + st2, work=work, carry_loss=st1, shut=E1 - E0 + loss + st1 + st2 - work, V=Vol / V0 - 1, middle=b1.c.tolist(), low=z0, size=np.sqrt(sz * 3).tolist(), change_by_carry=float(np.sqrt(max((y - x0) @ M1 @ (y - x0), 0) / max(2 * E0, 1e-300))), most=float(np.linalg.norm(Vs, axis=1).max())); rows.append(o); print({a: (np.round(v, 5).tolist() if isinstance(v, list) else float('%.5g' % v)) for a, v in o.items()}, '%.0f s' % (time.time() - t0), flush=True)
        x0, M0, b = x1, M1, b1; assert np.isfinite(E1)
        if save: json.dump(dict(p, scene='smarch', unk=n, rows=rows), open(save, 'w'))
if __name__ == '__main__': run(json.loads(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
