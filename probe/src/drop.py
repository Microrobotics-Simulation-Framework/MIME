"""Outside reference for one soft round body: a second fluid, K times stiffer, any smooth shape, above a no-slip plane (or alone). Point forces inside the body make the water's flow (with the
plane's image), point forces outside make the matter's flow; fitted: speeds and stresses equal on the skin. Loads: unit push on all matter, unit turning push. Answer 6 x 6: work of load j along flow i."""
import numpy as np, sys, json
from mfs import blake
from at3 import I3
from soft import Shape, place
def kern(x, y, wall):
    """speeds and stresses (viscosity 1) at x by unit forces at y, 8 pi taken out: U [n,3,m,3], S [n,3,3,m,3]"""
    def u(z):
        if wall: return blake(z, y)
        r = z[:, None] - y; i = 1 / np.linalg.norm(r, axis=2); return np.einsum('nm,ij->nimj', i, I3) + np.einsum('nmi,nmj,nm->nimj', r, r, i ** 3)
    h = 2e-4; U = u(x); G = np.stack([(8 * (u(x + h * e) - u(x - h * e)) - (u(x + 2 * h * e) - u(x - 2 * h * e))) / 12 / h for e in I3], 2)       # n,i,l,m,j
    r = x[:, None] - y; ir = 1 / np.linalg.norm(r, axis=2); p = 2 * r * ir[..., None] ** 3
    if wall:
        R = r.copy(); hh = y[:, 2]; R[..., 2] = x[:, None, 2] + hh; iR = 1 / np.linalg.norm(R, axis=2); p -= 2 * R * iR[..., None] ** 3
        for k in range(3): p[..., k] -= (1 if k < 2 else -1) * 4 * hh * ((k == 2) * iR ** 3 - 3 * R[..., 2] * R[..., k] * iR ** 5)
    S = G + G.transpose(0, 2, 1, 3, 4)
    for i in range(3): S[:, i, i] -= p
    return U, S
def spots(sh, e, gap, hm, k1, k2):
    dl = (2 * gap) ** .5; from at3 import octa
    V, F = octa(2); V = V @ np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]; st = [V[f] for f in F]; P = []; N = []; A = []; e = e / np.linalg.norm(e)
    while st:
        v = st.pop(); u = v / np.linalg.norm(v, axis=1)[:, None]; m = u.sum(0); m /= np.linalg.norm(m); q, n = sh.surf(np.vstack([u, m])); h = max(np.linalg.norm(q[i] - q[(i + 1) % 3]) for i in range(3)); th = np.linalg.norm(q[3] - e)
        if h > 1.4 * min(hm, max(k1 * dl, k2 * th)): q = [.5 * (v[i] + v[(i + 1) % 3]) for i in range(3)]; st += [np.array([v[0], q[0], q[2]]), np.array([q[0], v[1], q[1]]), np.array([q[2], q[1], v[2]]), np.array(q)]; continue
        P.append(q[3]); N.append(n[3]); A.append(np.linalg.norm(np.cross(q[1] - q[0], q[2] - q[0])) / 2)
    return np.array(P), np.array(N), np.array(A)
def solve(sh, c, lo, wall, gap, Ks, hm, k1, k2, fine=1.5, dep=2.6, cap=.3, p_s=1.):
    lo = np.asarray(lo, float); P, n, A = spots(sh, lo, gap, hm, k1, k2); h = np.sqrt(A)[:, None]; Se = P - np.minimum(dep * h, cap) * n + c; Si = P + np.minimum(dep * h, .8) * n + c; x, nx, w = spots(sh, lo, gap, hm / fine, k1 / fine, k2 / fine); X = x + c; m = len(X); w = np.sqrt(w)
    Ue, Te = kern(X, Se, wall); Ui, Ti = kern(X, Si, False); te = np.einsum('nilmj,nl->nimj', Te, nx); ti = np.einsum('nilmj,nl->nimj', Ti, nx); f = lambda a: (a * w[:, None, None, None]).reshape(3 * m, -1); out = {}
    # volume points
    g, gw = np.polynomial.legendre.leggauss(12); z = g; ph = 2 * np.pi * np.arange(24) / 24; r, rw = .5 * (g + 1), .5 * gw * (.5 * (g + 1)) ** 2
    D = np.array([[np.sqrt(1 - a * a) * np.cos(t), np.sqrt(1 - a * a) * np.sin(t), a] for a in z for t in ph]); Dw = np.repeat(gw, 24) * 2 * np.pi / 24; Y = (D[None] * r[:, None, None]).reshape(-1, 3); Yw = (rw[:, None] * Dw).ravel() * sh.a.prod(); XV = sh.fwd(Y * sh.a) @ sh.Q.T
    r2 = lambda q: (q * q).sum(1)
    for K in Ks:
        # matter: K (grad u + ..) - p; push e_j: p = x_j; turning: u_p = - r^2 / (10 K) (e_j x r)
        rhs_u = np.zeros((m, 3, 6)); rhs_t = np.zeros((m, 3, 6))
        for j in range(3):
            rhs_t[:, :, j] = -x[:, j, None] * nx; o = np.cross(I3[j], x); rhs_u[:, :, 3 + j] = -r2(x)[:, None] * o / (10 * K)
            G = -(2 * o[:, :, None] * x[:, None, :] + r2(x)[:, None, None] * np.cross(I3[j], I3).T[None]) / 10; rhs_t[:, :, 3 + j] = np.einsum('nil,nl->ni', G + G.transpose(0, 2, 1), nx)
        s = p_s; Rg = np.zeros((m, 3, 6)); Rg[:, [0, 1, 2], [0, 1, 2]] = 1
        for j in range(3): Rg[:, :, 3 + j] = np.cross(I3[j], x)
        Rg = (Rg * w[:, None, None]).reshape(3 * m, 6); AA = np.block([[f(Ue), -f(Ui) / K, -Rg], [f(te) * s, -s * f(ti), 0 * Rg]]); b = np.vstack([(rhs_u * w[:, None, None]).reshape(3 * m, 6), (rhs_t * w[:, None, None]).reshape(3 * m, 6) * s]); sc = np.linalg.norm(AA, axis=0)
        q = np.linalg.lstsq(AA / sc, b, rcond=1e-13)[0] / sc[:, None]; miss = np.abs(AA @ q - b).max(0); qi = q[3 * len(Se):-6] / K; qr = q[-6:]; C = np.zeros((6, 6))
        for p0 in range(0, len(XV), 600):
            y = XV[p0:p0 + 600]; ry = (y + c)[:, None] - Si; i = 1 / np.linalg.norm(ry, axis=2); U = (np.einsum('nm,ij->nimj', i, I3) + np.einsum('nmi,nmj,nm->nimj', ry, ry, i ** 3)).reshape(3 * len(y), -1) @ qi; U = U.reshape(len(y), 3, 6) + qr[None, :3]
            for j in range(3): U += np.cross(I3[j], y)[:, :, None] * qr[None, None, 3 + j]
            for j in range(3): U[:, :, 3 + j] -= r2(y)[:, None] * np.cross(I3[j], y) / (10 * K)
            for j in range(3): C[j] += np.einsum('nk,n->k', U[:, j], Yw[p0:p0 + 600]); C[3 + j] += np.einsum('nik,ni,n->k', U, np.cross(I3[j], y), Yw[p0:p0 + 600])
        out[K] = C; Fo = q[:3 * len(Se)].reshape(-1, 3, 6).sum(0) * 8 * np.pi; print('K', K, 'forces', len(Se), 'points', m, 'worst weighted miss', miss.max(), 'not symmetric by', abs(C - C.T).max() / abs(C).max(), 'push carried / volume - 1 %.1e' % (abs(Fo[:, :3] / Yw.sum() - I3).max()), flush=True); print(C)
    return out
if __name__ == '__main__':
    np.set_printoptions(linewidth=170, precision=6, suppress=True); p = json.loads(sys.argv[1]); sh, c, lo, wall = place(p); print('middle', c, 'lowest place', lo); 
    for lv in p['lev']: o = solve(sh, c, lo, wall, p['gap'], p['Ks'], *lv)
    if len(sys.argv) > 2: np.savez(sys.argv[2], **{'K%g' % k: v for k, v in o.items()})
