"""Walls as closed loops that carry (Psi, velocity). Jets: last-but-one axis of length 6 = value, x, y, xx, xy, yy.
Fine numbers of a loop with m sides: node Psi (m), node velocity (2m), tangential velocity at mid sides (m)."""
import numpy as np
from math import gamma, pi, sqrt
def cp(p): return sqrt(pi)*gamma((p-1)/2)/gamma(p/2)
GX, GW = [t for t in np.polynomial.legendre.leggauss(10)]; GX = (GX+1)/2; GW = GW/2
def mul(A, b):
    """jets (p, 6, ...) times jets (p, 6)"""
    b = b.reshape(b.shape+(1,)*(A.ndim-2)); a, x, y, xx, xy, yy = [A[:, i] for i in range(6)]; B, X, Y, XX, XY, YY = [b[:, i] for i in range(6)]
    return np.stack([a*B, a*X+x*B, a*Y+y*B, a*XX+2*x*X+xx*B, a*XY+x*Y+y*X+xy*B, a*YY+2*y*Y+yy*B], 1)
def fn(a, v, d, e): return np.stack([v, d*a[:, 1], d*a[:, 2], d*a[:, 3]+e*a[:, 1]**2, d*a[:, 4]+e*a[:, 1]*a[:, 2], d*a[:, 5]+e*a[:, 2]**2], 1)
def powr(a, q): v = a[:, 0]; return fn(a, v**q, q*v**(q-1), q*(q-1)*v**(q-2))
def curl(P):
    """(p, 6, k) -> velocity (p, k, 2), gradient (p, k, 2, 2) = d_j u_i"""
    return np.stack([P[:, 2], -P[:, 1]], -1), np.stack([np.stack([P[:, 4], P[:, 5]], -1), np.stack([-P[:, 3], -P[:, 4]], -1)], -2)
def side(s, L, t, n):
    """local numbers (Psi0, Psi1, u0x, u0y, u1x, u1y, Vm) at s on a side: psi, psi_s, psi_ss, V, V_s : each (..., 7)"""
    z = s/L; o = np.zeros_like(z); H0, H1 = 1-z*z*(3-2*z), z*z*(3-2*z); h0, h1 = L*z*(1-z)**2, L*z*z*(z-1); d1 = 6*z*(1-z)/L; e0, e1 = 1-4*z+3*z*z, 3*z*z-2*z
    p = np.stack([H0, H1, h0*n[0], h0*n[1], h1*n[0], h1*n[1], o], -1); ps = np.stack([-d1, d1, e0*n[0], e0*n[1], e1*n[0], e1*n[1], o], -1)
    dd = 6*(1-2*z)/L**2; f0, f1 = (6*z-4)/L, (6*z-2)/L; pss = np.stack([-dd, dd, f0*n[0], f0*n[1], f1*n[0], f1*n[1], o], -1)
    q0, q1, qm = (1-z)*(1-2*z), z*(2*z-1), 4*z*(1-z); V = np.stack([o, o, q0*t[0], q0*t[1], q1*t[0], q1*t[1], qm], -1); g0, g1, gm = (4*z-3)/L, (4*z-1)/L, (4-8*z)/L
    Vs = np.stack([o, o, g0*t[0], g0*t[1], g1*t[0], g1*t[1], gm], -1); return p, ps, pss, V, Vs


class Loop:
    half = False                                                               # first try of `see`, kept as an arm: weight ((1 - cos)/2)^2, lets go at the mouth of a film
    def __init__(s, Y, sg=1):
        """Y ccw nodes; sg = +1: the flow is outside, -1: inside"""
        s.Y = np.asarray(Y, float); s.m = m = len(s.Y); e = np.roll(s.Y, -1, 0)-s.Y; s.L = np.hypot(*e.T); s.t = e/s.L[:, None]; s.n = np.stack([s.t[:, 1], -s.t[:, 0]], 1); s.sg = sg; s.nd = 4*m
        i = np.arange(m); j = (i+1) % m; s.loc = np.stack([i, j, m+2*i, m+2*i+1, m+2*j, m+2*j+1, 3*m+i], 1)
    def sample(s, u, psi0=0.):
        """numbers of a given smooth divergence-free field u(X) (n, 2); Psi by integration along the sides"""
        g, w = np.polynomial.legendre.leggauss(12); g = (g+1)/2; w = w/2; X = s.Y[:, None]+g[:, None]*(s.L[:, None]*s.t)[:, None]; f = np.einsum('mgk,mk,g,m->m', u(X.reshape(-1, 2)).reshape(X.shape), s.n, w, s.L); P = psi0+np.r_[0, np.cumsum(f)[:-1]]
        return np.r_[P, u(s.Y).ravel(), (u(s.Y+s.t*s.L[:, None]/2)*s.t).sum(1)], f.sum()
    def mean(s, X, data=True, sg=None, see=None):
        """distance jets (p, 6); means of the extended Psi and of its gradient at the wall (p, 6, nd) each; mean normal. Weight (1 + cos to the wall's normal) / r^4.
        see: mean normal of the other wall (p, 6, 2): a side counts fully when it faces it or stands square to it, with step5(1 - its normal . that) else, so a wall behind the other body is not seen"""
        sg = sg or s.sg; n = len(X); F = np.zeros((n, 6)); nb = np.zeros((n, 6, 2)); P = np.zeros((n, 6, s.nd)) if data else None; Q = np.zeros((2, n, 6, s.nd)) if data else None
        for k in range(s.m):
            t, nn, L = s.t[k], s.n[k], s.L[k]; r0 = X-s.Y[k]; a = r0@t; d = np.maximum(abs(r0@nn), 1e-13); lo = np.clip(a-3*d, 0, L); hi = np.clip(a+3*d, 0, L); S, W = [], []
            u0, u1 = np.arctan((lo-a)/d), np.arctan((hi-a)/d); th = u0[:, None]+(u1-u0)[:, None]*GX; c = np.cos(th); S.append(a[:, None]+d[:, None]*np.tan(th)); W.append((u1-u0)[:, None]*GW*d[:, None]/c**2)
            for A, B in ((0*lo, lo), (hi, 0*hi+L)):
                m = B-A > 1e-14; za, zb = np.where(m, abs(A-a), 1.), np.where(m, abs(B-a), 1.); q = np.log(zb/za); z = za[:, None]*np.exp(q[:, None]*GX); S.append(np.clip(a[:, None]+np.where(((A+B)/2 > a), 1, -1)[:, None]*z, 0, L)); W.append(np.where(m, abs(q), 0)[:, None]*GW*z)
            S = np.concatenate(S, 1); W = np.concatenate(W, 1); x, y = (r0[:, None]-S[:, :, None]*t).transpose(2, 0, 1); r2 = x*x+y*y; i2 = 1/r2; r = np.sqrt(i2); c = sg*(nn[0]*x+nn[1]*y); cx, cy = sg*nn
            a0 = i2**2; a1 = -4*i2**3; a2 = 24*i2**4; b0 = a0*r; b1 = -5*i2**3*r; b2 = 35*i2**4*r
            w = np.stack([a0+c*b0, a1*x+cx*b0+c*b1*x, a1*y+cy*b0+c*b1*y, a1+a2*x*x+2*cx*b1*x+c*(b1+b2*x*x), a2*x*y+cx*b1*y+cy*b1*x+c*b2*x*y, a1+a2*y*y+2*cy*b1*y+c*(b1+b2*y*y)], 1)*W[:, None]
            if see is not None:
                a_ = np.eye(6)[0]-sg*(nn[0]*see[:, :, 0]+nn[1]*see[:, :, 1]); v = a_[:, 0] if s.half else np.clip(a_[:, 0], 0, 1); w = mulJ(w, (fn(a_, v*v/4+1e-14, v/2, .5+0*v) if s.half else fn(a_, v**3*(10-15*v+6*v*v)+1e-14, 30*v*v*(1-v)**2, 60*v*(1-v)*(1-2*v)))[:, :, None])
            f0 = w.sum(2); F += f0; nb += f0[:, :, None]*(sg*nn)
            if not data: continue
            p, ps, _, V, _ = side(S, L, t, nn); gx, gy = ps*t[0]-V*nn[0], ps*t[1]-V*nn[1]; f = p+x[..., None]*gx+y[..., None]*gy; I = lambda w, g: (w[:, None]@g)[:, 0]; W0, Wx, Wy = w[:, 0], w[:, 1], w[:, 2]
            N = np.matmul(w, f); gX, gY = I(W0, gx), I(W0, gy); N[:, 1] += gX; N[:, 2] += gY; N[:, 3] += 2*I(Wx, gx); N[:, 4] += I(Wx, gy)+I(Wy, gx); N[:, 5] += 2*I(Wy, gy); P[:, :, s.loc[k]] += N; Q[0][:, :, s.loc[k]] += np.matmul(w, gx); Q[1][:, :, s.loc[k]] += np.matmul(w, gy)
        d = powr(F/(cp(4)+cp(5)), -1/3); s.nb = mul(nb, powr(F, -1.))               # mean normal of the wall as seen from X (into the flow), jets
        if not data: return d, None, None, s.nb
        iF = powr(F, -1.); return d, mul(P, iF), [mul(q, iF) for q in Q], s.nb
    def chords(s, X, ng=6, kw=4):
        """convex loop: mean over all chords through x of the cubic along the chord (value and slope at both ends), weight (1/r1 + 1/r2)^kw. Jets (p, 6, nd), exact derivatives of the sum"""
        n = len(X); g, gw = np.polynomial.legendre.leggauss(ng); g = (g+1)/2; gw = gw/2; J = lambda *a: np.stack(np.broadcast_arrays(*a), 1)
        r = s.Y[None]-X[:, None]; rx, ry = r[..., 0], r[..., 1]; r2 = rx*rx+ry*ry; th = np.arctan2(ry, rx); o = np.argsort(th % np.pi, 1); tk = lambda a: np.take_along_axis(a, o, 1)
        TH = np.stack([th % np.pi, ry/r2, -rx/r2, 2*rx*ry/r2**2, (ry*ry-rx*rx)/r2**2, -2*rx*ry/r2**2], 1); TH = np.take_along_axis(TH, np.broadcast_to(o[:, None], TH.shape), 2); nx = np.roll(TH, -1, 2); nx[:, 0, -1] += np.pi
        dT = (nx-TH); T = (TH[..., None]+dT[..., None]*g).reshape(n, 6, -1); w = (dT[..., None]*gw).reshape(n, 6, -1); K = T.shape[2]; c, z = np.cos(T[:, 0]), np.sin(T[:, 0]); C, Z = fn(T, c, -z, -c), fn(T, z, c, -z)
        one = np.zeros((n, 6, K)); one[:, 0] = 1; Rv = []; Es = []
        for q in (1, -1):
            den = q*(c[..., None]*s.n[:, 0]+z[..., None]*s.n[:, 1]); num = (s.n*s.Y).sum(1)-X@s.n.T; R0 = np.where(den > 1e-300, num[:, None]/np.where(den > 1e-300, den, 1), 1e9); al = q*(c[..., None]*s.t[:, 0]+z[..., None]*s.t[:, 1])*np.minimum(R0, 1e9)+(X@s.t.T-(s.t*s.Y).sum(1))[:, None]; k = (R0+1e3*np.maximum(np.maximum(-al, al-s.L), 0)).argmin(2); nk, tk_, Yk, Lk = s.n[k], s.t[k], s.Y[k], s.L[k]
            De = q*(C*nk[:, None, :, 0]+Z*nk[:, None, :, 1]); Nu = np.zeros((n, 6, K)); Nu[:, 0] = np.take_along_axis(num, k, 1); Nu[:, 1], Nu[:, 2] = -nk[..., 0], -nk[..., 1]; R = mulJ(Nu, powr(De, -1.)); ct = q*(C*tk_[:, None, :, 0]+Z*tk_[:, None, :, 1]); S = mulJ(R, ct); S[:, 0] += (X[:, None, 0]-Yk[..., 0])*tk_[..., 0]+(X[:, None, 1]-Yk[..., 1])*tk_[..., 1]; S[:, 1] += tk_[..., 0]; S[:, 2] += tk_[..., 1]
            Rv.append(R); Es.append((S, ct, De, k, tk_, nk, Lk))
        L = Rv[0]+Rv[1]; iL = powr(L, -1.); out = np.zeros((n, 6, s.nd)); Wt = mulJ(powr(powr(Rv[0], -1.)+powr(Rv[1], -1.), kw), w); den = powr(Wt.sum(2), -1.); off = (np.arange(n)[:, None]*s.nd)
        for a in (0, 1):
            S, ct, De, k, t, nn, Lk = Es[a]; e = mulJ(Rv[1-a], iL); v = e[:, 0]; H = mulJ(fn(e, v*v*(3-2*v), 6*v*(1-v), 6-12*v), Wt); G = mulJ(mulJ(fn(e, v*v*(v-1), 3*v*v-2*v, 6*v-2), L), Wt); Gt, Gn = mulJ(G, ct), mulJ(G, De)
            p, ps, pss, V, Vs = side(S[:, 0], Lk, (t[..., 0], t[..., 1]), (nn[..., 0], nn[..., 1])); z_ = np.clip(S[:, 0]/Lk, 0, 1); h3 = 12/Lk**3; h2 = 6/Lk**2; q4 = 4/Lk**2; O = 0*Lk
            p3 = np.stack([h3, -h3, h2*nn[..., 0], h2*nn[..., 1], h2*nn[..., 0], h2*nn[..., 1], O], -1); V2 = np.stack([O, O, q4*t[..., 0], q4*t[..., 1], q4*t[..., 0], q4*t[..., 1], -2*q4], -1)
            for i in range(7):
                A = mulJ(H, fn(S, p[..., i], ps[..., i], pss[..., i]))+mulJ(Gt, fn(S, ps[..., i], pss[..., i], p3[..., i]))-mulJ(Gn, fn(S, V[..., i], Vs[..., i], V2[..., i]))
                ix = (off+s.loc[k, i]).ravel()
                for j in range(6): out[:, j] += np.bincount(ix, A[:, j].ravel(), n*s.nd).reshape(n, s.nd)
        return mul(out, den)
def mulJ(A, B):
    a, x, y, xx, xy, yy = [A[:, i] for i in range(6)]; b, X, Y, XX, XY, YY = [B[:, i] for i in range(6)]
    return np.stack([a*b, a*X+x*b, a*Y+y*b, a*XX+2*x*X+xx*b, a*XY+x*Y+y*X+xy*b, a*YY+2*y*Y+yy*b], 1)
def rect(x0, y0, x1, y1, d):
    """nodes of a rectangle, spacing at most d"""
    c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float); o = []
    for a, b in zip(c, np.roll(c, -1, 0)): n = max(1, int(np.ceil(np.hypot(*(b-a))/d-1e-9))); o += [a+(b-a)*k/n for k in range(n)]
    return np.array(o)
