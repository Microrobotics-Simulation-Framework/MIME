"""Motion of a rigid disc with fluid inertia on the fixed lattice of g2.py, and the exact discrete adjoint.
Step n -> n+1:  X' = X + dt U;  at X':  K z' + (rho/dt) M z' + (m/dt) U' + B'y' = (rho/dt) <v, u> - rho <v, (u.grad)u> + (m/dt) U + F,
B z' = 0, with z = (functions, U), u the old field, continued into the old outline as the old rigid motion.
rho = 0 and no body mass: the no-inertia case. The adjoint uses the same symmetric matrix, and one complex evaluation of
the step's own bilinear form for each moving datum."""
import time
import numpy as np
import scipy.sparse as sp
from g2 import *


def params(**k):
    p = dict(BASE, th=0.0, a=1.3, b=1.3, rho=1.0, rhob=2.0, FX=3.0, FY=-2.0, FT=1.0, X=0.13, Y=0.21)
    p.update(k)
    if 'a' in k:
        p['b'] = k['a']
    return p


class Step:
    """solver at one pose"""
    def __init__(s, p, X, Y, dt, o):
        s.p, s.dt = dict(p, X=float(X), Y=float(Y)), dt
        s.d = d = Disc(s.p, **o)
        g = Geo(s.p, d.h)
        n = d.nu + 3
        s.n, s.m = n, len(d.rows)
        c = np.concatenate
        I, J, V, Bi, Bj, Bv = [], [], [], [], [], []
        r = p['rho'] / dt
        for l in d.L.values():
            A, B, M = d.local(l, g, True)
            ix = c([d.gidx(l), np.arange(n - 3, n)])
            t = len(ix)
            I.append(np.repeat(ix, t)); J.append(np.tile(ix, t)); V.append((A + r * M).ravel())
            Bi.append(np.repeat(l.rw, t)); Bj.append(np.tile(ix, len(l.rw))); Bv.append(B.ravel())
        mb = body_mass(p) / dt
        I.append(np.arange(n - 3, n)); J.append(np.arange(n - 3, n)); V.append(mb)
        K = sp.csr_matrix((c(V), (c(I), c(J))), (n, n))
        s.B = sp.csr_matrix((c(Bv), (c(Bi), c(Bj))), (s.m, n))
        s.K = K
        _, _, i = saddle(K, s.B, np.zeros((n, 1)), np.zeros((s.m, 1)), True)
        s.sol, s.nnz = i['sol'], i['nnzLU']

    def solve(s, f):
        x, y, s.res = s.sol(-f[:, None], np.zeros((s.m, 1)))
        return x[:, 0], y[:, 0]


def body_mass(p):
    A = np.pi * p['a'] * p['a']
    m = p['rhob'] * A * p['rho']
    return np.array([m, m, m * p['a'] * p['a'] / 2])


def loc(l, d, z):
    return np.concatenate([z[d.gidx(l)], z[-3:]])


def field(d, l, g, z, X, Y, grad, mid):
    """velocity (and gradient) of coefficients z on leaf l at points"""
    P, PX, PY = d.poly(l, X, Y, g)
    w, wx, wy, e, ex, ey = g.fields(X, Y)
    nf = len(l.id)
    zz = loc(l, d, z)
    a = [zz[:nf], zz[nf:2 * nf]]
    V = g.V(X, Y)
    U = zz[-3:]
    if l.fb:
        Q, QX, QY = d.bub(l, X, Y, g, mid)
        cd = np.array([d.F[f][0] for f in l.fb])
        zb = zz[2 * nf:-3]
    out, G = [], []
    sg = (-1.0, 1.0)
    for c in (0, 1):
        Vc = U @ V[c]
        u = w * (a[c] @ P) + e * Vc
        if l.fb:
            zc = zb * (cd == c)
            u = u + w * (zc @ Q)
        out.append(u)
        if grad:
            gc = [w * (a[c] @ PX) + wx * (a[c] @ P) + ex * Vc, w * (a[c] @ PY) + wy * (a[c] @ P) + ey * Vc]
            gc[1 - c] = gc[1 - c] + e * U[2] * sg[c]
            if l.fb:
                gc = [gc[0] + w * (zc @ QX) + wx * (zc @ Q), gc[1] + w * (zc @ QY) + wy * (zc @ Q)]
            G.append(gc)
    return out, G


def rigid(g, U, X, Y):
    V = g.V(X, Y)
    o = 0 * X
    return [U @ V[0], U @ V[1]], [[o, o - U[2]], [o + U[2], o]]


def history(new, p, old, po, z, conv, test=None, zgrad=False):
    """the old field's part of the right side. test None: the vector over the new functions.
    test = coefficients: the scalar; zgrad: also its gradient over the old coefficients. Old = (Disc, X, Y)."""
    d, do = new, old
    go = Geo(po, do.h)
    g = Geo(p, d.h, old=go.c)
    if go.dt is complex:
        g.dt = complex
    r, dt = p['rho'], p['dt']
    f = np.zeros(d.nu + 3) if test is None else 0.0
    gz = np.zeros(do.nu + 3) if zgrad else None
    for k, l in d.L.items():
        nf = len(l.id)
        lo = do.L.get(k)
        li = d.lines(l, g)
        if lo is not None and lo.fb:
            lj = do.lines(lo, go)
            li = tuple(list(p_) + [v for v in q_ if v not in p_] for p_, q_ in zip(li, lj))
        q = merge(g.vol((l.x0, l.x0 + l.H, l.y0, l.y0 + l.H), d.n, li))
        for X, Y, W, m, ino, mid in q:
            if ino or lo is None:
                u, G = rigid(go, z[-3:], X, Y)
            else:
                u, G = field(do, lo, go, z, X, Y, conv, mid)
            b = [r / dt * u[c] - (r * (u[0] * G[c][0] + u[1] * G[c][1]) if conv else 0) for c in (0, 1)]
            if test is None:
                P = d.poly(l, X, Y, g)[0]
                w, _, _, e, _, _ = g.fields(X, Y)
                V = g.V(X, Y)
                ix = d.gidx(l)
                f[ix[:nf]] += (P * w) @ (W * b[0])
                f[ix[nf:2 * nf]] += (P * w) @ (W * b[1])
                if l.fb:
                    Q = d.bub(l, X, Y, g, mid)[0]
                    for i, ff in enumerate(l.fb):
                        f[ix[2 * nf + i]] += (Q[i] * w) @ (W * b[d.F[ff][0]])
                f[-3:] += (e * V[0]) @ (W * b[0]) + (e * V[1]) @ (W * b[1])
                continue
            v, _ = field(d, l, g, test, X, Y, False, mid)
            f = f + np.sum(W * (v[0] * b[0] + v[1] * b[1]))
            if zgrad:
                # b_c = r/dt u_c - r u_j d_j u_c ; its variation with u and grad u
                cu = [W * (v[c] * r / dt - (r * (v[0] * G[0][c] + v[1] * G[1][c]) if conv else 0)) for c in (0, 1)]
                cg = [[-W * r * v[c] * u[j] for j in (0, 1)] for c in (0, 1)] if conv else None
                Vo = go.V(X, Y)
                if ino or lo is None:
                    gz[-3:] += Vo[0] @ cu[0] + Vo[1] @ cu[1]
                    if conv:
                        gz[-1] += -cg[0][1].sum() + cg[1][0].sum()
                else:
                    P, PX, PY = do.poly(lo, X, Y, go)
                    w, wx, wy, e, ex, ey = go.fields(X, Y)
                    ix, no = do.gidx(lo), len(lo.id)
                    Qo = do.bub(lo, X, Y, go, mid) if lo.fb else None
                    for c in (0, 1):
                        t = P @ (w * cu[c])
                        s3 = Vo[c] @ (e * cu[c])
                        if conv:
                            t = t + PX @ (w * cg[c][0]) + P @ (wx * cg[c][0]) + PY @ (w * cg[c][1]) + P @ (wy * cg[c][1])
                            s3 = s3 + Vo[c] @ (ex * cg[c][0] + ey * cg[c][1])
                            s3[2] += (-1.0, 1.0)[c] * (e * cg[c][1 - c]).sum()
                        gz[ix[c * no:(c + 1) * no]] += t
                        gz[-3:] += s3
                        for i, ff in enumerate(lo.fb):
                            if do.F[ff][0] == c:
                                t = Qo[0][i] @ (w * cu[c])
                                if conv:
                                    t = t + Qo[1][i] @ (w * cg[c][0]) + Qo[0][i] @ (wx * cg[c][0]) + Qo[2][i] @ (w * cg[c][1]) + Qo[0][i] @ (wy * cg[c][1])
                                gz[ix[2 * no + i]] += t
    return (f, gz) if zgrad else f


def rhs_const(p):
    return np.array([p['FX'], p['FY'], p['FT']])


def run(p, dt, N, o, conv=True, start=None):
    """forward run. State: X (2), z, the disc it lives on. start = (X, Y, z, Disc or None)."""
    p = dict(p, dt=dt)
    X, z, d = (np.array([p['X'], p['Y']]), np.zeros(3), None) if start is None else start
    H = []
    for n in range(N):
        Xn = X + dt * z[-3:-1]
        S = Step(p, *Xn, dt, o)
        f = np.zeros(S.n)
        if d is not None and p['rho'] > 0:
            f = history(S.d, dict(p, X=Xn[0], Y=Xn[1]), d, dict(p, X=X[0], Y=X[1]), z, conv)
        f[-3:] += body_mass(p) / dt * z[-3:] + rhs_const(p)
        zn, y = S.solve(f)
        H.append(dict(X=Xn, Xo=X, z=zn, y=y, zo=z, d=S.d, do=d, n=S.n, m=S.m, nnz=S.nnz, res=S.res, wet=frozenset(S.d.L), S=S))
        X, z, d = Xn, zn, S.d
    return H


def goal(H, kind, dt):
    if kind == 'end':                                             # a point of the path's end
        return H[-1]['X'][0] + 0.5 * H[-1]['X'][1]
    if kind == 'acc':                                             # sum of dt (dU/dt)^2 after the first step: the force's square
        return sum(((h['z'][-3:] - h['zo'][-3:])**2).sum() for h in H[1:]) / dt
    if kind == 'work':                                            # sum of dt U^2
        return dt * sum(h['z'][-3:] @ h['z'][-3:] for h in H)


THETA = ('X', 'Y', 'a', 'mu', 'rho', 'FX', 'FT')


def pert(p, k, v):
    q = dict(p)
    if k == 'a':
        q['a'] = q['b'] = v
    elif k == 'mu':
        q['mu1'] = q['mu2'] = v
    else:
        q[k] = v
    return q


def step_form(h, p, dt, Xn, Xo, mu, nu, conv):
    """mu'(f - K z' - B'y') - nu'(B z') at possibly complex data, all coefficients frozen"""
    d = h['d']
    pn = dict(p, X=Xn[0], Y=Xn[1], dt=dt)
    g = Geo(pn, d.h)
    t = 0.0
    for l in d.L.values():
        A, B, M = d.local(l, g, True)
        a, b = loc(l, d, mu), loc(l, d, h['z'])
        t = t - a @ (A + pn['rho'] / dt * M) @ b - h['y'][l.rw] @ (B @ a) - nu[l.rw] @ (B @ b)
    if h['do'] is not None and np.real(p['rho']) > 0:
        t = t + history(d, pn, h['do'], dict(p, X=Xo[0], Y=Xo[1]), h['zo'], conv, test=mu)
    mb = body_mass(p) / dt
    return t + mu[-3:] @ (mb * (h['zo'][-3:] - h['z'][-3:]) + rhs_const(p))


def adjoint(H, p, dt, o, kind, conv=True, norow=False, carry=None, top=True, theta=THETA):
    """gradient of the goal over THETA; one more solve with the same matrix a step, plus complex evaluations.
    norow: the control, the multiplier part left out."""
    p = dict(p, dt=dt)
    N = len(H)
    out = {k: 0.0 for k in theta}
    PX = np.zeros(2)
    G = np.zeros(H[-1]['n'])
    if kind == 'end':
        PX = np.array([1.0, 0.5])
    if carry is not None:
        out, PX, G = carry
    for i in range(N - 1, -1, -1):
        h = H[i]
        if kind == 'work':
            G[-3:] += 2 * dt * h['z'][-3:]
        if kind == 'acc':
            if i > 0:
                G[-3:] += 2 / dt * (h['z'][-3:] - h['zo'][-3:])
            if i + 1 < N:
                G[-3:] -= 2 / dt * (H[i + 1]['z'][-3:] - h['z'][-3:])
        S = h.get('S') or Step(p, *h['X'], dt, o)
        x, y, _ = S.sol(-G[:, None], np.zeros((S.m, 1)))
        mu, nu = x[:, 0], y[:, 0]
        hh = dict(h, y=0 * h['y']) if norow else h
        nn = 0 * nu if norow else nu
        cx = lambda q: np.imag(q) / EPS
        for k in range(2):
            Xc = h['X'].astype(complex); Xc[k] += 1j * EPS
            PX[k] += cx(step_form(hh, p, dt, Xc, h['Xo'], mu, nn, conv))
        for k in theta:
            if k in 'XY':
                continue
            out[k] += cx(step_form(hh, pert(p, k, complex(p[{'mu': 'mu1'}.get(k, k)], EPS)), dt, h['X'], h['Xo'], mu, nn, conv))
        # hand the state's part back one step
        Pn = PX.copy()
        no = 3 if h['do'] is None else h['do'].nu + 3
        G = np.zeros(no)
        if h['do'] is not None and p['rho'] > 0:
            for k in range(2):
                Xc = h['Xo'].astype(complex); Xc[k] += 1j * EPS
                Pn[k] += cx(history(h['d'], dict(p, X=h['X'][0], Y=h['X'][1]), h['do'], dict(p, X=Xc[0], Y=Xc[1]), h['zo'], conv, test=mu))
            G = history(h['d'], dict(p, X=h['X'][0], Y=h['X'][1]), h['do'], dict(p, X=h['Xo'][0], Y=h['Xo'][1]), h['zo'], conv, test=mu, zgrad=True)[1]
        G[-3:] += body_mass(p) / dt * mu[-3:]
        G[-3:-1] += dt * PX
        PX = Pn
    out['X'], out['Y'] = PX
    return out if top else (out, PX, G)


def restart(h):
    return h['X'], h['z'], h['d']


def adjoint_ck(p, dt, N, o, kind, every, conv=True):
    """the same gradient with a state kept only every so many steps, the rest run again"""
    ck, st = [None], None
    J = 0.0
    for i in range(0, N, every):
        H = run(p, dt, min(every, N - i), o, conv, st)
        st = restart(H[-1])
        ck.append(st)
        J = J + goal(H, kind, dt) if kind == 'work' else goal(H, kind, dt)
    c, most = None, 0
    for q in range(len(ck) - 2, -1, -1):
        i = q * every
        H = run(p, dt, min(every, N - i), o, conv, ck[q])
        most = max(most, sum(h['n'] for h in H) + sum(3 + (3 if k is None else k[2].nu) for k in [None if v is None else v for v in ck[:q + 1]]))
        c = adjoint(H, p, dt, o, kind, conv, carry=c, top=False)
    return J, c[0], most
