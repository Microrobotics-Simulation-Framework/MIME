"""Free rigid body with three moments: implicit midpoint on Euler's equations in the body frame,
pose turned by the Cayley map of the mid spin. Also: a body with a spring at a body point (tie arm tests)."""
import sys
import numpy as np


def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=w.dtype)


def cay(a):
    """(1 - a^)^-1 (1 + a^)"""
    A = hat(a)
    E = np.eye(3, dtype=a.dtype)
    return np.linalg.solve(E - A, E + A)


def top_step(I, L0, Q0, dt, tol=None, pose='cayley'):
    """L1 - L0 = dt Lm x (I^-1 Lm); Q1 = Q0 cay(dt Wm / 2). Returns L1, Q1, Wm, passes."""
    dt = L0.dtype.type(dt)
    eps = np.finfo(L0.dtype).eps
    Ii = np.linalg.inv(I)
    Lm = L0.copy()
    half = dt / 2
    scale = np.linalg.norm(L0) + np.finfo(L0.dtype).tiny
    last = np.inf
    for it in range(50):
        Wm = Ii @ Lm
        r = Lm - L0 - half * np.cross(Lm, Wm)
        Jm = np.eye(3, dtype=L0.dtype) - half * (-hat(Wm) + hat(Lm) @ Ii)
        d = np.linalg.solve(Jm, -r)
        Lm = Lm + d
        nd = np.linalg.norm(d)
        if nd <= 4 * eps * scale or (nd >= last and nd < 1e3 * eps * scale):
            break
        last = nd
    Wm = Ii @ Lm
    if pose == 'cayley':
        R = cay(half * Wm)
        L1 = R.T @ L0
        Q1 = Q0 @ R
    else:  # control: first-order pose map, made orthogonal again
        L1 = 2 * Lm - L0
        U, _, Vt = np.linalg.svd(Q0 @ (np.eye(3, dtype=L0.dtype) + dt * hat(Wm)))
        Q1 = U @ Vt
    return L1, Q1, Wm, it + 1


def block_inertia(a=1.0, b=0.7, c=0.4, rho=1.0):
    M = rho * a * b * c
    return M, np.diag([M * (b * b + c * c) / 12, M * (a * a + c * c) / 12, M * (a * a + b * b) / 12])


def reference(I, L0, T):
    from scipy.integrate import solve_ivp
    Ii = np.linalg.inv(I)

    def f(t, s):
        L = s[:3]; Q = s[3:].reshape(3, 3)
        W = Ii @ L
        return np.concatenate([np.cross(L, W), (Q @ hat(W)).ravel()])
    s = solve_ivp(f, [0, T], np.concatenate([L0, np.eye(3).ravel()]), method='DOP853', rtol=1e-13, atol=1e-15)
    return s.y[:3, -1], s.y[3:, -1].reshape(3, 3)


def free(dtype, pose, W0, T=40.0, tag=''):
    M, I = block_inertia()
    I = I.astype(dtype)
    L0 = (I @ W0.astype(dtype))
    Lr, Qr = reference(I.astype(float), L0.astype(float), T)
    out = []
    for k in range(5):
        dt = 0.4 / 2 ** k / np.linalg.norm(W0)
        n = int(round(T / dt))
        L, Q = L0.copy(), np.eye(3, dtype=dtype)
        Ii = np.linalg.inv(I)
        E0 = 0.5 * L @ Ii @ L; l0 = Q @ L
        dE = dl = 0.0; mp = 0
        for i in range(n):
            L, Q, Wm, p = top_step(I, L, Q, dt, pose=pose)
            mp = max(mp, p)
            dE = max(dE, abs(float(0.5 * L @ Ii @ L - E0)) / float(E0))
            dl = max(dl, float(np.linalg.norm(Q @ L - l0) / np.linalg.norm(l0)))
        err = float(np.linalg.norm(Q.astype(float) - Qr))
        out.append((dt, n, dE, dl, err, mp))
        print('%s %s %s spinxdt %.4f steps %5d  energy %.2e  ang.mom(space) %.2e  pose err to ODE %.3e  passes %d  orth %.1e' % (
            tag, np.dtype(dtype).name, pose, dt * np.linalg.norm(W0), n, dE, dl, err, mp, np.linalg.norm(Q.T @ Q - np.eye(3))))
    e = [o[4] for o in out]
    print('   ratios of pose error a halving:', ' '.join('%.2f' % (e[i] / e[i + 1]) for i in range(4)))


def spring(mode, dt, T=40.0, k=0.05, W0=None):
    """body with a spring (stiffness k) from a body point to an anchor far outside. mode: 'lin' (arm at the start),
    'one' (one pass, arm and mid spin predicted from the old spin), 'loop' (outer loop on the 6 numbers)."""
    M, I = block_inertia()
    Ii = np.linalg.inv(I)
    rho = np.array([0.5, 0.35, 0.2])
    a = np.array([3.0, 1.0, 0.5])
    c = np.zeros(3); U = np.zeros(3); Q = np.eye(3); W = np.array([0.6, 0.5, 0.62]) if W0 is None else W0
    L = I @ W
    V = lambda c, Q: 0.5 * k * np.sum((c + Q @ rho - a) ** 2)
    E = lambda: 0.5 * M * U @ U + 0.5 * L @ Ii @ L + V(c, Q)
    E0 = E(); rise = 0.0; passes = 0; tot = 0.0
    for i in range(int(round(T / dt))):
        Eb = E()
        W0_ = Ii @ L
        p0 = c + Q @ rho
        Wg = W0_.copy()
        for it in range(60):
            if mode == 'lin':
                B = -hat(rho)
            else:
                L1g, Q1g, Wm, _ = top_step(I, I @ Wg, Q, dt)
                R = Q.T @ Q1g
                rmid = 0.5 * (rho + R @ rho)
                Tm = np.eye(3) + np.outer(Wm - Wg, Wg) / (Wg @ Wg)
                B = -hat(rmid) @ Tm
            A = np.hstack([np.eye(3), Q @ B])            # point displacement = dt A v
            Mm = np.zeros((6, 6)); Mm[:3, :3] = M * np.eye(3); Mm[3:, 3:] = I
            v0 = np.concatenate([U, W0_])
            H = Mm + dt * dt * k * A.T @ A
            v = np.linalg.solve(H, Mm @ v0 - dt * k * A.T @ (p0 - a))
            done = mode in ('lin', 'one') or np.linalg.norm(v[3:] - Wg) <= 1e-14 * np.linalg.norm(Wg)
            Wg = v[3:].copy()
            if done:
                break
        passes = max(passes, it + 1)
        U = v[:3]; c = c + dt * U
        L, Q, _, _ = top_step(I, I @ v[3:], Q, dt)
        dE = E() - Eb
        rise = max(rise, dE / E0); tot = E() - E0
    return rise, tot / E0, passes


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'free':
        Wg = np.array([0.6, 0.5, 0.62]); Wg /= np.linalg.norm(Wg)
        free(np.float64, 'cayley', Wg, tag='generic')
        free(np.float32, 'cayley', Wg, tag='generic')
        free(np.float64, 'first', Wg, tag='CONTROL')
        for ax in range(3):
            W = np.zeros(3); W[ax] = 1.0
            free(np.float64, 'cayley', W, tag='axis%d' % ax)
        Wp = np.array([1e-3, 1.0, 1e-3])
        free(np.float64, 'cayley', Wp, tag='mid axis + 1e-3')
    if what == 'spring':
        for mode in ['lin', 'one', 'loop']:
            for k in range(5):
                dt = 0.4 / 2 ** k
                r, t, p = spring(mode, dt)
                print('spring %-4s dt %.4f  largest rise a step / E0 %.3e   total change / E0 %+.3e  outer passes %d' % (mode, dt, r, t, p))
