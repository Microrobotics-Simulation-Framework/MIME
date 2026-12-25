"""Second version: a tie with mid rates added. Two rigid blocks, a frame each, joined at a corner by a spring of zero rest length (soft joint to stiff ball joint).
Modes: 'lin' arms at the start of the step; 'one' arms and mid spins from the old spins; 'loop' outer passes on those numbers."""
import sys, json
import numpy as np
from top import top_step, hat, block_inertia


def go(mode, dt, k, T=20.0):
    M, I = block_inertia(); Ii = np.linalg.inv(I); e3 = np.eye(3)
    rho = [np.array([0.5, 0.35, 0.2]), np.array([-0.5, 0.35, -0.2])]
    W = [np.array([0.6, 0.5, 0.62]), np.array([-0.3, 0.8, 0.1])]
    c = [np.zeros(3), rho[0] - rho[1]]; U = [np.zeros(3), np.zeros(3)]; Q = [e3.copy(), e3.copy()]; L = [I @ w for w in W]
    if True:   # start with zero total linear momentum and the joint closed in rate
        d = np.cross(W[0], rho[0]) - np.cross(W[1], rho[1]); U = [-0.5 * d, 0.5 * d]
    sep = lambda: c[0] + Q[0] @ rho[0] - c[1] - Q[1] @ rho[1]
    En = lambda: sum(0.5 * M * U[b] @ U[b] + 0.5 * L[b] @ Ii @ L[b] for b in (0, 1)) + 0.5 * k * sep() @ sep()
    An = lambda: sum(np.cross(c[b], M * U[b]) + Q[b] @ L[b] for b in (0, 1))
    E0 = En(); A0 = An(); P0 = M * (U[0] + U[1]); scA = sum(np.linalg.norm(l) for l in L)
    rise = -1e9; pm = 0; bad = 0; emin = 1e99; ms = 0.0; asm = 0.0
    Mm = np.zeros((12, 12))
    for b in (0, 1):
        Mm[6 * b:6 * b + 3, 6 * b:6 * b + 3] = M * e3; Mm[6 * b + 3:6 * b + 6, 6 * b + 3:6 * b + 6] = I
    for i in range(int(round(T / dt))):
        Eb = En(); Wo = [Ii @ l for l in L]; Wg = [w.copy() for w in Wo]; s0 = sep()
        v0 = np.concatenate([U[0], Wo[0], U[1], Wo[1]]); ok = False
        for it in range(80):
            A = np.zeros((3, 12))
            for b in (0, 1):
                if mode == 'lin':
                    B = -hat(rho[b])
                else:
                    _, Q1, Wm, _ = top_step(I, I @ Wg[b], Q[b], dt)
                    rm = 0.5 * (rho[b] + Q[b].T @ Q1 @ rho[b])
                    B = -hat(rm) @ (e3 + np.outer(Wm - Wg[b], Wg[b]) / (Wg[b] @ Wg[b]))
                s = 1 - 2 * b
                A[:, 6 * b:6 * b + 3] = s * e3; A[:, 6 * b + 3:6 * b + 6] = s * Q[b] @ B
            H = Mm + dt * dt * k * A.T @ A
            asm = max(asm, np.abs(H - H.T).max() / np.abs(H).max()); emin = min(emin, np.linalg.eigvalsh(H)[0])
            v = np.linalg.solve(H, Mm @ v0 - dt * k * A.T @ s0)
            Wn = [v[3:6], v[9:12]]; ch = max(np.linalg.norm(Wn[b] - Wg[b]) / np.linalg.norm(Wg[b]) for b in (0, 1))
            Wg = [w.copy() for w in Wn]
            if not np.isfinite(ch):
                return dict(mode=mode, dt=dt, k=k, blown=i)
            if mode != 'loop' or ch <= max(1e-13, 8 * 2.2e-16 * np.linalg.cond(H)):
                ok = True; break
        pm = max(pm, it + 1); bad += int(not ok)
        for b in (0, 1):
            U[b] = v[6 * b:6 * b + 3].copy(); c[b] = c[b] + dt * U[b]
            L[b], Q[b], _, _ = top_step(I, I @ Wg[b], Q[b], dt)
        rise = max(rise, (En() - Eb) / E0); ms = max(ms, np.linalg.norm(sep()))
    return dict(mode=mode, dt=dt, k=k, rise=rise, tot=(En() - E0) / E0, passes=pm, bad=bad, emin=emin, asym=asm, sep=ms,
                lin=float(np.linalg.norm(M * (U[0] + U[1]) - P0)), ang=float(np.linalg.norm(An() - A0) / scA))


def mid(mode, dt, k, T=20.0, passes=80):
    """unknowns: mid rates; spring force at the end ('end') or the middle ('cen') of the step"""
    from top import cay
    M, I = block_inertia(); Ii = np.linalg.inv(I); e3 = np.eye(3)
    rho = [np.array([0.5, 0.35, 0.2]), np.array([-0.5, 0.35, -0.2])]
    W = [np.array([0.6, 0.5, 0.62]), np.array([-0.3, 0.8, 0.1])]
    c = [np.zeros(3), rho[0] - rho[1]]; Q = [e3.copy(), e3.copy()]; L = [I @ w for w in W]
    d = np.cross(W[0], rho[0]) - np.cross(W[1], rho[1]); U = [-0.5 * d, 0.5 * d]
    sep = lambda: c[0] + Q[0] @ rho[0] - c[1] - Q[1] @ rho[1]
    En = lambda: sum(0.5 * M * U[b] @ U[b] + 0.5 * L[b] @ Ii @ L[b] for b in (0, 1)) + 0.5 * k * sep() @ sep()
    An = lambda: sum(np.cross(c[b], M * U[b]) + Q[b] @ L[b] for b in (0, 1))
    E0 = En(); A0 = An(); P0 = M * (U[0] + U[1]); scA = sum(np.linalg.norm(l) for l in L)
    rise = -1e9; up = 0.0; pm = 0; bad = 0; emin = 1e99; ms = 0.0; asm = 0.0
    al = 0.5 if mode == 'end' else 0.25          # weight of the end place in the solve
    Mm = np.zeros((12, 12))
    for b in (0, 1):
        Mm[6 * b:6 * b + 3, 6 * b:6 * b + 3] = M * e3; Mm[6 * b + 3:6 * b + 6, 6 * b + 3:6 * b + 6] = I
    for i in range(int(round(T / dt))):
        Eb = En(); s0 = sep(); Wg = [Ii @ l for l in L]; fg = np.zeros(3); ok = False
        for it in range(passes):
            A = np.zeros((3, 12)); rhs = np.zeros(12)
            for b in (0, 1):
                Ah = 0.5 * dt * hat(Wg[b]); R = cay(0.5 * dt * Wg[b]); rm = 0.5 * (rho[b] + R @ rho[b]); s = 1 - 2 * b
                A[:, 6 * b:6 * b + 3] = s * e3; A[:, 6 * b + 3:6 * b + 6] = -s * Q[b] @ hat(rm)
                tg = np.cross(rm, Q[b].T @ (s * fg))
                rhs[6 * b:6 * b + 3] = M * U[b]; rhs[6 * b + 3:6 * b + 6] = L[b] - Ah @ (I @ Wg[b]) - 0.5 * dt * Ah @ tg
            H = Mm + al * dt * dt * k * A.T @ A
            v = np.linalg.solve(H, rhs - 0.5 * dt * k * A.T @ s0)
            f = -k * (s0 + (1.0 if mode == 'end' else 0.5) * dt * A @ v)
            Wn = [v[3:6].copy(), v[9:12].copy()]; ch = max(np.linalg.norm(Wn[b] - Wg[b]) / np.linalg.norm(Wn[b]) for b in (0, 1))
            asm = max(asm, np.abs(H - H.T).max() / np.abs(H).max()); emin = min(emin, np.linalg.eigvalsh(H)[0])
            Wg = Wn; fg = f
            if not np.isfinite(ch):
                return dict(mode=mode, dt=dt, k=k, blown=i)
            if ch <= max(1e-13, 8 * 2.2e-16 * np.linalg.cond(H)):
                ok = True; break
        pm = max(pm, it + 1); bad += int(not ok)
        for b in (0, 1):
            Um = v[6 * b:6 * b + 3]; c[b] = c[b] + dt * Um; U[b] = 2 * Um - U[b]
            L[b] = 2 * I @ Wg[b] - L[b]; Q[b] = Q[b] @ cay(0.5 * dt * Wg[b])
        rise = max(rise, (En() - Eb) / E0); ms = max(ms, np.linalg.norm(sep()))
    return dict(mode=mode, dt=dt, k=k, rise=rise, tot=(En() - E0) / E0, passes=pm, bad=bad, emin=emin, asym=asm, sep=ms,
                lin=float(np.linalg.norm(M * (U[0] + U[1]) - P0)), ang=float(np.linalg.norm(An() - A0) / scA), c=[list(x) for x in c], Q=[x.tolist() for x in Q])


if __name__ == '__main__':
    out = []
    for mode in ('end', 'cen', 'end1', 'loop'):
        for k in (0.05, 5.0, 5e2, 5e4, 5e6):
            for j in range(5):
                r = go(mode, 0.2 / 2 ** j, k) if mode == 'loop' else mid(mode[:3], 0.2 / 2 ** j, k, passes=2 if mode == 'end1' else 80); r['mode'] = mode; out.append(r); json.dump(out, open(sys.argv[1], 'w'))
                if 'blown' in r:
                    print('%-4s k %-6g dt %-7g non-numbers at step %d' % (mode, k, r['dt'], r['blown']), flush=True); continue
                print('%-4s k %-6g dt %-7g largest energy rise a step / E0 %+.2e  total %+.3e | passes %d, steps not converged %d | least eig %.2e asym %.0e | lin.mom %.0e ang.mom %.2e | joint open %.2e' % (
                    mode, k, r['dt'], r['rise'], r['tot'], r['passes'], r['bad'], r['emin'], r['asym'], r['lin'], r['ang'], r['sep']), flush=True)
