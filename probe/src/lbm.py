"""Third method for the box with carrying, sharing nothing with box3.py or fem.py: a lattice Boltzmann flow on a fixed even grid (19 directions, two relaxation rates, 3/16), the box moves through it (bounce at the true place of its faces, interpolated), force = momentum handed over at the links.
python lbm.py OUT.npz SCENE START RHO h dt [T]. Rows: t, mean force (3) and torque (3) of the outside on the fluid over the last .05."""
import sys, time, numpy as np, numba as nb
from scenes3 import scene3, HALF, ROOM
C = np.array([(0, 0, 0)]+[(s*(k == 0), s*(k == 1), s*(k == 2)) for k in range(3) for s in (1, -1)]+[c for a, b in ((0, 1), (0, 2), (1, 2)) for s in (1, -1) for q in (1, -1) for c in [tuple(s if k == a else s*q if k == b else 0 for k in range(3))]], np.int64)
W = np.array([1/3]+[1/18]*6+[1/36]*12); B = np.array([int(np.where((C == -c).all(1))[0][0]) for c in C]); H = np.array(HALF); J = nb.njit(parallel=True, fastmath=True, cache=True)
@nb.njit(fastmath=True)
def eq(i, r, u, v, w): c = 3*(C[i, 0]*u+C[i, 1]*v+C[i, 2]*w); return W[i]*(r+c+.5*c*c-1.5*(u*u+v*v+w*w))
@J
def collide(f, m, a, b):
    n0, n1, n2 = m.shape
    for x in nb.prange(n0):
        g = np.zeros(19)
        for y in range(n1):
            for z in range(n2):
                if m[x, y, z]: continue
                r = u = v = w = 0.
                for i in range(19): g[i] = f[i, x, y, z]; r += g[i]; u += C[i, 0]*g[i]; v += C[i, 1]*g[i]; w += C[i, 2]*g[i]
                for i in range(19):
                    j = B[i]; e, h = eq(i, r, u, v, w), eq(j, r, u, v, w); f[i, x, y, z] = g[i]-a*.5*(g[i]+g[j]-e-h)-b*.5*(g[i]-g[j]-e+h)
@nb.njit(fastmath=True)
def hit(p, d):                                                         # share of the way d from p (outside) to the box, box axes
    lo = 0.
    for k in range(3):
        if d[k] != 0: q = (-np.sign(d[k])*H[k]-p[k])/d[k]; lo = max(lo, q) if q <= 1 else lo
    return min(max(lo, 1e-3), 1.)
@J
def stream(f, g, m, h, c0, Q, V, w):                                   # V, w in cells a step
    n0, n1, n2 = m.shape; N = np.array([n0, n1, n2]); S = np.zeros((n0, 6))
    for x in nb.prange(n0):
        p = np.zeros(3); uw = np.zeros(3); pb = np.zeros(3); db = np.zeros(3); r = np.zeros(3); F = np.zeros(3)
        for y in range(n1):
            for z in range(n2):
                if m[x, y, z]: continue
                for i in range(19):
                    a, b, c = x-C[i, 0], y-C[i, 1], z-C[i, 2]; j = B[i]
                    if a < 0 or b < 0 or c < 0 or a >= n0 or b >= n1 or c >= n2: g[i, x, y, z] = f[j, x, y, z]; continue
                    if not m[a, b, c]: g[i, x, y, z] = f[i, a, b, c]; continue
                    p[0] = (x+.5)*h-c0[0]; p[1] = (y+.5)*h-c0[1]; p[2] = (z+.5)*h-c0[2]
                    for k in range(3): pb[k] = Q[0, k]*p[0]+Q[1, k]*p[1]+Q[2, k]*p[2]; db[k] = -h*(Q[0, k]*C[i, 0]+Q[1, k]*C[i, 1]+Q[2, k]*C[i, 2])
                    q = hit(pb, db)
                    for k in range(3): r[k] = p[k]/h-q*C[i, k]
                    uw[0] = V[0]+w[1]*r[2]-w[2]*r[1]; uw[1] = V[1]+w[2]*r[0]-w[0]*r[2]; uw[2] = V[2]+w[0]*r[1]-w[1]*r[0]; s = 6*W[i]*(C[i, 0]*uw[0]+C[i, 1]*uw[1]+C[i, 2]*uw[2]); o = f[j, x, y, z]; a, b, c = x+C[i, 0], y+C[i, 1], z+C[i, 2]
                    if q >= .5: v = (o+s)/(2*q)+(2*q-1)/(2*q)*f[i, x, y, z]
                    elif 0 <= a < n0 and 0 <= b < n1 and 0 <= c < n2 and not m[a, b, c]: v = 2*q*o+(1-2*q)*f[j, a, b, c]+s
                    else: v = o+s
                    g[i, x, y, z] = v
                    for k in range(3): F[k] = -(-C[i, k]-uw[k])*o+(C[i, k]-uw[k])*v                                     # on the fluid
                    for k in range(3): S[x, k] += F[k]
                    S[x, 3] += r[1]*F[2]-r[2]*F[1]; S[x, 4] += r[2]*F[0]-r[0]*F[2]; S[x, 5] += r[0]*F[1]-r[1]*F[0]
    return S
@J
def cover(m, h, c0, Q):
    n0, n1, n2 = m.shape
    for x in nb.prange(n0):
        for y in range(n1):
            for z in range(n2):
                a, b, c = (x+.5)*h-c0[0], (y+.5)*h-c0[1], (z+.5)*h-c0[2]; m[x, y, z] = abs(Q[0, 0]*a+Q[1, 0]*b+Q[2, 0]*c) < H[0] and abs(Q[0, 1]*a+Q[1, 1]*b+Q[2, 1]*c) < H[1] and abs(Q[0, 2]*a+Q[1, 2]*b+Q[2, 2]*c) < H[2]
def refill(g, old, new, h, c0, V, w):                                  # freed points: mean of the fluid neighbours, speed set to the body's
    for x in np.argwhere(old & ~new):
        nn = [tuple(x+c) for c in C[1:] if (x+c >= 0).all() and (x+c < old.shape).all() and not old[tuple(x+c)]]; k = np.mean([g[(slice(None),)+n] for n in nn], 0); u = C.T @ k; r = k.sum(); v = V+np.cross(w, (x+.5)-c0/h); g[(slice(None),)+tuple(x)] = k+[eq(i, r, *v)-eq(i, r, *u) for i in range(19)]
if __name__ == '__main__':
    out, name, start = sys.argv[1:4]; rho, h, dt = map(float, sys.argv[4:7]); T = float(sys.argv[7]) if len(sys.argv) > 7 else 1.6; Z = scene3(name, start, rho); n = tuple(int(round(a/h)) for a in ROOM); ty = np.float64 if np.prod(n) < 4e6 else np.float32
    nu = dt/rho/h**2; tp = 3*nu+.5; tm = .5+3/16/(tp-.5); print('cells', n, 'relaxation', tp, 'speed', dt/h, 'sound', h/dt/3**.5, flush=True); f = np.zeros((19,)+n, ty); g = f.copy(); c0, Q = Z['pose'](0.); m = np.zeros(n, bool); cover(m, h, c0, Q); rows = []; acc = np.zeros(6); K = int(round(.05/dt)); t0 = time.time(); un = rho*h**4/dt**2
    for k in range(1, int(round(T/dt))+1):
        V, w = Z['rate']((k-.5)*dt); V, w = np.array(V)*dt/h, np.array(w)*dt; collide(f, m, 1/tp, 1/tm); S = stream(f, g, m, h, c0, Q, V, w).sum(0); acc += np.r_[S[:3]*un, S[3:]*un*h]; c0, Q = Z['pose'](k*dt); old = m.copy(); cover(m, h, c0, Q); refill(g, old, m, h, c0, V, w); f, g = g, f
        if k % K == 0: rows.append(np.r_[k*dt, acc/K]); acc[:] = 0; np.savez(out, rows=np.array(rows)); print(np.round(rows[-1], 3), 'sec %.0f' % (time.time()-t0), flush=True)
        if not np.isfinite(S).all(): print('blew up'); break
