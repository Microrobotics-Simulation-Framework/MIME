"""points and weights in a stuff: pieces halved until small against the distance to corners, faces and the thinnest layer"""
import math, numpy as np
from numba import njit
from .kern import _pq, _tile_v
from .opt import OPT
def corners(g, h, small):
    """as in form B; a point where three stuffs meet counts as a corner; points that touch have distance to the next side, not zero"""
    V, lam = [], []; P = g.poly; S = [(a, b) for Q in P for a, b in zip(Q, np.roll(Q, -1, 0))]; A = np.array(S)
    for Q, fl in zip(P, g.flag):
        n = len(Q)
        for k in range(n):
            u, w = Q[k]-Q[k-1], Q[(k+1) % n]-Q[k]; lu, lw = np.hypot(*u), np.hypot(*w); tu = abs(math.atan2(u[0]*w[1]-u[1]*w[0], u@w)); V.append(Q[k])
            if tu < .3 and not fl[k]: lam.append(OPT['weak']*min(lu, lw)); continue
            a, b = A[:, 0], A[:, 1]; e = b-a; t = np.clip(((Q[k]-a)*e).sum(1)/(e*e).sum(1), 0, 1); d = np.hypot(*(Q[k]-a-t[:, None]*e).T); d = d[d > 1e-9]; lam.append(small*min(d.min(), h, lu, lw) if len(d) else small*min(h, lu, lw))
    for p, l in getattr(g, 'nod', []): V.append(p); lam.append(OPT['nlam']*l)          # the filling changes its slope at a node
    return np.array(V), np.array(lam)
@njit(cache=True)
def split(T0, V, lam, seg, sgn, lay, fac):
    """halve pieces until each is small against its distance to every corner, and thin against its distance to every wall plus the thinnest layer"""
    st = [T0[i].copy() for i in range(len(T0))]; out = []; tiny = 0
    while len(st):
        z = st.pop(); x0, x1, a, b, c, d = z[0], z[1], z[2], z[3], z[4], z[5]; xm = .5*(x0+x1); hy = (c+d*xm)-(a+b*xm); sx = (x1-x0)*math.sqrt(1+max(b*b, d*d)); sl = min(abs(b), abs(d)) if b*d > 0 else 0.; sy = hy/math.sqrt(1+sl*sl); wx = wy = 0.
        for i in range(len(V)):
            r = fac*max(_tile_v(x0, x1, a, b, c, d, V[i, 0], V[i, 1]), lam[i]); wx = max(wx, sx/r); wy = max(wy, sy/r)
        P = ((x0, a+b*x0), (x1, a+b*x1), (x0, c+d*x0), (x1, c+d*x1))
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; L = math.hypot(bx-ax, by-ay); nx, ny = -(by-ay)/L*sgn[e], (bx-ax)/L*sgn[e]; lo = 1e300; hi = -1e300; r = 1e300
            for x, y in P: q = (x-ax)*nx+(y-ay)*ny; lo = min(lo, q); hi = max(hi, q); r = min(r, _pq(x, y, ax, ay, bx, by))
            if hi <= 0: continue
            r = min(r, _tile_v(x0, x1, a, b, c, d, ax, ay), _tile_v(x0, x1, a, b, c, d, bx, by))
            if hi-lo > 3*lay+fac*r:
                k = (hi-lo)/(3*lay+fac*r); ex = abs((x1-x0)*(nx+.5*(b+d)*ny)); ey = abs(hy*ny)
                if ex > ey: wx = max(wx, k)
                else: wy = max(wy, k)
        if max(wx, wy) <= 1 or z[6] > 60: q = np.zeros(8); q[:6] = z[:6]; q[6] = wx; q[7] = wy; out.append(q); continue
        if wx > wy:
            for p, q in ((x0, xm), (xm, x1)): w = z.copy(); w[0] = p; w[1] = q; w[6] += 1; st.append(w)
        else: w = z.copy(); w[4] = .5*(a+c); w[5] = .5*(b+d); w[6] += 1; st.append(w); w = z.copy(); w[2] = .5*(a+c); w[3] = .5*(b+d); w[6] += 1; st.append(w)
    o = np.zeros((len(out), 8))
    for i in range(len(out)): o[i] = out[i]
    return o
def quad(g, off, h, lay, nq, small, fac):
    """points, weights, lattice cell of each"""
    P = g.poly; E = [(a, b) for Q in P for a, b in zip(Q, np.roll(Q, -1, 0))]; lo = np.min([p for Q in P for p in Q], 0); hi = np.max([p for Q in P for p in Q], 0); xs = [p[0] for Q in P for p in Q]; gx = [off[0]+h*i for i in range(math.floor((lo[0]-off[0])/h), math.ceil((hi[0]-off[0])/h)+1)]; gy = [off[1]+h*i for i in range(math.floor((lo[1]-off[1])/h), math.ceil((hi[1]-off[1])/h)+1)]; xs += [x for x in gx if lo[0] < x < hi[0]]; L = []
    for a, b in E:
        if a[0] > b[0]: a, b = b, a
        if b[0]-a[0] < 1e-13: continue
        s = (b[1]-a[1])/(b[0]-a[0]); L.append((a[0], b[0], a[1]-s*a[0], s))
        for y in gy:
            if min(a[1], b[1]) < y < max(a[1], b[1]): xs.append(a[0]+(y-a[1])/s)
    xs = np.array(sorted(xs)); xs = xs[np.r_[True, np.diff(xs) > 1e-12]]; L = np.array(L); T = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        m = .5*(x0+x1); q = L[(L[:, 0] < m) & (L[:, 1] > m)]; y = q[:, 2]+q[:, 3]*m; o = np.argsort(y); q = q[o]; y = y[o]
        for i in range(0, len(q)-1, 2):
            c = [(y[i], q[i, 2], q[i, 3])]+[(g, g, 0.) for g in gy if y[i]+1e-12 < g < y[i+1]-1e-12]+[(y[i+1], q[i+1, 2], q[i+1, 3])]
            for u, w in zip(c[:-1], c[1:]):
                if w[0]-u[0] > 1e-13: T.append((x0, x1, u[1], u[2], w[1], w[2], 0.))
    V, lam = corners(g, h, small); seg = np.array([[*a, *b] for a, b in E]); T = split(np.array(T), V, lam, seg, np.ones(len(seg)), lay, fac); n = [np.clip(np.ceil(nq*1.763/np.arccosh(1+2/np.maximum(T[:, k]*OPT['wq'], 1e-9))), OPT['nmin'], nq).astype(int) if OPT['thin'] else np.full(len(T), nq) for k in (6, 7)]; o = []
    for nx, ny in {(int(a), int(b)) for a, b in zip(*n)}:                      # fewer points in pieces much smaller than they need to be: the same error
        t = T[(n[0] == nx) & (n[1] == ny)]; u, w = np.polynomial.legendre.leggauss(nx); v, z = np.polynomial.legendre.leggauss(ny); u = (u+1)/2; v = (v+1)/2; w = w/2; z = z/2
        x = t[:, 0, None]+(t[:, 1]-t[:, 0])[:, None]*u; a = t[:, 2, None]+t[:, 3, None]*x; b = t[:, 4, None]+t[:, 5, None]*x; o.append(np.stack([np.repeat(x[:, :, None], ny, 2), a[:, :, None]+(b-a)[:, :, None]*v, (t[:, 1]-t[:, 0])[:, None, None]*w[:, None]*z*(b-a)[:, :, None]], 3).reshape(-1, 3))
    o = np.concatenate(o); o = o[o[:, 2] > 0]; X = o[:, :2]; return X, o[:, 2], np.floor((X-off)/h).astype(int)