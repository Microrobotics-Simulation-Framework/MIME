"""quadrature of boxes near polygons: halved towards every corner, clipped exactly into convex parts, triangles"""
import numpy as np, numba as nb
from geo import *
@nb.njit(cache=True)
def clip(P, m, nx, ny, c):
    """part of a convex polygon where n.x >= c"""
    Q = np.empty((m+2, 2)); k = 0
    for i in range(m):
        j = (i+1) % m; a = P[i, 0]*nx+P[i, 1]*ny-c; b = P[j, 0]*nx+P[j, 1]*ny-c
        if a >= 0: Q[k] = P[i]; k += 1
        if (a > 0 and b < 0) or (a < 0 and b > 0): t = a/(a-b); Q[k] = P[i]+t*(P[j]-P[i]); k += 1
    return Q, (k if k > 2 else 0)
@nb.njit(cache=True)
def pquad(B, E, nin, corners, rmin, cuts, g, gw, cc):
    """B boxes (x, y, size, leaf); E rows (x, y, nx, ny outward, body, kind): kind 0 solid, 1 container, 2 outline to cut along only"""
    out = np.empty((8192, 4)); n = 0; ng = len(g)
    for ib in range(len(B)):
        st = [(B[ib, 0], B[ib, 1], B[ib, 2])]
        while st:
            x, y, s = st.pop(); sp = False
            for q in range(len(corners)):
                d = np.hypot(max(x-corners[q, 0], 0, corners[q, 0]-x-s), max(y-corners[q, 1], 0, corners[q, 1]-y-s))
                if s > cc*d+rmin[q]: sp = True; break
            if sp:
                h = s/2; st += [(x, y, h), (x+h, y, h), (x, y+h, h), (x+h, y+h, h)]; continue
            xs = [x, x+s]; ys = [y, y+s]
            for q in range(len(cuts)):
                a0, b0, a1, b1 = cuts[q]
                if a1 <= x or a0 >= x+s or b1 <= y or b0 >= y+s: continue
                for z in (a0, a1):
                    if x < z < x+s: xs.append(z)
                for z in (b0, b1):
                    if y < z < y+s: ys.append(z)
            xs.sort(); ys.sort()
            for i in range(len(xs)-1):
                for j in range(len(ys)-1):
                    if xs[i+1]-xs[i] <= 0 or ys[j+1]-ys[j] <= 0: continue
                    P0 = np.array([[xs[i], ys[j]], [xs[i+1], ys[j]], [xs[i+1], ys[j+1]], [xs[i], ys[j+1]]]); L = [(P0, 4)]; q = 0
                    while q < len(E) and L:
                        r = q
                        while r < len(E) and E[r, 4] == E[q, 4]: r += 1
                        kind = E[q, 5]; L2 = [(P0, 4)]; L2.pop()
                        for P, m in L:
                            R, mr = P, m
                            if kind == 1:
                                for e in range(q, r):
                                    R, mr = clip(R, mr, -E[e, 2], -E[e, 3], -(E[e, 0]*E[e, 2]+E[e, 1]*E[e, 3]))
                                    if mr == 0: break
                                if mr: L2.append((R, mr))
                                continue
                            for e in range(q, r):
                                c = E[e, 0]*E[e, 2]+E[e, 1]*E[e, 3]; Q, mq = clip(R, mr, E[e, 2], E[e, 3], c)
                                if mq: L2.append((Q, mq))
                                R, mr = clip(R, mr, -E[e, 2], -E[e, 3], -c)
                                if mr == 0: break
                            if mr and kind == 2: L2.append((R, mr))
                        L = L2; q = r
                    for P, m in L:
                        for k in range(1, m-1):
                            a = P[0]; b = P[k]-a; c = P[k+1]-P[k]; J = b[0]*c[1]-b[1]*c[0]
                            if J <= 1e-28: continue
                            if n+ng*ng > len(out): o2 = np.empty((2*len(out), 4)); o2[:n] = out[:n]; out = o2
                            for u in range(ng):
                                for v in range(ng):
                                    out[n, 0] = a[0]+g[u]*(b[0]+g[v]*c[0]); out[n, 1] = a[1]+g[u]*(b[1]+g[v]*c[1]); out[n, 2] = J*g[u]*gw[u]*gw[v]; out[n, 3] = B[ib, 3]; n += 1
    return out[:n].copy()
def crossings(a, b):
    R = []
    for V, T, L in zip(a.V, a.T, a.L):
        for V2, T2, L2, N2 in zip(b.V, b.T, b.L, b.N):
            e = T@N2
            if abs(e) < 1e-12: continue
            t = ((V2-V)@N2)/e; u = (V+t*T-V2)@T2
            if 0 <= t <= L and 0 <= u <= L2: R.append(V+t*T)
    return np.array(R).reshape(-1, 2)
def allpoints(tree, bodies, old=(), other=None, ng=6, cut=(), rcap=1e9):
    import lcore
    g, w = np.polynomial.legendre.leggauss(ng); g, w = (g+1)/2, w/2
    B, sw = lcore.boxes(tree, bodies, old, other); ce = B[:, :2]+B[:, 2:3]/2
    pol = np.zeros(len(B), bool); dis = np.zeros(len(B), bool)
    for b in list(bodies)+list(old):
        d = b.dist(ce) < .8*B[:, 2]
        if isinstance(b, Poly): pol |= d | (np.all([(ce-V)@N*(-1 if b.outer else 1) < 0 for V, N in zip(b.V, b.N)], 0) if not b.outer else np.any([(ce-V)@N*(-1) > 0 for V, N in zip(b.V, b.N)], 0))
        else: dis |= d
    # a leaf's boxes all go one way
    lf = B[:, 3].astype(int); bad = np.zeros(len(tree.L), bool); bad[lf[dis]] = True; hp = np.zeros(len(tree.L), bool); hp[lf[pol]] = True; use = hp[lf] & ~bad[lf] | ~(hp[lf] | bad[lf])
    rows = []; co = []; rm = []; k = 0
    for bs, old_ in ((bodies, False), (old, True)):
        for b in bs:
            if isinstance(b, Poly):
                if old_ and b.outer: continue
                for V, N in zip(b.V, b.N): rows.append([*V, *(N*(-1 if b.outer else 1)), k, 2 if old_ else 1 if b.outer else 0])
                co.append(b.V); rm.append(np.full(len(b.V), min(b.t*.01 if not b.outer else b.t*2e-4, rcap)))
            k += 1
    for bs in (list(bodies), [b for b in old if not b.outer]):     # places where two outlines cross are corners of the fluid too
        P = [b for b in bs if isinstance(b, Poly)]
        for i in range(len(P)):
            for j in range(i):
                X = crossings(P[i], P[j])
                if len(X): co.append(X); rm.append(np.full(len(X), min(min(P[i].t, P[j].t)*.01, rcap)))
    E = np.array(rows).reshape(-1, 6); co = np.concatenate(co) if co else np.zeros((0, 2)); rm = np.concatenate(rm) if rm else np.zeros(0)
    cu = np.array([[*b.V.min(0), *b.V.max(0)] for b in cut]).reshape(-1, 4)
    Q = pquad(B[use], E, 0, co, rm, cu, g, w, 1.)
    if (~use).any():
        C, E1 = pack(bodies); C2, E2 = pack(list(old)+list(cut)); Q = np.concatenate([Q, quad(B[~use], sw[~use], C, E1, C2, E2, g, w)])
    return Q[:, :2].copy(), Q[:, 2].copy(), Q[:, 3].astype(int)
