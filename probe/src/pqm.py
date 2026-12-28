"""quadrature of boxes near polygons: halved towards every corner, clipped exactly into convex parts, triangles"""
import numpy as np, numba as nb
from geo import *
THIN = 1e-11; NMAX = 28
GA = np.zeros((NMAX+1, NMAX)); GW = np.zeros((NMAX+1, NMAX))
for _k in range(1, NMAX+1): _g, _w = np.polynomial.legendre.leggauss(_k); GA[_k, :_k] = (_g+1)/2; GW[_k, :_k] = _w/2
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
def pquad(B, E, LH, corners, rmin, cuts, ga, gwa, na, nb_, cc):
    """B boxes (x, y, size, leaf); E rows (x, y, nx, ny outward, body, kind): kind 0 solid, 1 container, 2 outline to cut along only"""
    out = np.empty((8192, 4)); n = 0
    for ib in range(len(B)):
        st = [(B[ib, 0], B[ib, 1], B[ib, 2])]
        while st:
            x, y, s = st.pop(); sp = False
            for q in range(len(corners)):
                d = np.hypot(max(x-corners[q, 0], 0, corners[q, 0]-x-s), max(y-corners[q, 1], 0, corners[q, 1]-y-s))
                if s > cc*d+rmin[q]: sp = True; break
            if sp:
                h = s/2; st += [(x, y, h), (x+h, y, h), (x, y+h, h), (x+h, y+h, h)]; continue
            xs = [x, x+s]; ys = [y, y+s]; fine = s < .3*LH[ib]; nb0 = nb_ if fine else na   # small boxes next to corners: fewer points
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
                            miss = False                                 # a piece wholly on one outer side stays whole
                            for e in range(q, r):
                                c = E[e, 0]*E[e, 2]+E[e, 1]*E[e, 3]; lo = 1e300
                                for i2 in range(mr): lo = min(lo, R[i2, 0]*E[e, 2]+R[i2, 1]*E[e, 3]-c)
                                if lo >= 0: miss = True; break
                            if miss: L2.append((R, mr)); continue
                            for e in range(q, r):
                                c = E[e, 0]*E[e, 2]+E[e, 1]*E[e, 3]; Q, mq = clip(R, mr, E[e, 2], E[e, 3], c)
                                if mq: L2.append((Q, mq))
                                R, mr = clip(R, mr, -E[e, 2], -E[e, 3], -c)
                                if mr == 0: break
                            if mr and kind == 2: L2.append((R, mr))
                        L = L2; q = r
                    for P, m in L:
                        ar = 0.; dm = 0.                                 # a strip of round-off between two parts of one solid is no fluid
                        for k in range(1, m-1):
                            ar += abs((P[k, 0]-P[0, 0])*(P[k+1, 1]-P[0, 1])-(P[k, 1]-P[0, 1])*(P[k+1, 0]-P[0, 0]))
                        for k in range(m): dm = max(dm, abs(P[k, 0]-P[0, 0])+abs(P[k, 1]-P[0, 1]))
                        if ar <= THIN*dm: continue
                        sl = np.log2(dm*dm/ar/4); ng = min(nb0+(int(np.ceil(1.5*sl))+1 if sl > 0 else 0), ga.shape[0]-1); g = ga[ng]; gw = gwa[ng]        # a slender piece carries fast flow along it: 3 points more each time it is 4 times longer
                        if m == 4 and P[0, 1] == P[1, 1] and P[1, 0] == P[2, 0] and P[2, 1] == P[3, 1] and P[3, 0] == P[0, 0]:      # upright rectangle
                            dx = P[1, 0]-P[0, 0]; dy = P[3, 1]-P[0, 1]
                            if n+ng*ng > len(out): o2 = np.empty((2*len(out), 4)); o2[:n] = out[:n]; out = o2
                            for u in range(ng):
                                for v in range(ng): out[n, 0] = P[0, 0]+dx*g[u]; out[n, 1] = P[0, 1]+dy*g[v]; out[n, 2] = dx*dy*gw[u]*gw[v]; out[n, 3] = B[ib, 3]; n += 1
                            continue
                        for k in range(1, m-1):
                            a = P[0]; b = P[k]-a; c = P[k+1]-P[k]; J = b[0]*c[1]-b[1]*c[0]
                            if J <= 1e-12*(b[0]*b[0]+b[1]*b[1]+c[0]*c[0]+c[1]*c[1])*1e-2: continue
                            if n+ng*ng > len(out): o2 = np.empty((2*len(out), 4)); o2[:n] = out[:n]; out = o2
                            for u in range(ng):
                                for v in range(ng):
                                    out[n, 0] = a[0]+g[u]*(b[0]+g[v]*c[0]); out[n, 1] = a[1]+g[u]*(b[1]+g[v]*c[1]); out[n, 2] = J*g[u]*gw[u]*gw[v]; out[n, 3] = B[ib, 3]; n += 1
    return out[:n].copy()
def layers(b, rmax, top):
    """outlines grown outwards round a solid thinner than the cells near it: the weight changes on the scale of its thickness"""
    out = []; z = .6*b.t
    while z < top: V = b.V+z*(np.roll(b.N, 1, 0)+b.N)/(1+np.sum(np.roll(b.N, 1, 0)*b.N, 1))[:, None]; out.append(V); z *= 3.5
    return out
def allpoints(tree, bodies, old=(), other=None, ng=9, cut=(), corners=None, oldcorners=None, nb=6, near=None):
    """points, weights, leaf. corners: (x, y, least box) of every corner of the wet outline"""
    import lcore
    g, w = GA[ng, :ng], GW[ng, :ng]
    B, sw = lcore.boxes(tree, bodies, old, other); ce = B[:, :2]+B[:, 2:3]/2
    pol = np.zeros(len(B), bool); dis = np.zeros(len(B), bool)
    for b in list(bodies)+list(old):
        d = b.dist(ce) < .8*B[:, 2]
        if isinstance(b, Poly): pol |= d | (np.all([(ce-V)@N*(-1 if b.outer else 1) < 0 for V, N in zip(b.V, b.N)], 0) if not b.outer else np.any([(ce-V)@N*(-1) > 0 for V, N in zip(b.V, b.N)], 0))
        else: dis |= d
    lf = B[:, 3].astype(int); bad = np.zeros(len(tree.L), bool); bad[lf[dis]] = True; hp = np.zeros(len(tree.L), bool); hp[lf[pol]] = True; use = hp[lf] & ~bad[lf] | ~(hp[lf] | bad[lf])      # a leaf's boxes all go one way
    rows = []; k = 0
    for bs, old_ in ((bodies, False), (old, True)):
        for b in bs:
            if isinstance(b, Poly) and not (old_ and b.outer):
                for V, N in zip(b.V, b.N): rows.append([*V, *(N*(-1 if b.outer else 1)), k, 2 if old_ else 1 if b.outer else 0])
            k += 1
    for b in bodies:                                                 # thin solids: cut along grown outlines too
        if isinstance(b, Poly) and not b.outer:
            m = b.dist(tree.X+tree.H[:, None]/2) < .8*tree.H; top = .7*tree.H[m].max() if m.any() else 0
            for V in layers(b, 0, top):
                for v, N in zip(V, b.N): rows.append([*v, *N, k, 2])
                k += 1
    E = np.array(rows).reshape(-1, 6); co = np.concatenate([c for c in (corners, oldcorners) if c is not None and len(c)] or [np.zeros((0, 3))])
    cu = np.array([[*b.V.min(0), *b.V.max(0)] for b in cut]).reshape(-1, 4)
    Q = pquad(B[use], E, tree.H[lf[use]], co[:, :2].copy(), co[:, 2].copy(), cu, GA, GW, ng, min(nb, ng), 1.)
    if (~use).any():
        C, E1 = pack(bodies); C2, E2 = pack(list(old)+list(cut)); Q = np.concatenate([Q, quad(B[~use], sw[~use], C, E1, C2, E2, g, w)])
    return Q[:, :2].copy(), Q[:, 2].copy(), Q[:, 3].astype(int)
