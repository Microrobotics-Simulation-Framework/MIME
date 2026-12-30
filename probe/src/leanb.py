"""functions of a body (its wall factor, its layers) on a lattice the body carries: knot at its centre, axes along its first side; all else as R6LF2's leanb.py. Plane flow of a viscous fluid round rigid bodies: own small code.
speed = curl of psi; psi = sum over bodies of (rigid motion + free constant) x lift
      + quadratic lattice splines x (for each closed curve c, each k: G s_c x m_k(n_c), G the wall factor; and for each length L: s_c^3 (d_c - L (1 - exp(-d_c/L))) cut(d_c) x m_k(n_c)).
d_c = smooth distance to curve c = (half the integral of 1/r^3 over it)^(-1/2), exact at a flat wall; s_c = (1/d_c) / sum of all 1/d.
n_c = slope of d_c: the direction away from the wall, so m_k = 1, nx, ny (nk = 3; with nx^2-ny^2, 2 nx ny: nk = 5) tells faces apart for corners, round bodies and polygons alike.
Extra (lad): along each straight side c-e, for cells h/2, h/4 .. : (wall factor, layers) x share of the side in the distance x cubic splines in the way along the side, near its ends only (at=edge) or, same count, about its quarter places (at=quarter); reach away from the wall in step with their cell.
Least a/2 int |u - w|^2 + int D:D. Dense solve. Integration: columns fitted to the outline and to the lattice."""
import math, numpy as np, scipy.linalg as sl
from numba import njit
NK = 5
MINQ = 4
@njit(cache=True)
def _side(px, py, ax, ay, bx, by, o):
    """adds the integral of 1/r^3 over one side, with all slopes up to the third: v x y xx xy yy xxx xxy xyy yyy (own frame: t along, d across)"""
    L = math.sqrt((bx-ax)**2+(by-ay)**2); tx, ty = (bx-ax)/L, (by-ay)/L; nx, ny = -ty, tx; d = (px-ax)*nx+(py-ay)*ny; t1 = (px-bx)*tx+(py-by)*ty; t2 = (px-ax)*tx+(py-ay)*ty; d2 = d*d
    f = fd = fdd = f3 = ft = ftt = fdt = fttt = fttd = ftdd = 0.; far = t1*t2 > 0 and abs(d) < .05*min(abs(t1), abs(t2))
    for t, q in ((t2, 1.), (t1, -1.)):
        r2 = t*t+d2; r1 = 1/math.sqrt(r2); i3 = r1/r2; i5 = i3/r2; i7 = i5/r2
        ft += q*i3; ftt -= q*3*t*i5; fttt += q*(15*t*t*i7-3*i5); fdt -= q*3*d*i5; ftdd += q*(15*d2*i7-3*i5); fttd += q*15*t*d*i7
        if not far: f += q*t*r1/d2; fd -= q*t*(2*r1/(d2*d)+i3/d); fdd += q*t*(6*r1/(d2*d2)+3*i3/d2+3*i5); f3 -= q*t*(24*r1/(d2*d2*d)+12*i3/(d2*d)+9*i5/d+15*d*i7)
    if far:                                                                    # beyond the side's end: the same integral as a short series in d (no loss of digits)
        u, v = (t1, t2) if t1 > 0 else (-t2, -t1); c = 1.
        for k in range(8):
            m = 2+2*k; z = c*(u**-m-v**-m)/m; e = 2*k; c *= -(1.5+k)/(k+1); f += z*d**e
            if k: fd += z*e*d**(e-1); fdd += z*e*(e-1)*d**(e-2)
            if k > 1: f3 += z*e*(e-1)*(e-2)*d**(e-3)
    o[0] += f; o[1] += fd*nx+ft*tx; o[2] += fd*ny+ft*ty; o[3] += fdd*nx*nx+2*fdt*nx*tx+ftt*tx*tx; o[4] += fdd*nx*ny+fdt*(nx*ty+ny*tx)+ftt*tx*ty; o[5] += fdd*ny*ny+2*fdt*ny*ty+ftt*ty*ty
    o[6] += f3*nx**3+3*ftdd*nx*nx*tx+3*fttd*nx*tx*tx+fttt*tx**3; o[9] += f3*ny**3+3*ftdd*ny*ny*ty+3*fttd*ny*ty*ty+fttt*ty**3
    o[7] += f3*nx*nx*ny+ftdd*(nx*nx*ty+2*nx*ny*tx)+fttd*(tx*tx*ny+2*tx*ty*nx)+fttt*tx*tx*ty; o[8] += f3*nx*ny*ny+ftdd*(ny*ny*tx+2*nx*ny*ty)+fttd*(ty*ty*nx+2*tx*ty*ny)+fttt*tx*ty*ty
@njit(cache=True)
def _dist(W):
    """(W/2)^(-1/2) with its slopes up to the third"""
    a = W; f = (a[0]/2)**-.5; g = -.5*f/a[0]; h = -1.5*g/a[0]; k = -2.5*h/a[0]; x, y, xx, xy, yy = a[1], a[2], a[3], a[4], a[5]
    return np.array([f, g*x, g*y, g*xx+h*x*x, g*xy+h*x*y, g*yy+h*y*y, g*a[6]+3*h*x*xx+k*x**3, g*a[7]+h*(xx*y+2*x*xy)+k*x*x*y, g*a[8]+h*(yy*x+2*y*xy)+k*x*y*y, g*a[9]+3*h*y*yy+k*y**3])
@njit(cache=True)
def _mul(a, b):
    return np.array([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
@njit(cache=True)
def _fun(a, f, g, h): return np.array([f, g*a[1], g*a[2], g*a[3]+h*a[1]*a[1], g*a[4]+h*a[1]*a[2], g*a[5]+h*a[2]*a[2]])
@njit(cache=True)
def _inv(a): z = 1/a[0]; return _fun(a, z, -z*z, 2*z*z*z)
@njit(cache=True)
def shapes(X, seg, cur, nc, nk, Ls, D, gs, ct):
    """-> lifts H (points, curves, 6), shapes S (points, 1 + curves x moments x lengths, 6)"""
    n = len(X); nl = len(Ls); H = np.zeros((n, nc, 6)); no = nc*nk if gs else 1; S = np.zeros((n, no+nc*nk*nl, 6)); W = np.zeros((nc, 10)); d = np.zeros((nc, 10)); iv = np.zeros((nc, 6)); s = np.zeros((nc, 6)); m = np.zeros((NK, 6)); m[0, 0] = 1
    for i in range(n):
        W[:] = 0; T = np.zeros(6)
        for e in range(len(seg)): _side(X[i, 0], X[i, 1], seg[e, 0], seg[e, 1], seg[e, 2], seg[e, 3], W[cur[e]])
        for c in range(nc): d[c] = _dist(W[c]); iv[c] = _inv(d[c, :6]); T += iv[c]
        dl = _inv(T); G = np.zeros(6)
        for c in range(nc): s[c] = _mul(iv[c], dl); q = s[c, 0]; H[i, c] = _fun(s[c], q*q*(3-2*q), 6*q-6*q*q, 6-12*q)
        for c in range(nc):
            for b in range(c): G += 6*_mul(s[c], s[b])
        G = _mul(G, dl); j = no
        if not gs: S[i, 0] = G
        for c in range(nc):
            e = d[c]
            if nk > 1: m[1] = (e[1], e[3], e[4], e[6], e[7], e[8]); m[2] = (e[2], e[4], e[5], e[7], e[8], e[9])
            if nk > 3: m[3] = _mul(m[1], m[1])-_mul(m[2], m[2]); m[4] = 2*_mul(m[1], m[2])
            if gs:                                                             # the wall factor itself, apart by curve (its share) and by face (n)
                B = _mul(G, s[c])
                if gs > 1: B = _mul(B, s[c])
                for k in range(nk): S[i, c*nk+k] = _mul(B, m[k])
            if e[0] >= D and ct < 2: j += nk*nl; continue
            q = 1-(e[0]/D)**2; cu = _fun(e, q**3, -6*e[0]/D**2*q*q, -6/D**2*q*q+24*e[0]**2/D**4*q)
            if ct == 1: q = e[0]/D; cu = _fun(e, 1-q**4*(35-84*q+70*q*q-20*q**3), -140*q**3*(1-q)**3/D, -420*q*q*(1-q)**2*(1-2*q)/D**2)
            if ct == 2: cu = _fun(e, 1., 0., 0.)
            B = _mul(_mul(_mul(s[c], s[c]), s[c]), cu)
            for k in range(nk):
                Bk = _mul(B, m[k]) if k else B
                for l in range(nl):
                    y = e[0]/Ls[l]; x = math.exp(-y); g = e[0]+Ls[l]*math.expm1(-y); S[i, j] = _mul(Bk, _fun(e, g, -math.expm1(-y), x/Ls[l])); j += 1
    return H, S
@njit(cache=True)
def table(X, H, S, ref, cen, own, h, strain):
    """rows of speeds (and strains) of all functions of one lattice cell at its points. Order: 3 motions a body, constants, 9 splines x shapes"""
    n, nb, ns = len(X), len(ref), S.shape[1]; N = 4*nb+9*ns; T = np.zeros((4 if strain else 2, n, N)); f = np.zeros(6); bx = np.zeros((3, 3)); by = np.zeros((3, 3)); Q = np.zeros((nb+1, 9, 6))
    for i in range(n):
        for b in range(nb):
            x, y = X[i, 0]-ref[b, 0], X[i, 1]-ref[b, 1]
            for j in range(4):
                if j == 0: f[:] = (y, 0., 1., 0., 0., 0.)
                elif j == 1: f[:] = (-x, -1., 0., 0., 0., 0.)
                elif j == 2: f[:] = (-.5*(x*x+y*y), -x, -y, -1., 0., -1.)
                else: f[:] = (1., 0., 0., 0., 0., 0.)
                z = _mul(f, H[i, b+1]); c = 3*b+j if j < 3 else 3*nb+b; T[0, i, c] = z[2]; T[1, i, c] = -z[1]
                if strain: T[2, i, c] = z[5]-z[3]; T[3, i, c] = 2*z[4]
        for d in range(len(own)):                                                  # lattice 0: the room's; b: the one body b carries. own: corner of the cell x, y (own axes), centre x, y, cos, sin
            u, w = X[i, 0]-own[d, 2], X[i, 1]-own[d, 3]; cs, sn = own[d, 4], own[d, 5]
            hd = own[d, 6]
            for t, B in (((cs*u+sn*w-own[d, 0])/hd, bx), ((-sn*u+cs*w-own[d, 1])/hd, by)):
                B[0, 0] = .5*(1-t)**2; B[0, 1] = .5+t-t*t; B[0, 2] = .5*t*t; B[1, 0] = (t-1)/hd; B[1, 1] = (1-2*t)/hd; B[1, 2] = t/hd; B[2, 0] = 1/hd**2; B[2, 1] = -2/hd**2; B[2, 2] = 1/hd**2
            for p in range(3):
                for q in range(3):
                    k = 3*p+q; gx = bx[1, p]*by[0, q]; gy = bx[0, p]*by[1, q]; xx = bx[2, p]*by[0, q]; xy = bx[1, p]*by[1, q]; yy = bx[0, p]*by[2, q]
                    Q[d, k, 0] = bx[0, p]*by[0, q]; Q[d, k, 1] = cs*gx-sn*gy; Q[d, k, 2] = sn*gx+cs*gy; Q[d, k, 3] = cs*cs*xx-2*cs*sn*xy+sn*sn*yy; Q[d, k, 4] = cs*sn*(xx-yy)+(cs*cs-sn*sn)*xy; Q[d, k, 5] = sn*sn*xx+2*cs*sn*xy+cs*cs*yy
        for m in range(ns):
            s0, s1, s2, s3, s4, s5 = S[i, m]
            if s0 == 0 and s1 == 0 and s2 == 0: continue
            d = cen[m]
            for k in range(9):
                c = 4*nb+9*m+k; v = Q[d, k, 0]; vx = Q[d, k, 1]; vy = Q[d, k, 2]; T[0, i, c] = s2*v+s0*vy; T[1, i, c] = -(s1*v+s0*vx)
                if strain: T[2, i, c] = s5*v+2*s2*vy+s0*Q[d, k, 5]-s3*v-2*s1*vx-s0*Q[d, k, 3]; T[3, i, c] = 2*(s4*v+s1*vy+s2*vx+s0*Q[d, k, 4])
    return T
# ------------------------------------------------------------------ integration
@njit(cache=True)
def _pq(px, py, ax, ay, bx, by):
    ex, ey = bx-ax, by-ay; q = ex*ex+ey*ey; t = 0. if q == 0 else min(1., max(0., ((px-ax)*ex+(py-ay)*ey)/q)); return math.hypot(px-ax-t*ex, py-ay-t*ey)
@njit(cache=True)
def _tile_v(x0, x1, a, b, c, d, px, py):
    """distance of a point from the piece x0..x1 between y = a + b x and y = c + d x"""
    if x0 <= px <= x1 and a+b*px <= py <= c+d*px: return 0.
    r = _pq(px, py, x0, a+b*x0, x1, a+b*x1); r = min(r, _pq(px, py, x0, c+d*x0, x1, c+d*x1)); r = min(r, _pq(px, py, x0, a+b*x0, x0, c+d*x0)); return min(r, _pq(px, py, x1, a+b*x1, x1, c+d*x1))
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
        if max(wx, wy) <= 1 or len(z) > 6 and z[6] > 60: z = z.copy(); z[7] = wx; z[8] = wy; out.append(z); continue
        if wx > wy:
            for p, q in ((x0, xm), (xm, x1)): w = z.copy(); w[0] = p; w[1] = q; w[6] += 1; st.append(w)
        else: w = z.copy(); w[4] = .5*(a+c); w[5] = .5*(b+d); w[6] += 1; st.append(w); w = z.copy(); w[2] = .5*(a+c); w[3] = .5*(b+d); w[6] += 1; st.append(w)
    o = np.zeros((len(out), 8))
    for i in range(len(out)): o[i, :6] = out[i][:6]; o[i, 6:] = out[i][7:9]
    return o
@njit(cache=True)
def _wide(X, seg, cur, nc, sd, pl, hl, lr, Ls, D0, gs, col, T, strain, fill):
    """functions in a ladder of sizes along the sides. sd: side of each end; pl: place on the side (way from its first corner), direction (+1, -1), farthest centre inward (and outward).
    col (ends, levels, places, shapes): column or -1. fill False: only marks the columns met"""
    ns = len(seg); W = np.zeros((ns, 10)); Wc = np.zeros((nc, 10)); d = np.zeros((nc, 10)); iv = np.zeros((nc, 6)); s = np.zeros((nc, 6)); nl = len(Ls); R = col.shape[2]//2; F = np.zeros((1+nl, 6)); bs = np.zeros(4); b1 = np.zeros(4); b2 = np.zeros(4); be = np.zeros(6)
    for i in range(len(X)):
        W[:] = 0; Wc[:] = 0; dn = np.zeros(6)
        for e in range(ns): _side(X[i, 0], X[i, 1], seg[e, 0], seg[e, 1], seg[e, 2], seg[e, 3], W[e]); Wc[cur[e]] += W[e]
        for c in range(nc): d[c] = _dist(Wc[c]); iv[c] = _inv(d[c, :6]); dn += iv[c]
        dl = _inv(dn); G = np.zeros(6)
        for c in range(nc): s[c] = _mul(iv[c], dl)
        for c in range(nc):
            for b in range(c): G += 6*_mul(s[c], s[b])
        G = _mul(G, dl)
        for n in range(len(sd)):
            e = sd[n]; c = cur[e]; dc = d[c]
            if dc[0] >= D0*hl[0]: continue
            L = math.hypot(seg[e, 2]-seg[e, 0], seg[e, 3]-seg[e, 1]); tx, ty = (seg[e, 2]-seg[e, 0])/L*pl[n, 1], (seg[e, 3]-seg[e, 1])/L*pl[n, 1]; x0 = seg[e, 0]+(seg[e, 2]-seg[e, 0])*pl[n, 0]/L; y0 = seg[e, 1]+(seg[e, 3]-seg[e, 1])*pl[n, 0]/L
            t = (X[i, 0]-x0)*tx+(X[i, 1]-y0)*ty; ready = False
            for j in range(len(hl)):
                h = hl[j]; D = D0*h
                if dc[0] >= D: break
                u = t/h; i0 = int(math.floor(u))
                if i0+2 < -lr or i0-1 > lr: break
                if not fill:
                    for q in range(4):
                        k = i0-1+q
                        if abs(k) < lr and -pl[n, 3]-1e-9 <= k*h <= pl[n, 2]+1e-9:
                            for l in range(1+nl):
                                if l == 0 or Ls[l-1] <= h/2*(1+1e-9): col[n, j, k+R, l] = 1
                    continue
                if not ready:
                    ready = True; w = _mul(W[e, :6], _inv(Wc[c, :6])); F[0] = _mul(_mul(G, s[c]), w); S3 = _mul(_mul(_mul(s[c], s[c]), s[c]), w)
                    for l in range(nl): y = dc[0]/Ls[l]; x = math.exp(-y); F[1+l] = _mul(S3, _fun(dc, dc[0]+Ls[l]*math.expm1(-y), -math.expm1(-y), x/Ls[l]))
                v = u-i0; bs[0] = (1-v)**3/6; bs[1] = (3*v**3-6*v*v+4)/6; bs[2] = (-3*v**3+3*v*v+3*v+1)/6; bs[3] = v**3/6
                b1[0] = -(1-v)**2/2; b1[1] = (9*v*v-12*v)/6; b1[2] = (-9*v*v+6*v+3)/6; b1[3] = v*v/2; b2[0] = 1-v; b2[1] = 3*v-2; b2[2] = 1-3*v; b2[3] = v
                q = 1-(dc[0]/D)**2; cu = _fun(dc, q**3, -6*dc[0]/D**2*q*q, -6/D**2*q*q+24*dc[0]**2/D**4*q)
                for m in range(4):
                    k = i0-1+m
                    if abs(k) >= lr or not (-pl[n, 3]-1e-9 <= k*h <= pl[n, 2]+1e-9): continue
                    a = b1[m]/h; bb = b2[m]/h**2; be[:] = (bs[m], a*tx, a*ty, bb*tx*tx, bb*tx*ty, bb*ty*ty); z = _mul(cu, be)
                    for l in range(1+nl):
                        r = col[n, j, k+R, l]
                        if r < 0: continue
                        g = _mul(F[l], z); T[0, i, r] = g[2]; T[1, i, r] = -g[1]
                        if strain: T[2, i, r] = g[5]-g[3]; T[3, i, r] = 2*g[4]
def ends(P, at, h1):
    """ends of the straight sides of the bodies that lie between two real corners: number of the side, (place, direction, farthest centre inward, outward); and the places themselves"""
    sd, pl, V = [], [], []; k0 = len(P[0])
    for Q in P[1:]:
        n = len(Q); e = np.roll(Q, -1, 0)-Q; L = np.hypot(*e.T); f = np.roll(e, 1, 0); tu = np.abs(np.arctan2(f[:, 0]*e[:, 1]-f[:, 1]*e[:, 0], (e*f).sum(1)))
        for k in range(n):
            if tu[k] < .3 or tu[(k+1) % n] < .3: continue
            for v, g in ((0., 1.), (L[k], -1.)):
                if at == 'mid':
                    if g < 0: continue
                    v = L[k]/2; pl.append((v, g, L[k]/5, L[k]/5))
                elif at == 'even':
                    if g < 0: continue
                    v = L[k]/2; pl.append((v, g, 9e9, 9e9))
                elif at == 'edge': pl.append((v, g, L[k]/2, 9e9))
                else: v = v+g*L[k]/4; pl.append((v, g, L[k]/4, L[k]/4))
                sd.append(k0+k); V.append(Q[k]+e[k]/L[k]*v)
        k0 += n
    return np.array(sd, int), np.array(pl, float).reshape(-1, 4), np.array(V).reshape(-1, 2)
def area(P): q = np.roll(P, -1, 0); return .5*float((P[:, 0]*q[:, 1]-q[:, 0]*P[:, 1]).sum())
def corners(P, h, small):
    """corner points and the size down to which pieces shrink there: a share of the free width, for nearly straight corners (sides of a round body) half the shorter side"""
    V, lam = [], []; S = [(a, b, i, k) for i, Q in enumerate(P) for k, (a, b) in enumerate(zip(Q, np.roll(Q, -1, 0)))]
    for i, Q in enumerate(P):
        n = len(Q)
        for k in range(n):
            u, w = Q[k]-Q[k-1], Q[(k+1) % n]-Q[k]; lu, lw = np.hypot(*u), np.hypot(*w); tu = abs(math.atan2(u[0]*w[1]-u[1]*w[0], u@w)); V.append(Q[k])
            if tu < .3: lam.append(.5*min(lu, lw)); continue
            g = min(_pq(*Q[k], *a, *b) for a, b, j, l in S if not (j == i and l in (k, (k-1) % n))); lam.append(small*min(g, h, lu, lw))
    return np.array(V), np.array(lam)
def quad(P, off, h, lay, nq=10, small=.05, fac=2., own=(), BH=1., more=None, fl=1.):
    """points, weights, lattice cell of each"""
    E = [(a, b) for Q in P for a, b in zip(Q, np.roll(Q, -1, 0))]; lo = np.min([p for Q in P for p in Q], 0); hi = np.max([p for Q in P for p in Q], 0); xs = [p[0] for Q in P for p in Q]; gx = [off[0]+h*i for i in range(math.floor((lo[0]-off[0])/h), math.ceil((hi[0]-off[0])/h)+1)]; gy = [off[1]+h*i for i in range(math.floor((lo[1]-off[1])/h), math.ceil((hi[1]-off[1])/h)+1)]; xs += [x for x in gx if lo[0] < x < hi[0]]; L = []
    for a, b in E:
        if a[0] > b[0]: a, b = b, a
        if b[0]-a[0] < 1e-13: continue
        s = (b[1]-a[1])/(b[0]-a[0]); L.append((a[0], b[0], a[1]-s*a[0], s))
        for y in gy:
            if min(a[1], b[1]) < y < max(a[1], b[1]): xs.append(a[0]+(y-a[1])/s)
    W = []                                                                     # lines of the carried lattices: y = a + b x
    for cx, cy, an in own:
        for nx, ny in ((math.cos(an), math.sin(an)), (-math.sin(an), math.cos(an))):
            z = [nx*(x-cx)+ny*(y-cy) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
            hb = h*BH
            for k in range(math.ceil(min(z)/hb), math.floor(max(z)/hb)+1):
                v = nx*cx+ny*cy+k*hb
                if abs(ny) < 1e-13: xs.append(v/nx)
                else: W.append((v/ny, -nx/ny))
    A0 = np.array(W+[(g, 0.) for g in gy]+[(l[2], l[3]) for l in L]); a0, b0 = A0[:, 0], A0[:, 1]
    for a, b in W:
        k = abs(b0-b) > 1e-13*max(1, abs(b)); x = (a0[k]-a)/(b-b0[k]); y = a+b*x if abs(b) < 1 else a0[k]+b0[k]*x; xs += list(x[(x > lo[0]) & (x < hi[0]) & (y > lo[1]-1e-9) & (y < hi[1]+1e-9)])
    xs = np.array(sorted(xs)); xs = xs[np.r_[True, np.diff(xs) > 1e-12]]; L = np.array(L); T = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        m = .5*(x0+x1); q = L[(L[:, 0] < m) & (L[:, 1] > m)]; y = q[:, 2]+q[:, 3]*m; o = np.argsort(y); q = q[o]; y = y[o]
        for i in range(0, len(q)-1, 2):
            c = [(y[i], q[i, 2], q[i, 3])]+sorted([(g, g, 0.) for g in gy if y[i]+1e-12 < g < y[i+1]-1e-12]+[(a+b*m, a, b) for a, b in W if y[i]+1e-12 < a+b*m < y[i+1]-1e-12])+[(y[i+1], q[i+1, 2], q[i+1, 3])]
            for u, w in zip(c[:-1], c[1:]):
                if w[0]-u[0] > 1e-13: T.append((x0, x1, u[1], u[2], w[1], w[2], 0., 0., 0.))
    V, lam = corners(P, h, small); V, lam = (V, lam) if more is None else (np.concatenate([V, more[0]]), np.r_[lam, np.full(len(more[0]), more[1])]); seg, cur, sgn = sides(P); T = split(np.array(T), V, lam, seg, sgn, lay, fac); Z = []
    for k, z in np.ndenumerate(np.empty((nq+1, nq+1))):                        # pieces far smaller than allowed (cut by a corner of the outline or a lattice line) take fewer points a way
        nx, ny = k
        if min(k) < MINQ: continue
        t = T[(np.clip(np.ceil(MINQ+(nq-MINQ)*np.minimum(1, 2*T[:, 6])), MINQ, nq) == nx) & (np.clip(np.ceil(MINQ+(nq-MINQ)*np.minimum(1, 2*T[:, 7])), MINQ, nq) == ny)]
        if not len(t): continue
        (g, w), (gy_, wy_) = [((p+1)/2, q/2) for p, q in (np.polynomial.legendre.leggauss(nx), np.polynomial.legendre.leggauss(ny))]
        x = t[:, 0, None]+(t[:, 1]-t[:, 0])[:, None]*g; a = t[:, 2, None]+t[:, 3, None]*x; b = t[:, 4, None]+t[:, 5, None]*x; X = np.repeat(x[:, :, None], ny, 2); Y = a[:, :, None]+(b-a)[:, :, None]*gy_; W = (t[:, 1]-t[:, 0])[:, None, None]*w[:, None]*wy_*(b-a)[:, :, None]; Z.append(np.stack([X.ravel(), Y.ravel(), W.ravel()]))
    X, Y, W = np.concatenate(Z, 1); k = W > 0; X, Y, W = X[k], Y[k], W[k]
    return np.stack([X, Y], 1), W, np.stack([np.floor((X-off[0])/h), np.floor((Y-off[1])/h)], 1).astype(int)
def sides(P):
    """sides, their curve, sign that turns the normal into the fluid (curve 0 is the room)"""
    s, c, g = [], [], []
    for i, Q in enumerate(P): z = (1. if area(Q) > 0 else -1.)*(1 if i == 0 else -1); s += [[*a, *b] for a, b in zip(Q, np.roll(Q, -1, 0))]; c += [i]*len(Q); g += [z]*len(Q)
    return np.array(s, float), np.array(c), np.array(g)
def ring(c, r, n=96): t = 2*np.pi*(np.arange(n)+.5)/n; r = r/math.sqrt(math.sin(2*math.pi/n)/(2*math.pi/n)); return np.stack([c[0]+r*np.cos(t), c[1]+r*np.sin(t)], 1)   # same area as the disc
def lengths(h, a, cap=1/16, ratio=4.):
    """from the step's own length by factors of `ratio` up to half a cell; the smallest never over `cap` cells (0: no such bound)"""
    l = min(a**-.5 if a else 9e9, h*cap if cap else 9e9); o = []
    while l <= h/2*(1+1e-9): o.append(l); l *= ratio
    return np.array(o)
def groups(I):
    k = np.zeros(len(I), int)
    for c in I.T: k = k*1009+c+500
    o = np.argsort(k, kind='stable'); b = np.flatnonzero(np.diff(k[o]))+1; return np.split(o, b)
def least(Q):
    """angle of own axes least along the sides: smallest sum over sides of length x (cos^4 + sin^4). No number to choose; where no angle is better (ball) the first side's"""
    e = np.roll(Q, -1, 0)-Q; t = np.arctan2(e[:, 1], e[:, 0]); L = np.hypot(*e.T); z = -(L*np.exp(4j*(t-t[0]))).sum()
    return t[0]+(np.angle(z)/4 if abs(z) > 1e-6*L.sum() else 0.)
class Part:
    """matrix over the functions in use"""
    def __init__(s, A, u, N): s.A, s.u, s.N = A, u, N
    def __matmul__(s, x): o = np.zeros((s.N, *np.shape(x)[1:])); o[s.u] = s.A@x[s.u]; return o
class Space:
    """P: polygons, the room first; ref: reference points of the solids; a = density / step; w(X): old flow"""
    def __init__(s, P, ref, off=(0., 0.), h=1., a=0., nk=3, nq=12, w=None, Ls=None, reach=2., small=.05, ridge=1e-13, fac=1., gs=1, nat=1, ct=0, look='0,0,0', bh=1., lad='', lr=4, at='edge', lsm=1.):
        LOOK, BH = look, bh; own_ = look != 'room'
        s.P = [np.array(q, float) for q in P]; s.ref = np.array(ref, float).reshape(-1, 2); s.off = np.array(off, float); s.h, s.a, s.nk, s.D = h, a, nk, reach*h; s.Ls = lengths(h, a) if Ls is None else np.array(Ls, float); s.nb = nb = len(P)-1; s.seg, s.cur, s.sgn = sides(s.P); s.ridge = ridge
        lo = np.min(np.concatenate(s.P), 0); hi = np.max(np.concatenate(s.P), 0); s.lo = np.floor((lo-s.off)/h).astype(int); s.n1 = np.floor((hi-s.off)/h).astype(int)-s.lo+3; s.gs = gs; s.ct = ct; s.nat = nat; s.ns = (nb+1)*nk*(1+len(s.Ls)); assert gs
        nl = len(s.Ls); s.cen = np.r_[np.repeat(np.arange(nb+1), nk), np.repeat(np.arange(nb+1), nk*nl)]*own_; s.ang = [math.atan2(q[1, 1]-q[0, 1], q[1, 0]-q[0, 0]) for q in s.P[1:]]
        s.hs = [h]+[h*BH]*nb; s.lat = [(s.off[0], s.off[1], 0., s.lo, s.n1)]                          # origin, angle, first cell, functions a way
        r = int(math.ceil(1.1*np.hypot(*np.ptp(s.P[0], 0))/h/BH)); assert not own_ or all(np.hypot(*(s.P[0]-c).T).max() < (r-1)*h*BH for c in s.ref)                     # the same count at every pose: a body anywhere in the room, turned anyhow
        for b in range(nb*own_): s.lat.append((*s.ref[b], s.ang[b], np.array([-r, -r]), np.array([2*r+2, 2*r+2])))
        if own_: TU, SX, SY = [float(v) if v != 'least' else 0. for v in (LOOK if ',' in LOOK else 'least,0,0').split(',')]                       # look only: the carried lattice turned and shifted against the body
        if own_: s.ang = [least(q) for q in s.P[1:]] if LOOK[0] == 'l' else [v+TU for v in s.ang]; s.lat = s.lat[:1]+[(l[0]+h*BH*(SX*math.cos(v)-SY*math.sin(v)), l[1]+h*BH*(SX*math.sin(v)+SY*math.cos(v)), v, l[3], l[4]) for l, v in zip(s.lat[1:], s.ang)]
        s.hl = np.array([h/float(v) for v in lad.split('_')]) if lad else np.zeros(0); s.lr = lr; s.sd, s.pl, V = ends(s.P, at, 0); s.hl = s.hl if len(s.sd) else s.hl[:0]; s.V = V
        size = np.array([l[4][0]*l[4][1] for l in s.lat])[s.cen]; s.start = 4*nb+np.r_[0, np.cumsum(size)]; s.N0 = int(s.start[-1]); s.col = np.full((len(s.sd), len(s.hl), 2*lr+1, 1+len(s.Ls)), -1); fam = np.zeros(0, int)
        if len(s.hl):
            for n in range(len(s.sd)):
                for j, hh in enumerate(s.hl):
                    for k in range(-lr+1, lr):
                        if -s.pl[n, 3]-1e-9 <= k*hh <= s.pl[n, 2]+1e-9:
                            for l in range(1+len(s.Ls)):
                                if l == 0 or s.Ls[l-1] <= hh/2*(1+1e-9): s.col[n, j, k+lr, l] = 0
            q = np.nonzero(s.col == 0); s.col[q] = s.N0+np.arange(len(q[0])); fam = q[1]*(1+len(s.Ls))+q[3]
        s.nlad = len(fam); s.N = s.N0+s.nlad
        X, W, I = quad(s.P, s.off, h, s.Ls.min() if len(s.Ls) else h/16, nq, small, fac, [l[:3] for l in s.lat[1:]], BH, (V, lsm*s.hl.min()) if len(s.hl) else None); I = s.cells(X)
        if len(s.hl): d2 = np.stack([np.hypot(*(X-v).T) for v in V]); I = np.c_[I, d2.argmin(0), np.maximum(0, np.floor(np.log2(d2.min(0)/s.hl.min()))).astype(int)]
        s.I = I; s.npt = len(W); s.pts = (X, W); G = [(g, *s.index(I[g[0]], X[g])) for g in groups(I)]; use = np.unique(np.concatenate([np.arange(4*nb)]+[z[1] for z in G])); at_ = np.full(s.N, -1); at_[use] = np.arange(len(use)); nu = len(use); s.K = np.zeros((nu, nu)); s.M = np.zeros((nu, nu)) if a else None; s.r = np.zeros(s.N); s.c0 = 0.
        for g, ix, act in G:
            ij = I[g[0]]; jx = at_[ix]; K = 0.; M = 0.; r = 0.
            for u in range(0, len(g), 4000):
                q = g[u:u+4000]; v = np.sqrt(W[q]); T = s.rows(X[q], ij, True, act); A = np.concatenate([T[2], T[3]])*np.r_[v, v][:, None]; K = K+A.T@A
                if a:
                    B = np.concatenate([T[0], T[1]])*np.r_[v, v][:, None]; M = M+B.T@B
                    if w is not None: z = w(X[q])*v[:, None]; r = r+a*(B.T@np.r_[z[:, 0], z[:, 1]]); s.c0 += .5*a*(z**2).sum()
            s.K[np.ix_(jx, jx)] += K
            if a: s.M[np.ix_(jx, jx)] += a*M; s.r[ix] += r
        A = s.K+s.M if a else s.K; d = np.zeros(s.N); d[use] = A.diagonal(); s.i = i = np.flatnonzero(d > 1e-22*d.max()); s.q = 1/np.sqrt(d[i]); s.A = A[np.ix_(at_[i], at_[i])]*s.q*s.q[:, None]; del A; s.K = Part(s.K, use, s.N); s.M = Part(s.M, use, s.N) if a else None; n = 3*nb; assert (i[:n] == np.arange(n)).all(); s.n = len(i)-n; m = np.r_[np.zeros(4*nb, int), 1+np.repeat(np.arange(s.ns), size), 1+s.ns+fam]; top = np.zeros(s.ns+1+(fam.max()+1 if len(fam) else 0)); np.maximum.at(top, m, d); top[0] = 0; s.rg = (ridge*np.maximum(1, top[m[i]]*s.q**2) if nat else ridge*np.ones(len(i)))[n:]; s.ch = sl.cho_factor(s.A[n:, n:]+np.diag(s.rg), check_finite=False)
        s.nnz = int(np.count_nonzero(s.A)+len(i))//2                          # stored numbers: half the matrix
    def cells(s, X):
        o = []
        for (x, y, a, l, n), hd in zip(s.lat, s.hs): c, q = math.cos(a), math.sin(a); u, w = X[:, 0]-x, X[:, 1]-y; o += [np.floor((c*u+q*w)/hd), np.floor((-q*u+c*w)/hd)]
        return np.stack(o, 1).astype(int)
    def index(s, ij, X):
        b = 4*s.nb; L = [((ij[2*d]-l[3][0]+np.arange(3))[:, None]*l[4][1]+(ij[2*d+1]-l[3][1]+np.arange(3))).ravel() for d, l in enumerate(s.lat)]; ix = np.r_[np.arange(b), np.concatenate([s.start[m]+L[d] for m, d in enumerate(s.cen)])]
        if not len(s.hl): return ix, None
        c = np.full(s.col.shape, -1); _wide(X, s.seg, s.cur, s.nb+1, s.sd, s.pl, s.hl, s.lr, s.Ls, s.D/s.h, s.gs, c, np.zeros((1, 1, 1)), False, False); q = np.nonzero((c == 1) & (s.col >= 0)); act = np.full(s.col.shape, -1); act[q] = len(ix)+np.arange(len(q[0])); return np.r_[ix, s.col[q]], (act, len(q[0]))
    def rows(s, X, ij, strain, act):
        H, S = shapes(X, s.seg, s.cur, s.nb+1, s.nk, s.Ls, s.D, s.gs, s.ct); own = np.array([[ij[2*d]*s.hs[d], ij[2*d+1]*s.hs[d], l[0], l[1], math.cos(l[2]), math.sin(l[2]), s.hs[d]] for d, l in enumerate(s.lat)]); T = table(X, H, S, s.ref, s.cen, own, s.h, strain)
        if act is None or not act[1]: return T
        n = T.shape[2]; T = np.concatenate([T, np.zeros((*T.shape[:2], act[1]))], 2); _wide(X, s.seg, s.cur, s.nb+1, s.sd, s.pl, s.hl, s.lr, s.Ls, s.D/s.h, s.gs, act[0], T, strain, True); return T
    def solve(s, U, load=0.):
        """speeds of the bodies (columns) -> coefficients, force on the fluid"""
        n = 3*s.nb; U = np.asarray(U, float).reshape(n, -1); r = (s.r[s.i]*s.q)[:, None]*load; z = np.zeros((len(s.i), U.shape[1])); z[:n] = U/s.q[:n, None]; r = np.broadcast_to(r, z.shape); b = r[n:]-s.A[n:, :n]@z[:n]; y = sl.cho_solve(s.ch, b)
        for _ in range(0 if s.nat else 2): y += sl.cho_solve(s.ch, b-s.A[n:, n:]@y)
        z[n:] = y; F = (s.A[:n]@z-r[:n])/s.q[:n, None]; C = np.zeros((s.N, U.shape[1])); C[s.i] = z*s.q[:, None]; return C, F
    def R(s): return s.solve(np.eye(3*s.nb))[1]
    def vel(s, X, C):
        """speeds at points of the fluid"""
        o = np.zeros((len(X), 2)); I = s.cells(X)
        for g in groups(I):
            ix, act = s.index(I[g[0]], X[g]); c = C[ix]
            for u in range(0, len(g), 4000): q = g[u:u+4000]; T = s.rows(X[q], I[g[0]], False, act); o[q, 0] = T[0]@c; o[q, 1] = T[1]@c
        return o
def inpoly(X, P):
    c = np.zeros(len(X), bool)
    for a, b in zip(P, np.roll(P, -1, 0)):
        m = (a[1] > X[:, 1]) != (b[1] > X[:, 1])
        if m.any(): c[m] ^= X[m, 0] < (b[0]-a[0])*(X[m, 1]-a[1])/(b[1]-a[1])+a[0]
    return c
def old(S, C, q):
    """the last flow, with the bodies' own speeds inside them"""
    def w(X):
        o = np.zeros((len(X), 2)); todo = inpoly(X, S.P[0])
        for b in range(S.nb): m = inpoly(X, S.P[b+1]); y = X[m]-S.ref[b]; o[m] = np.stack([q[b, 0]-q[b, 2]*y[:, 1], q[b, 1]+q[b, 2]*y[:, 0]], 1); todo &= ~m
        if todo.any(): o[todo] = S.vel(X[todo], C)
        return o
    return w
def march(geo, rate, T, N, rho=100., off=(0., 0.), h=1., steps=None, **k):
    """geo(t) -> polygons, reference points; rate(t) -> (bodies, 3). Backward Euler, start from the slow flow"""
    dt = T/N; P, ref = geo(0.); q = np.array(rate(0.), float); S = Space(P, ref, off, h, 0., Ls=lengths(h, rho/dt), **k); C = S.solve(q.reshape(-1, 1))[0][:, 0]; o = {z: [] for z in ('t', 'F', 'K', 'Kw', 'Kd', 'D', 'P', 'n', 'pts')}
    for i in range(1, (steps or N)+1):
        t = i*dt; P, ref = geo(t); qn = np.array(rate(t), float); S1 = Space(P, ref, off, h, rho/dt, w=old(S, C, q), **k); x, F = S1.solve(qn.reshape(-1, 1), 1.); x, F = x[:, 0], F[:, 0]; K = .5*dt*x@(S1.M@x); Kw = dt*S1.c0
        for z, v in zip(o, (t, F.tolist(), K, Kw, K+Kw-dt*float(S1.r@x), float(x@(S1.K@x)), float(F@qn.ravel()), S1.n, S1.npt)): o[z].append(v)
        S, C, q = S1, x, qn
    return o
