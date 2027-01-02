"""skin.py: ONE way to a skin made of pieces (start, end, half the angle turned through), the table's factor P, the size law and the one grid maker. From RULE.md and LAW.md (words only)."""
import numpy as np
from numba import njit
import table as tb, cut

@njit(cache=True, nogil=True, error_model='numpy')
def _jets(x, A, B, v, Q, L, m, more=1.):
    """x: points in the body's frame. -> S = 1/D^2 = sum of the shares, and q = 1/L^2 + sum 1/r_c^2, both as Taylor jets (m = 1, 3, 6)"""
    n = len(x); S = np.zeros((m, n), x.dtype); q = np.zeros((m, n), x.dtype); q[0] += 1/L**2
    for k in range(len(A)):
        tx, ty = B[k, 0]-A[k, 0], B[k, 1]-A[k, 1]; l = np.sqrt(tx*tx+ty*ty); h = l/2; tx /= l; ty /= l; nx, ny = ty, -tx; sn, cn = np.sin(v[k]), np.cos(v[k]); a = more*sn/(2*h); b = more*cn*cn/(8*h)
        for p in range(n):
            ux, uy = x[p, 0]-A[k, 0], x[p, 1]-A[k, 1]; wx, wy = x[p, 0]-B[k, 0], x[p, 1]-B[k, 1]; e1 = ux*tx+uy*ty; e2 = -(wx*tx+wy*ty); xi = (e1-e2)/2
            if e1.real < e2.real: y = ux*nx+uy*ny           # outwards = right of the way along the piece; read from the nearer end
            else: y = wx*nx+wy*ny
            z = (e1*e2-y*y)/(2*h); f = y*cn-z*sn; t = y*sn+z*cn; p2 = y*y+z*z; P = np.sqrt(p2); i3 = 1/(p2*P); i5 = i3/p2
            if t.real >= 0: s0 = (1+t/P)/(2*f*f)
            else: s0 = 1/(2*P*(P-t))
            g = 1+a*f; S[0, p] += s0*g+b/P
            if m == 1: continue
            if t.real >= 0: sf = -t*i3/(2*f)-2*s0/f
            else: sf = -2*s0*s0*f*(2-t/P)
            st = i3/2; Gf = sf*g+s0*a-b*f*i3; Gt = st*g-b*t*i3
            fx, fy, tX, tY = xi*sn/h, cn+y*sn/h, -xi*cn/h, sn-y*cn/h                   # slopes along (xi) and across (y)
            d1, d2 = Gf*fx+Gt*tX, Gf*fy+Gt*tY; S[1, p] += d1*tx+d2*nx; S[2, p] += d1*ty+d2*ny
            if m < 6: continue
            if t.real >= 0: sff = 1.5*t*i5+t*i3/(2*f*f)-2*sf/f+2*s0/(f*f)
            else: sff = -2*(2*s0*sf*f*(2-t/P)+s0*s0*(2-t/P)+s0*s0*f*f*t*i3)
            sft = -1.5*f*i5; stt = -1.5*t*i5; Hff = sff*g+2*sf*a+b*(3*f*f*i5-i3); Hft = sft*g+st*a+3*b*f*t*i5; Htt = stt*g+b*(3*t*t*i5-i3); c0 = Gf*sn/h-Gt*cn/h
            h11 = Hff*fx*fx+2*Hft*fx*tX+Htt*tX*tX+c0; h22 = Hff*fy*fy+2*Hft*fy*tY+Htt*tY*tY+c0; h12 = Hff*fx*fy+Hft*(fx*tY+fy*tX)+Htt*tX*tY
            S[3, p] += (h11*tx*tx+2*h12*tx*nx+h22*nx*nx)/2; S[4, p] += h11*tx*ty+h12*(tx*ny+ty*nx)+h22*nx*ny; S[5, p] += (h11*ty*ty+2*h12*ty*ny+h22*ny*ny)/2
    for c in range(len(Q)):
        for p in range(n):
            X, Y = x[p, 0]-Q[c, 0], x[p, 1]-Q[c, 1]; r = 1/(X*X+Y*Y); q[0, p] += r
            if m > 1: q[1, p] -= 2*X*r*r; q[2, p] -= 2*Y*r*r
            if m > 3: q[3, p] += 4*X*X*r**3-r*r; q[4, p] += 8*X*Y*r**3; q[5, p] += 4*Y*Y*r**3-r*r
    return S, q
@njit(cache=True, nogil=True)
def _turn(j, c, s):                                 # a jet in the body's frame -> in the room's
    m = len(j); o = j.copy()
    for p in range(j.shape[1]):
        if m > 1: o[1, p] = c*j[1, p]-s*j[2, p]; o[2, p] = s*j[1, p]+c*j[2, p]
        if m > 3: A, B, C = j[3, p], j[4, p], j[5, p]; o[3, p] = c*c*A-c*s*B+s*s*C; o[4, p] = 2*c*s*(A-C)+(c*c-s*s)*B; o[5, p] = s*s*A+c*s*B+c*c*C
    return o
class Skin:
    """pieces (ax, ay, bx, by, v), turned left, matter on the left"""
    curved = False; more = 1.                       # more 0: the planted fault, without the two added terms
    def __init__(s, pieces):
        p = np.array(pieces, float); s.A, s.B, s.v = p[:, :2].copy(), p[:, 2:4].copy(), p[:, 4].copy(); n = len(p); assert np.allclose(s.B, np.roll(s.A, -1, 0), atol=1e-14), 'outline not closed'
        s.B = np.roll(s.A, -1, 0).copy(); t = s.B-s.A; s.h = np.hypot(*t.T)/2; s.t = t/(2*s.h)[:, None]; s.nrm = np.c_[s.t[:, 1], -s.t[:, 0]]; phi = np.arctan2(t[:, 1], t[:, 0]); s.first, s.last = phi-s.v, phi+s.v      # directions of the way at start and end
        s.turn = (np.roll(s.first, -1)-s.last+np.pi) % (2*np.pi)-np.pi; s.sharp = abs(s.turn) > 1e-9; s.Q = s.B[s.sharp].reshape(-1, 2)           # joint i: end of piece i
        if (s.turn < -1e-9).any() or (s.v < 0).any(): raise SystemExit('STOP skin: hollow pieces or corners are not built')
        r = s.v > 0; s.mid, s.R = np.full((n, 2), np.nan), np.zeros(n); s.R[r] = s.h[r]/np.sin(s.v[r]); s.mid[r] = ((s.A+s.B)/2)[r]-s.nrm[r]*(s.h[r]/np.tan(s.v[r]))[:, None]
        x, w = np.polynomial.legendre.leggauss(20); a = i = 0.          # area and turning inertia about the body's origin, by the boundary
        for k in range(n):
            if s.v[k]: th = s.first[k]-np.pi/2+s.v[k]*(x+1); X = s.mid[k]+s.R[k]*np.c_[np.cos(th), np.sin(th)]; d = s.R[k]*s.v[k]*np.c_[-np.sin(th), np.cos(th)]
            else: X = (s.A[k]+s.B[k])/2+x[:, None]*(s.B[k]-s.A[k])/2; d = np.tile((s.B[k]-s.A[k])/2, (20, 1))
            c = tb.cr(X, d); a += (w*c).sum()/2; i += (w*c*(X*X).sum(1)).sum()/4
        s.area, s.inertia = a, i; u = np.linspace(0, np.pi, 3601)[:-1]; s.width = min(s._far(z)+s._far(z+np.pi) for z in u)
    def _far(s, z):                                 # furthest the outline goes in direction z
        e = np.array([np.cos(z), np.sin(z)]); o = (s.A@e).max()
        for k in np.flatnonzero(s.v > 0):
            if (z+np.pi/2-s.first[k]) % (2*np.pi) <= 2*s.v[k]: o = max(o, s.mid[k]@e+s.R[k])
        return o
    def local(s, x, cs): X, Y = x[:, 0]-cs[2], x[:, 1]-cs[3]; return np.stack([cs[0]*X+cs[1]*Y, cs[0]*Y-cs[1]*X], 1)
    def jets(s, x, cs, m, L, Q=None): z = s.local(x, cs); S, q = _jets(z, s.A, s.B, s.v, s.Q if Q is None else Q, L, m, s.more); return (S, q) if m == 1 else (_turn(S, cs[0], cs[1]), _turn(q, cs[0], cs[1]))
    def way0(s, x, cs):
        with np.errstate(all='ignore'): D = _jets(s.local(x, cs), s.A, s.B, s.v, s.Q[:0], 1., 1, s.more)[0][0]**-.5
        return np.where(np.isfinite(D), D, 0.)
def disc(R, n=2): a = 2*np.pi*np.arange(n)/n; P = R*np.c_[np.cos(a), np.sin(a)]; return Skin([(*p, *q, np.pi/n) for p, q in zip(P, np.roll(P, -1, 0))])
def poly(P): P = np.array(P, float); return Skin([(*a, *b, 0.) for a, b in zip(P, np.roll(P, -1, 0))])

# ---- LAW.md
def first_cell(D, mu, rho, dt): d = np.sqrt(mu*dt/rho); return (1/(D/100)**2+1/(d/4)**2)**-.5
def spread(s, n, W):                                # n cells, the first s, one factor, filling W exactly; even if s n >= W -> places, factor
    if s*n >= W*(1-1e-12): return W*np.arange(n+1)/n, 1.
    f = lambda g: s*np.expm1(n*np.log(g))/(g-1)-W; a, b = 1+1e-12, 10.
    for _ in range(200):
        c = (a+b)/2
        if f(c) > 0: b = c
        else: a = c
    z = np.r_[0, s*np.expm1(np.arange(1, n+1)*np.log(a))/(a-1)]; z[-1] = W; return z, a
PLAIN = [False]                                     # a check: RULE.md's line for mixed outlines left out (a straight piece begins with s at a smooth end too)
GRADE = [False]                                     # not in RULE.md: a round piece begins with the first cell s at a SHARP end and grows to its even part
def ends(s, c, W, sharp0, sharp1, g):               # cells along an arc of length W: even parts c, from a sharp end s, s g, s g^2 ... up to c; all stretched alike to fit
    n = max(0, int(np.ceil(np.log(c/s)/np.log(g)-1e-9))); up = s*g**np.arange(n); a = up if sharp0 else up[:0]; b = up[::-1] if sharp1 else up[:0]; m = int(np.ceil((W-a.sum()-b.sum())/c-1e-9)); return np.r_[a, np.full(m, (W-a.sum()-b.sum())/m), b]
def grid(k, s, L, fine=1):
    """k: Skin. s: first cell. fine 2: all counts doubled (the caller halves s)"""
    n = len(k.A); na = ns = 16*fine; dep, gd = spread(s, na, L); feet, dirs, piece, gs = [], [], [], []; parts = [max(1, int(np.ceil(64*fine*k.v[i]/np.pi-1e-9))) for i in range(n)]; cell = lambda i: 2*k.v[i]*k.R[i]/parts[i]
    for i in range(n):
        if k.v[i] > 0: c = parts[i]; u = np.arange(c+1)/c
        if k.v[i] > 0 and GRADE[0] and (k.sharp[i-1] or k.sharp[i]): u = np.r_[0, np.cumsum(ends(s, cell(i), 2*k.v[i]*k.R[i], k.sharp[i-1], k.sharp[i], spread(s, na, L)[1]))]; u /= u[-1]
        if k.v[i] > 0: th = k.first[i]-np.pi/2+2*k.v[i]*u; N = np.c_[np.cos(th), np.sin(th)]; X = k.mid[i]+k.R[i]*N; X[0], X[-1] = k.A[i], k.B[i]
        else:
            z = []
            for j, o in ((i-1, i-1), (i, (i+1) % n)): a, g = spread(cell(o) if not k.sharp[j] and k.v[o] > 0 and not PLAIN[0] else s, ns, k.h[i]); z.append(a); gs.append(g)
            u = np.r_[z[0], 2*k.h[i]-z[1][-2::-1]]; X = k.A[i]+u[:, None]*k.t[i]; X[-1] = k.B[i]; N = np.tile(k.nrm[i], (len(u), 1))
        if not k.sharp[i]: X, N = X[:-1], N[:-1]
        m = len(X); feet.append(X); dirs.append(N); piece += [i]*(m-int(k.sharp[i]))
        if k.sharp[i]:                              # fan: the rays strictly between the two sides' own, all from one foot
            c = int(np.ceil(np.degrees(k.turn[i])*fine/30-1e-9)); th = k.last[i]-np.pi/2+k.turn[i]*np.arange(1, c)/c; feet.append(np.tile(k.B[i], (c-1, 1))); dirs.append(np.c_[np.cos(th), np.sin(th)]); piece += [-1]*c
    F, N = np.concatenate(feet), np.concatenate(dirs); m = len(F); piece = np.array(piece); assert len(piece) == m                    # piece[j]: the piece under the cells between columns j and j+1; -1: a fan
    new = np.r_[piece[-1] != -1, piece[:-1] != -1]; num = np.cumsum(new)-1; num[num < 0] = num[-1]; ft = F[new]; nf = len(ft); X = np.concatenate([ft]+[F+d*N for d in dep[1:]]); no = lambda i, j: num[j % m] if i == 0 else nf+(i-1)*m+j % m; T, col = [], []
    for i in range(na):
        for j in range(m): p, q, r, t = no(i, j), no(i+1, j), no(i+1, j+1), no(i, j+1); c = [(p, q, r)] if p == t else [(p, q, r), (p, r, t)] if (i+j) % 2 else [(p, q, t), (q, r, t)]; T += c; col += [piece[j]]*len(c)
    G = tb.Grid(X, T); col = np.array(col); V = G.X[G.T]; hold = np.full(len(T), -1)
    for i in np.flatnonzero(k.v > 0): q = np.flatnonzero(col == i); hold[q[cut.reaches(V[q], k.mid[i], k.R[i])]] = i                  # triangles the true curve enters: they hold its middle and radius
    G.hold = hold; lay = np.r_[np.zeros(nf, int), np.repeat(np.arange(1, na+1), m)]; G.depth = dep[lay], np.concatenate([N[new]]+[N]*na); G.skin = np.arange(nf); G.rim = np.flatnonzero(lay == na); G.rim_side = np.flatnonzero((lay[G.E] == na).all(1)); G.skin_side = np.flatnonzero((lay[G.E] == 0).all(1)); G.hull = X[-m:]; G.rim_loop = G.rim
    G.free = np.ones(G.n, bool)
    for c in k.Q: j = int(np.hypot(*(ft-c).T).argmin()); G.free[3*j:3*j+3] = False
    G.inside = np.zeros(len(T), bool); G.said = dict(first=float(s), across=float(gd), along=float(max(gs)) if gs else 1., columns=m, corners=len(X), held=int((hold >= 0).sum()), held_deep=int((lay[G.T[hold >= 0]].min(1) > 0).sum())); return G
