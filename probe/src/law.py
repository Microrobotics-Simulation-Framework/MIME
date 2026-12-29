"""The roughness law as data, on the DIFFERENCE of two faces' speeds (seat R7CLW). Two numbers a pair: s (height of the roughness), c0 (its push x the time it acts, a viscosity).
x = closeness / s.  normal resistance per area  c0/s e^x/(e^x-1)^2  (= time x |slope| of the stored push p0/(e^x-1)); along the face  c0/s 1/(e^x-1). No threshold: at x > 40 it is under 1e-17.
Points: Gauss points on both faces of a pair (half weight each), partner = nearest place of the other face."""
import numpy as np, scipy.sparse as sp
def near(y, P):                                    # nearest place on a closed outline
    a, b = P, np.roll(P, -1, 0); d = b-a; o = np.zeros_like(y)
    for q in np.array_split(np.arange(len(y)), max(1, len(y)*len(P)//4000000+1)):
        t = np.clip(((y[q, None]-a)*d).sum(2)/(d*d).sum(1), 0, 1); z = a+t[..., None]*d; k = ((y[q, None]-z)**2).sum(2).argmin(1); o[q] = z[np.arange(len(q)), k]
    return o
def inward(P): d = np.roll(P, -1, 0)-P; l = np.hypot(*d.T); a = (P[:, 0]*np.roll(P[:, 1], -1)-np.roll(P[:, 0], -1)*P[:, 1]).sum(); return np.sign(a)*np.c_[-d[:, 1], d[:, 0]]/l[:, None]       # unit normal into the body, one a side
def inat(y, P):                                    # the same at places on the outline; at a corner the mean of its two sides
    N = inward(P); a, d = P, np.roll(P, -1, 0)-P; o = np.zeros_like(y)
    for q in np.array_split(np.arange(len(y)), max(1, len(y)*len(P)//4000000+1)): t = np.clip(((y[q, None]-a)*d).sum(2)/(d*d).sum(1), 0, 1); r = np.sqrt(((y[q, None]-a-t[..., None]*d)**2).sum(2)); w = r < 1e-11; w[np.arange(len(q)), r.argmin(1)] = True; m = w@N; o[q] = m/np.hypot(*m.T)[:, None]
    return o
def wall(y, room): d = np.c_[y[:, 0], room[0]-y[:, 0], y[:, 1], room[1]-y[:, 1]]; k = d.argmin(1); z = y.copy(); z[k == 0, 0] = 0; z[k == 1, 0] = room[0]; z[k == 2, 1] = 0; z[k == 3, 1] = room[1]; return z
def pairs(W, s, room, xmax=40., ng=4, walls=True):
    """W: outlines. -> list (i, j or -1 for a wall, places on i, partners, weights, closeness, unit normal i -> partner)"""
    u, w = np.polynomial.legendre.leggauss(ng); u, w = (u+1)/2, w/2; o = []
    for i, P in enumerate(W):
        for j in list(range(len(W)))+[-1]*walls:
            if j == i: continue
            f = (lambda y: near(y, W[j])) if j >= 0 else (lambda y: wall(y, room)); S = np.c_[P, np.roll(P, -1, 0)]; S = S[np.hypot(*(S[:, 2:]-S[:, :2]).T) > 0]; keep = []
            for _ in range(40):                    # halve a piece until it is short beside s + closeness
                if not len(S): break
                a, b = S[:, :2], S[:, 2:]; m = (a+b)/2; l = np.hypot(*(b-a).T); h = np.hypot(*(f(m)-m).T); far = h-l/2 > xmax*s; ok = l < .5*(s+h); keep.append(S[ok & ~far]); q = ~ok & ~far; S = np.r_[np.c_[a, m][q], np.c_[m, b][q]]
            S = np.concatenate(keep) if keep else np.zeros((0, 4))
            if not len(S): continue
            a, b = S[:, :2], S[:, 2:]; l = np.hypot(*(b-a).T); y = (a[:, None]+u[None, :, None]*(b-a)[:, None]).reshape(-1, 2); W_ = (l[:, None]*w).ravel()*(.5 if j >= 0 else 1.); z = f(y); h = np.hypot(*(z-y).T); o.append((i, j, y, z, W_, h, (z-y)/h[:, None], inat(y, P), inat(z, W[j]) if j >= 0 else None))
    return o
def cn(h, s, c0): x = h/s; return c0/s*np.exp(-x)/np.expm1(-x)**2
def ct(h, s, c0): return c0/s*np.exp(-h/s)/-np.expm1(-h/s)
def rows_form(sc, prs, s, c0, raw=0):              # rows of the least-squares system: root(weight) x difference of speeds; raw: the plain differences (normal, along) of each pair
    o = []
    def face(y, i, m): f = lambda e: (lambda G: (G[1], -G[0]))(sc.rows(y+e*m, np.full(len(y), i+1))); p, q = f(1.), f(2.); return 2*p[0]-q[0], 2*p[1]-q[1]     # own functions a hundredth and two of the gap inside, drawn to the face (error ~ (gap/100)^2 x second slope)
    for i, j, y, z, w, h, n, my, mz in prs:
        e = .01*np.minimum(h, .1)[:, None]; ux, uy = face(y, i, e*my)
        if j >= 0: vx, vy = face(z, j, e*mz); ux, uy = vx-ux, vy-uy
        if j < 0: ux, uy = -ux, -uy
        if raw: o.append([sp.diags(q[:, 0])@ux+sp.diags(q[:, 1])@uy for q in (n, np.c_[n[:, 1], -n[:, 0]])]); continue
        for k, q in ((cn(h, s, c0), n), (ct(h, s, c0), np.c_[n[:, 1], -n[:, 0]])): r = np.sqrt(w*k); o.append(sp.diags(r*q[:, 0])@ux+sp.diags(r*q[:, 1])@uy)
    if raw: return o
    return sp.vstack(o).toarray() if o else np.zeros((0, sc.N))
def dif_ref(R, prs):                               # the same differences in the reference: [(normal, along)] (points, loads)
    o = []
    for i, j, y, z, w, h, n, my, mz in prs:
        D = -R.phi(y, i); D = D+R.phi(z, j) if j >= 0 else D; x, y_ = D@R.u[:R.N], D@R.u[R.N:]; o.append([n[:, :1]*x+n[:, 1:]*y_, n[:, 1:]*x-n[:, :1]*y_])
    return o
def add_ref(R, prs, s, c0):
    K = 0
    for i, j, y, z, w, h, n, my, mz in prs:
        D = -R.phi(y, i); D = D+R.phi(z, j) if j >= 0 else D
        for k, q in ((cn(h, s, c0), n), (ct(h, s, c0), np.c_[n[:, 1], -n[:, 0]])): r = np.sqrt(w*k); A = sp.hstack([sp.diags(r*q[:, 0])@D, sp.diags(r*q[:, 1])@D]).tocsr(); K = K+A.T@A
    return K
