"""flow potential of the volume a disc loses, for rooms of any straight sides and standing discs: the same rule as in cz.py, sides taken from the scene; a standing disc is met by inversion in its circle"""
import math, numpy as np, mf, cz
from mf import J
IMAGE = False
def swell(X, cs, c, R, Hd, Hw):
    o = np.asarray(cs.o(c), float); src = (c[0], o); p = cz.seen(X, c[0], o)+Hd[0]*cz.foot(X, c[0], R[0], o)
    if cs.tgt: p = p-Hd[1]*cz.foot(X, c[1], R[1], c[0])
    D = []; E = []
    for a, n in cs.sides:
        d = J.lin((X-a)@n, *n); g = 2 if IMAGE else 1; q = X-g*((X-a)@n)[:, None]*n; fx = J.lin(q[:, 0], 1-g*n[0]*n[0], -g*n[0]*n[1]); fy = J.lin(q[:, 1], -g*n[0]*n[1], 1-g*n[1]*n[1])
        A = [(fx-z[0], fy-z[1]) for z in src]; k = [(x*n[1]-y*n[0])/(x*x+y*y) for x, y in A]; E.append(mf.seen(*A[0], *A[1])+d*(k[0]-k[1])*g); D.append(1/(d*d*d*d))
    T = sum(D[1:], D[0])
    for z, e in zip(D, E): p = p-Hw*(z/T)*e
    for b in cs.pil:
        x, y, r, d = mf.disc(X, c[b], R[b]); nx, ny = x/r, y/r; z = R[b]/r; f = R[b]*z if IMAGE else R[b]; A = [(nx*f+(c[b][0]-s[0]), ny*f+(c[b][1]-s[1])) for s in src]; k = [(u*ny-v*nx)/(u*u+v*v) for u, v in A]; u, v = c[b]-src[0], c[b]-src[1]; mid = math.atan2(v[0]*u[1]-u[0]*v[1], u@v)
        p = p-Hd[b]*(mf.seen(*A[0], *A[1])-mid+((1-z*z)*R[b] if IMAGE else d)*(k[0]-k[1]))
    u, e = mf.curl(p); return u/(2*math.pi), e/(2*math.pi)
