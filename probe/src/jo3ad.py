"""r8jo3's form behind mv3's door: its own functions, points, solver and settings (jo3.py = its form3.py, points3.py, avg3.py unchanged); here only the reading of its answer at any place"""
import numpy as np, numba as nb, time, math
import jo3, points3
@nb.njit(parallel=True, cache=False)
def gather(x, lo, h, nn, wall, F, off, num, base, C, still, out):
    """one lattice, several factors F (k, 10, n): adds the curl of F x (splines x numbers C, three parts); still: grad F x grad(splines x C)"""
    n = len(x); my, mz = nn[1]+3, nn[2]+3
    for th in nb.prange(16):
        v = np.zeros((3, 3, 4)); ix = np.zeros((3, 4), np.int64); S = np.zeros((3, 4))
        for p in range(n*th//16, n*(th+1)//16):
            ok = False
            for d in range(3): jo3.ends((x[p, d]-lo[d])/h, nn[d], wall[d], v[d], ix[d])
            for k in range(len(off)):
                f, fx, fy, fz = F[k, 0, p], F[k, 1, p], F[k, 2, p], F[k, 3, p]
                if f == 0. and fx == 0. and fy == 0. and fz == 0.: continue
                S[:] = 0
                for a in range(4):
                    for b in range(4):
                        for c in range(4):
                            i = num[off[k]+(ix[0, a]*my+ix[1, b])*mz+ix[2, c]]
                            if i < 0: continue
                            v0 = v[0, 0, a]*v[1, 0, b]*v[2, 0, c]; v1 = v[0, 1, a]*v[1, 0, b]*v[2, 0, c]/h; v2 = v[0, 0, a]*v[1, 1, b]*v[2, 0, c]/h; v3 = v[0, 0, a]*v[1, 0, b]*v[2, 1, c]/h
                            for m in range(1 if still else 3): w = C[i] if still else C[base+3*i+m]; S[m, 0] += w*v0; S[m, 1] += w*v1; S[m, 2] += w*v2; S[m, 3] += w*v3
                if still: out[p, 0] += fy*S[0, 3]-fz*S[0, 2]; out[p, 1] += fz*S[0, 1]-fx*S[0, 3]; out[p, 2] += fx*S[0, 2]-fy*S[0, 1]
                else: out[p, 0] += (fy*S[2, 0]+f*S[2, 2])-(fz*S[1, 0]+f*S[1, 3]); out[p, 1] += (fz*S[0, 0]+f*S[0, 3])-(fx*S[2, 0]+f*S[2, 1]); out[p, 2] += (fx*S[1, 0]+f*S[1, 1])-(fy*S[0, 0]+f*S[0, 2])
class JO3:
    def __init__(s, S, cell, opt): s.f = jo3.Form(S, cell, **opt); s.done = False
    def solve(s):
        f = s.f; t0 = time.time(); x, w, lab, rep = points3.points(f) if hasattr(points3, 'points') else jo3.points(f); t1 = time.time(); f.live(x[::7], lab[::7]); f.keep = f.N < 32000; f.build(x, w, lab); t2 = time.time(); npt = len(x); vol = float(sum(f.vol.values())); S = f.S; f.solve(math.sqrt(S.weight/S.al) if S.source else 1.); P = f.P; c = f.c; i = np.arange(1, 7); Mi = np.linalg.inv(P[np.ix_(i, i)])
        s.B = c[:, 1:]@Mi; s.A = c[:, 0]-s.B@P[i, 0]; s.S6, s.push = Mi, Mi@P[i, 0]; s.info = dict(n=int(f.N), pts=npt, res=0., warn=[str(v) for v in f.warn], gib=len(f.K.buf)*8/2**30, stored=len(f.K.buf), t=[round(v) for v in (t1-t0, t2-t1, time.time()-t2)], vol=vol); s.strip()
    def strip(s):
        f = s.f
        for k in 'K F c P G disk dg'.split(): f.__dict__.pop(k, None)
        f.S.source = None
    def flow(s, X, U):
        f = s.f; F, A, _ = f.water(X); C = s.A+s.B@U; out = np.zeros((len(X), 3)); num = f.num
        for l, L in enumerate(f.lat):
            lo, h, n, wall, _ = L; wall = np.array(wall if isinstance(wall, tuple) else (wall,)*3)
            for kind in (0, 1):
                fm = [z for z in f.fam if z[0] == l and z[5] == kind]
                if fm: gather(X, lo, h, n, wall, np.ascontiguousarray(F[[z[1] for z in fm], :4]), np.array([z[2] for z in fm]), num, f.nm+f.ng-3*f.ng, C if not kind else C[f.nm:], bool(kind), out)
        J = np.tensordot(C[:6], A[0], 1); out[:, 0] += J[2, 2]-J[1, 3]; out[:, 1] += J[0, 3]-J[2, 1]; out[:, 2] += J[1, 1]-J[0, 2]
        return out
