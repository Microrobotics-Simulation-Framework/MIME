"""r8jo3's form behind mv3's door: its own functions, points, solver and settings (jo3.py = its form3.py, points3.py, avg3.py unchanged); here only the reading of its answer at any place"""
import numpy as np, numba as nb, time, math
import jo3, points3
# for reading speeds only values and slopes are needed: a second copy of the module whose jets leave the second slopes out (their first four rows are the same numbers)
import importlib.util, os
_s = importlib.util.spec_from_file_location('jo3v', os.path.join(os.path.dirname(os.path.abspath(jo3.__file__)), 'jo3.py')); jo3v = importlib.util.module_from_spec(_s); _s.loader.exec_module(jo3v)
def _mul(a, b): o = np.zeros(np.broadcast(a, b).shape); o[0] = a[0]*b[0]; o[1:4] = a[1:4]*b[0]+a[0]*b[1:4]; return o
def _comp(a, f, g, h): o = np.zeros_like(a); o[0] = f; o[1:4] = g*a[1:4]; return o
jo3v.mul, jo3v.comp = _mul, _comp
opt = dict(cache=False, nogil=True); GX, GW = np.polynomial.legendre.leggauss(4)
@nb.njit(parallel=True, **opt)
def averages1(x, h, Rad, c, Qm, pat, pw, eta, nf=18):
    """x (n, 3); body box half sizes h, bend radius Rad (0: flat, axes Qm); pat (m, 6): axis of the face, its sign, ranges of the two others.
    -> W (n, 10) and sums N (n, 18, 10) of y - x, X, X + F (x - y), F with weight 1/r^pw and the weight's slopes; number of panels"""
    n = len(x); W = np.zeros((n, 10)); N = np.zeros((n, nf, 10)); cnt = np.zeros(n, np.int64); ng = len(GX)
    for i in nb.prange(n):
        st = np.empty((4000, 5)); m = 0; f = np.zeros(18); K = np.zeros(10); q = np.zeros(3); px, py, pz = x[i]
        for k in range(len(pat)): st[m, 0] = pat[k, 0] * pat[k, 1] + (.5 * pat[k, 1]); st[m, 1:] = pat[k, 2:]; m += 1
        while m:
            m -= 1; z = st[m, 0]; sg = 1. if z > 0 else -1.; a = int(abs(z)); u0, u1, v0, v1 = st[m, 1], st[m, 2], st[m, 3], st[m, 4]; b = (a + 1) % 3; e = (a + 2) % 3; q[a] = sg * h[a]; q[b] = .5 * (u0 + u1); q[e] = .5 * (v0 + v1)
            if Rad > 0: r = Rad - q[2]; t = q[0] / Rad; y0, y1, y2 = c[0] + r * math.sin(t), c[1] + q[1], c[2] + Rad - r * math.cos(t)
            else: y0 = c[0] + Qm[0, 0] * q[0] + Qm[0, 1] * q[1] + Qm[0, 2] * q[2]; y1 = c[1] + Qm[1, 0] * q[0] + Qm[1, 1] * q[1] + Qm[1, 2] * q[2]; y2 = c[2] + Qm[2, 0] * q[0] + Qm[2, 1] * q[1] + Qm[2, 2] * q[2]
            hu, hv = .5 * (u1 - u0), .5 * (v1 - v0); D = math.sqrt((px - y0)**2 + (py - y1)**2 + (pz - y2)**2); hm = max(hu, hv)
            if hm > eta * D and m < 3990 and hm > 1e-7:
                if hu > 2 * hv: w = q[b]; st[m] = np.array([z, u0, w, v0, v1]); st[m + 1] = np.array([z, w, u1, v0, v1]); m += 2
                elif hv > 2 * hu: w = q[e]; st[m] = np.array([z, u0, u1, v0, w]); st[m + 1] = np.array([z, u0, u1, w, v1]); m += 2
                else: w, s = q[b], q[e]; st[m] = np.array([z, u0, w, v0, s]); st[m + 1] = np.array([z, w, u1, v0, s]); st[m + 2] = np.array([z, u0, w, s, v1]); st[m + 3] = np.array([z, w, u1, s, v1]); m += 4
                continue
            cnt[i] += 1; ub, vb = q[b], q[e]
            for ia in range(ng):
                q[b] = ub + hu * GX[ia]
                for ib in range(ng):
                    q[e] = vb + hv * GX[ib]; w = GW[ia] * GW[ib] * hu * hv
                    if Rad > 0:
                        r = Rad - q[2]; t = q[0] / Rad; S, C = math.sin(t), math.cos(t); y0, y1, y2 = c[0] + r * S, c[1] + q[1], c[2] + Rad - r * C; g = Rad / r
                        if a != 0: w /= g
                        F = (g * C, 0., g * S, 0., 1., 0., -S, 0., C)
                    else:
                        y0 = c[0] + Qm[0, 0] * q[0] + Qm[0, 1] * q[1] + Qm[0, 2] * q[2]; y1 = c[1] + Qm[1, 0] * q[0] + Qm[1, 1] * q[1] + Qm[1, 2] * q[2]; y2 = c[2] + Qm[2, 0] * q[0] + Qm[2, 1] * q[1] + Qm[2, 2] * q[2]; F = (Qm[0, 0], Qm[1, 0], Qm[2, 0], Qm[0, 1], Qm[1, 1], Qm[2, 1], Qm[0, 2], Qm[1, 2], Qm[2, 2])
                    d0, d1, d2 = px - y0, py - y1, pz - y2; r2 = d0 * d0 + d1 * d1 + d2 * d2; k0 = w / (r2 * r2); k1 = -pw * k0 / r2;
                    K[0] = k0; K[1] = k1 * d0; K[2] = k1 * d1; K[3] = k1 * d2;
                    f[0], f[1], f[2] = -d0, -d1, -d2
                    if nf > 3:
                      for j in range(3): f[3 + j] = q[j]; f[6 + j] = q[j] + F[3 * j] * d0 + F[3 * j + 1] * d1 + F[3 * j + 2] * d2
                      for j in range(9): f[9 + j] = F[j]
                    for l in range(4): W[i, l] += K[l]
                    for j in range(nf):
                        fj = f[j]
                        for l in range(4): N[i, j, l] += fj * K[l]
    return W, N, cnt
jo3v.averages = averages1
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
    def __init__(s, S, cell, opt): s.f = jo3v.Form(S, cell, **opt); s.done = False
    def solve(s):
        f = s.f; t0 = time.time(); f.__class__ = jo3.Form; x, w, lab, rep = points3.points(f) if hasattr(points3, 'points') else jo3.points(f); t1 = time.time(); f.live(x[::7], lab[::7]); f.keep = f.N < 32000; f.build(x, w, lab); t2 = time.time(); npt = len(x); vol = float(sum(f.vol.values())); S = f.S; f.solve(math.sqrt(S.weight/S.al) if S.source else 1.); P = f.P; c = f.c; i = np.arange(1, 7); Mi = np.linalg.inv(P[np.ix_(i, i)])
        s.B = c[:, 1:]@Mi; s.A = c[:, 0]-s.B@P[i, 0]; s.S6, s.push = Mi, Mi@P[i, 0]; s.info = dict(n=int(f.N), pts=npt, res=0., warn=[str(v) for v in f.warn], gib=len(f.K.buf)*8/2**30, stored=len(f.K.buf), t=[round(v) for v in (t1-t0, t2-t1, time.time()-t2)], vol=vol); s.strip()
    def strip(s):
        f = s.f; f.__class__ = jo3v.Form
        for k in 'K F c P G disk dg'.split(): f.__dict__.pop(k, None)
        f.S.source = None
    def flow(s, X, U):
        f = s.f; F, A, _ = jo3v.Form.water(f, X); C = s.A+s.B@U; out = np.zeros((len(X), 3)); num = f.num
        for l, L in enumerate(f.lat):
            lo, h, n, wall, _ = L; wall = np.array(wall if isinstance(wall, tuple) else (wall,)*3)
            for kind in (0, 1):
                fm = [z for z in f.fam if z[0] == l and z[5] == kind]
                if fm: gather(X, lo, h, n, wall, np.ascontiguousarray(F[[z[1] for z in fm], :4]), np.array([z[2] for z in fm]), num, f.nm+f.ng-3*f.ng, C if not kind else C[f.nm:], bool(kind), out)
        J = np.tensordot(C[:6], A[0], 1); out[:, 0] += J[2, 2]-J[1, 3]; out[:, 1] += J[0, 3]-J[2, 1]; out[:, 2] += J[1, 1]-J[0, 2]
        return out
