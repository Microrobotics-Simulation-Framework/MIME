"""thr.py: a made narrow throat. Fluid = the union of two equal balls (radius 3.3) that meet in one round window of diameter w on the lattice plane x = 0; walls: the balls' surfaces. Left leaves see the left ball, right leaves the right one; on the plane both give the same distance, so the weight is continuous.
The solver's files are unchanged: only the geometry handed to the assembly differs by side, and the loads are made up (six columns: flux forced through the window, two ways; two data made from random fields; two data that force no flux through it)."""
import re, inspect, numpy as np
import light, fd, bx, mg, mot, poses, faces
RB = 3.3
def parse(c): m = re.fullmatch(r't(\d+)L(\d)', c); return int(m[1]) / 1e4, int(m[2])       # the window's diameter in 1e-4 of the finest cell, levels
def side(a_, pl, u0, v0): return 0 if (pl if a_ == 0 else v0 if a_ == 1 else u0) < 0 else 1
def patch(c):
    w, L = parse(c); hL = 2.**-L; r = w * hL / 2; e = np.sqrt(RB**2 - r * r); mid = np.array([0., .47 * hL, .56 * hL]); far = np.array([1000., 0., 0.]); CS = [np.array([far, mid + [s * e, 0, 0]]) for s in (-1, 1)]; RR = np.array([1., RB])
    def split(f, per, ic, x0):
        def g(*q):
            q = list(q); left = x0(q)
            for s in (0, 1):
                m = np.flatnonzero(left if s == 0 else ~left)
                if len(m) == 0: continue
                p = list(q); p[ic] = CS[s]; p[ic + 1] = RR
                for i in per: p[i] = q[i][m].copy()
                f(*p)
                for i in per: q[i][m] = p[i]
        return g
    X1 = lambda q: q[3][0] + q[2] * q[0][:, 0] < 0                                          # fd.asm(leaf, K, h, org, C, R, ...)
    X2 = lambda q: q[2][0] + q[1] * q[0][:, 0] < 0                                          # the others (leaf, hk, org, C, R, ...)
    fd.asm = split(fd.asm, [0, 12] + list(range(14, 22)), 4, X1); bx.extents = split(bx.extents, [0, 1, 9, 10], 3, X2); bx.asm2 = split(bx.asm2, [0, 1] + list(range(13, 21)) + list(range(23, 31)), 3, X2); mot.asm6 = split(mot.asm6, [0, 1] + list(range(12, 20)) + [23, 24, 25], 3, X2)
    fq0 = bx.face_quad
    def fq(a, pl, u0, v0, hh, C, R, *z): return fq0(a, pl, u0, v0, hh, CS[side(a, pl, u0, v0)], RR, *z)
    wet0 = mg.wet
    def wet(S):
        bx.face_quad = fq
        try: return wet0(S)
        finally: bx.face_quad = fq0
    mg.wet = wet
    parts0 = faces.parts
    def parts(S):
        bx.face_quad = fq
        try: return parts0(S)
        finally: bx.face_quad = fq0
    faces.parts = parts; faces.asmF = split(faces.asmF, [0, 1] + list(range(8, 16)) + [17], 3, X2)
    src = inspect.getsource(light.Light).replace('near = np.maximum(0, np.maximum(lo - C[1], C[1] - lo - h))', 'CC = np.where(lo[:, :1] < 0, CS[0][1], CS[1][1]); near = np.maximum(0, np.maximum(lo - CC, CC - lo - h))').replace('C = np.array([off + ecc * d, off])', 'C = CS[0]')
    assert src.count('CS') == 3; ns = dict(np=np, fd=fd, gauss=light.gauss, CS=CS); exec(src, ns); LT = ns['Light']; d = np.array([1., 0, 0])
    light.build = lambda pose, L_, m, r_, h, ecc: (LT(1., RB, 0., mid, d, h, [(mid, m * h / 2**k) for k in range(1, L_ + 1)], [h] * (L_ + 1), r_), None, d)
    six0 = mot.six
    def six(S, Lf):
        F, G, D0, net = six0(S, Lf); g = np.random.default_rng(77); nl = len(S.leaf); X = np.array([(S.org + S.h0 / 2.**k * (np.array(x) + .5))[0] for k, x in S.leaf]); lf = X < 0; one = S.one[::4]; v = S.piv[:, 0]; Q = np.zeros((4 * nl, 6))
        # a datum in raw rows, turned into scaled ones: a unit net flux of leaf i is M_00 = c / one_i in its scaled mean row
        for s, t in ((lf, 1.), (~lf, -1.)): Q[4 * np.flatnonzero(s), 0] = t * v[s] / v[s].sum() / one[s]
        i, j = np.argmin(X + 1e-3 * abs(np.arange(nl) - nl / 2)), np.argmax(X); Q[4 * i, 1], Q[4 * j, 1] = 1 / one[i], -1 / one[j]
        z = g.standard_normal((Lf.n, 2)) / np.sqrt(Lf.kdiag)[:, None]; Q[:, 2:4] = Lf.B @ z
        for c_ in (4, 5):
            y = g.standard_normal(4 * nl)
            for s in (lf, ~lf): q = 4 * np.flatnonzero(s); y[q] -= one[s] * (one[s] @ y[q]) / (one[s] @ one[s])
            Q[:, c_] = y
        F = np.zeros((Lf.n, 6)); F[:, 5] = g.standard_normal(Lf.n) * np.sqrt(Lf.kdiag); Q /= np.linalg.norm(Q, axis=0); return F, np.column_stack([S.proj(q) for q in Q.T]), np.zeros((6, 6)), net
    mot.six = six; return fq, dict(off=mid, d=d, ecc=3.9, L=L)
