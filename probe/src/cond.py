"""stream-function form with shapes: spread of the eigenvalues, diagonal scaling and overlapping 3 x 3 spline patches (all shapes); conjugate-gradient steps"""
import sys, math, json
import numpy as np
import rim
cap = {}
o0 = rim.solve
def grab(arm, A0, A1, bl, bk, aL, aK, R, nm, nf, nn, ns=0):
    cap.update(A=A0, bl=bl, aL=aL, nn=nn, ns=ns, nm=nm, nf=nf, loc=rim.LOC[1].copy()); return dict(R=[[1.]], res=0, n=0, m=0)
rim.solve = grab
def cg(A, b, P, n=600, F=None, a0=0.):
    x = 0 * b; r = b.copy(); z = P(r); p = z.copy(); s = r @ z; t = s
    for i in range(n):
        q = A @ p; a = s / (p @ q); x += a * p; r -= a * q
        if F is not None:
            if abs(a0 - x @ b - x @ r - F) < 1e-3 * F: return i + 1
        z = P(r); u = r @ z
        if u < 1e-16 * t: return i + 1
        p = z + u / s * p; s = u
    return n
for kind, g, h in (('far', 13, 1.), ('box5', .1, 1.), ('box5', .001, 1.), ('edge', .1, 1.), ('edge', .001, 1.), ('chamber', .01, 1.), ('box5', .01, .5), ('box5', .01, .25)):
    for letter in ('Y', 'Z', 'S'):
        rim.run(kind, g, h, math.radians(25), (.37, .21), [letter + 'b:2']); nn, ns, nm, nf = cap['nn'], cap['ns'], cap['nm'], cap['nf']; L = cap['loc']; ok = (L[:, 0] < 2) & ((L[:, 1] == 0) | (letter == 'Z') | (letter == 'Y') & (L[:, 0] == 0))
        A = cap['A'][2 * nn:, 2 * nn:].tocsr(); d = A.diagonal(); use = np.flatnonzero((d > 1e-300) & np.repeat(ok, ns)); aL = cap['aL']; fx = np.arange(2 * nm, 2 * nm + nf); fm = np.arange(nm, 2 * nm); bl = cap['bl'][2 * nn:]
        M = np.block([[A[use][:, use].toarray(), bl[np.ix_(use, fx)]], [bl[np.ix_(use, fx)].T, aL[np.ix_(fx, fx)]]]); b = np.concatenate([bl[np.ix_(use, fm)], aL[np.ix_(fx, fm)]])[:, 1]; q = 1 / np.sqrt(np.diag(M)); M = M * q * q[:, None]; b = -b * q; n = len(M); e = np.linalg.eigvalsh(M)
        sid = np.r_[use % ns, np.full(nf, 10 ** 6 * rim.NJ2[0])]
        cols = rim.NJ2[0]; ix, jx = np.divmod(sid, cols); blocks = []
        for i in range(ix[:n - nf].max() + 1):
            for j in range(jx[:n - nf].max() + 1):
                k = np.flatnonzero((abs(ix - i) <= 1) & (abs(jx - j) <= 1)); k = k[k < n - nf]
                if len(k): blocks.append(k)
        blocks.append(np.arange(n - nf, n)); inv = []
        for k in blocks: w, V = np.linalg.eigh(M[np.ix_(k, k)]); m = w > 1e-12 * w[-1]; inv.append((k, (V[:, m] / w[m]) @ V[:, m].T))
        B = np.zeros((n, n))
        for k, v in inv: B[np.ix_(k, k)] += v
        a0 = aL[nm + 1, nm + 1]; W, V = np.linalg.eigh(M); m = W > 1e-13 * W[-1]; y = V[:, m].T @ b; F = a0 - (y * y / W[m]).sum()
        P = lambda r: B @ r; ev = np.linalg.eigvals(B @ M).real; big = ev[ev > 1e-8]; print(F, a0) if 0 else None
        print(json.dumps(dict(kind=kind, g=g, h=h, form=letter, n=n, diag_min=float(e[0]), diag_max=float(e[-1]), patch_min=float(big.min()), patch_max=float(big.max()), cg_patch=cg(M, b, P), force_diag=cg(M, b, lambda r: r, F=F, a0=a0), force_patch=cg(M, b, P, F=F, a0=a0))), flush=True)
