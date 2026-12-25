"""3-D slab as lay3.py with an uneven lower wall z = -h(x, y); cells of the first row between the wall and the plane z = 0."""
import numpy as np, scipy.linalg as sla, sys, time
from lay import gauss, lag
from lay3 import Slab
np.set_printoptions(linewidth=200, precision=3)
src = open(__file__.replace('tilt3.py', 't18.py')).read().split('def run(')[0]; exec(src)       # chain()
def ber(t): return np.array([(1 - t) ** 2, 2 * t * (1 - t), t * t]), np.array([-2 * (1 - t), 2 - 4 * t, 2 * t])
class Tilt(Slab):
    def __init__(s, n, hf, ebar, lens): s.hf = hf; s.eb = ebar; super().__init__(n, [ebar] + list(lens))
    def elem2(s, r, i, j):
        xq, wq = gauss(5); tq, wt = gauss(10); X = np.array([lag(x)[0] for x in xq]); Xd = np.array([lag(x)[1] for x in xq]); D = []; Bm = np.zeros((4, 81)); H = sum(s.lens[1:]); lo = sum(s.lens[1:r])
        for a in range(5):
            for b in range(5):
                h, hx, hy = s.hf(i + xq[a], j + xq[b])
                for t, w0 in zip(tq, wt):
                    if r == 0: z = -h * (1 - t); dz = h; tau = 1 + z / s.eb; l = s.eb
                    else: z = lo + s.lens[r] * t; dz = l = s.lens[r]; tau = t
                    s0 = h + z; s1 = H - z; den = s0 * s1 + s0 + s1; w = s0 * s1 / den; w_0 = (s1 / den) ** 2; w_1 = (s0 / den) ** 2
                    Z, Zt = ber(tau); W = wq[a] * wq[b] * w0 * dz; f = w * Z; fz = (w_0 - w_1) * Z + w * Zt / l; o = lambda A, B, C: np.einsum('i,j,k->ijk', A, B, C).ravel()
                    g = [o(Xd[a], X[b], f) + o(X[a], X[b], w_0 * hx * Z), o(X[a], Xd[b], f) + o(X[a], X[b], w_0 * hy * Z), o(X[a], X[b], fz)]
                    for p in range(3): v = np.zeros(81); v[p::3] = np.sqrt(2 * W) * g[p]; D.append(v)
                    for p, q in ((0, 1), (0, 2), (1, 2)): v = np.zeros(81); v[p::3] = g[q]; v[q::3] = g[p]; D.append(np.sqrt(W) * v)
                    dv = np.zeros(81)
                    for p in range(3): dv[p::3] = g[p]
                    for k, q in enumerate((1.0, xq[a] - .5, xq[b] - .5, tau - .5)): Bm[k] += W * q * dv
        D = np.array(D); return D.T @ D, Bm
    def assemble(s):
        K = np.zeros((s.N, s.N)); B = np.zeros((4 * s.n * s.n * s.R, s.N)); s.cellrows = {}; k = 0
        for r in range(s.R):
            for i in range(s.n):
                for j in range(s.n):
                    Ke, Be = s.elem2(r, i, j); d = s.dofs(r, i, j); K[np.ix_(d, d)] += Ke; B[k:k + 4, d] += Be; s.cellrows[(r, i, j)] = list(range(k, k + 4)); k += 4
        # the fourth row of a cell made orthogonal in size only by its own length; all rows to unit length
        s.S = 1 / np.sqrt(np.diag(K)); s.K = K * s.S[:, None] * s.S; B = B * s.S
        for k in range(0, len(B), 4): B[k:k + 4] /= np.linalg.norm(B[k:k + 4], axis=1)[:, None]
        s.B = B; import scipy.sparse as sp; s.Ks = sp.csr_matrix(s.K); U, sv, Vt = np.linalg.svd(B); s.sv = sv; s.Z = Vt[len(B) - 1:].T
def tri(x, n):
    x = x % n; return (x, 1.0) if x < n / 2 else (n - x, -1.0)
if __name__ == '__main__':
    n = int(sys.argv[1]); kind = sys.argv[2]
    for c in sys.argv[3:]:
        sl, e0 = [float(q) for q in c.split(',')]; t0 = time.time()
        if kind == 'oblique': hf = lambda x, y: (e0 + sl * (tri(x, n)[0] + .6 * tri(y, n)[0]), sl * tri(x, n)[1], .6 * sl * tri(y, n)[1]); eb = e0 + .8 * n * sl
        if kind == 'axis': hf = lambda x, y: (e0 + sl * tri(x, n)[0], sl * tri(x, n)[1], 0.0); eb = e0 + .5 * n * sl
        s = Tilt(n, hf, eb, [1.0, 0.63]); st = s.stars(); ch = [chain(s, a, j, r) for a in (0, 1) for j in range(n) for r in range(1, s.R)]; tb = s.tubes(flat=False)
        print('%s slope %.0e least %.0e n %d: rank gap %.1e/%.1e, stars least kept/dropped %.1e/%.1e, chain rows %.0e' % (kind, sl, e0, n, s.sv[-2], s.sv[-1], min(p[2][0] for p in st), max(p[2][1] for p in st), max(p[2][0] for p in ch)))
        for name, P in (('stars', st), ('stars + chains', st + ch), ('stars + tubes', st + tb), ('stars + both', st + ch + tb)):
            ev = s.spectrum(P); nz = ev[ev > 1e-9]; print('   %-15s zeros %d under 0.05: %d lowest %s' % (name, (ev < 1e-9).sum(), (nz < .05).sum(), nz[:10]), flush=True)
        print('   %.0f s' % (time.time() - t0))
