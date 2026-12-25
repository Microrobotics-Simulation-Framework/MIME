import sys, numpy as np, scipy.linalg as sla
from lay3 import Slab
n = int(sys.argv[1]); es = [float(a) for a in sys.argv[2:]]
for e in es:
    s = Slab(n, [e, 1.0, 0.63]); pat = s.stars() + s.tubes(flat=('flat' in sys.argv[0]))
    def cyc(b):
        x = np.zeros_like(b)
        for C, Y, _ in pat: x[C] += Y @ (Y.T @ (b[C] - s.Ks[C] @ x))
        for C, Y, _ in reversed(pat): x[C] += Y @ (Y.T @ (b[C] - s.Ks[C] @ x))
        return x
    Z = s.Z; out = []
    for seed in (1, 2):
        rng = np.random.default_rng(seed); f = rng.standard_normal(s.N) if seed == 1 else np.cos(2 * np.pi * np.arange(s.N) / s.N)
        H = Z.T @ s.K @ Z; xd = Z @ np.linalg.solve(H, Z.T @ f)          # direct solve in the kernel for load f
        b = f.copy(); x = np.zeros(s.N); r = b.copy(); z = cyc(r); p = z.copy(); rz = r @ z; rz0 = rz; k = 0
        while k < 200 and rz > 1e-16 * rz0:
            Kp = s.Ks @ p; a = rz / (p @ Kp); x += a * p; r -= a * Kp; z = cyc(r); rz1 = r @ z; p = z + rz1 / rz * p; rz = rz1; k += 1
        out.append('CG %d err %.0e rows %.0e' % (k, np.sqrt((x - xd) @ s.K @ (x - xd) / (xd @ s.K @ xd)), abs(s.B @ x).max()))
    print('3-D n %d e %.0e stars + high tubes: %s' % (n, e, ' | '.join(out)), flush=True)
