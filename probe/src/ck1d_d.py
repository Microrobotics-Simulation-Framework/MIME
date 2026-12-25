"""1-D check: refinement of the two split forms and the plain form at soft values of the compliance."""
import numpy as np
src = open(__file__.replace("ck1d_d.py", "ck1d_b.py")).read().split("def solve")[0]
src = src.replace("Lx, N, xb = 3.0, 100, 2.207", "import sys\nLx, N, xb = 3.0, NCELL, 2.207")

def run(ncell, eps_list):
    env = {}
    exec(src.replace("NCELL", str(ncell)), env)
    out = {}
    for form in ("A", "L"):
        MV, K, r0, nf = env["build"](1.013, form)
        for eps in eps_list:
            s = np.ones(len(r0)); s[nf:] = np.sqrt(eps)
            H = MV * s[:, None] * s[None, :]; H[nf:, nf:] += K[nf:, nf:]
            out[(form, eps)] = np.linalg.solve(H, s * r0)[0]
    return out

def plain(ncell, eps_list):
    from numpy.polynomial.legendre import leggauss
    Lx, xa, xb, rf, rs, eta, dt = 3.0, 1.013, 2.207, 1.0, 2.0, 1.0, 0.1
    h = Lx / ncell; nodes = np.linspace(0, Lx, ncell + 1)
    brk = np.unique(np.concatenate([nodes, [xa, xb]])); g, gw = leggauss(4)
    n = ncell - 1
    M = np.zeros((n, n)); V = np.zeros((n, n)); K = np.zeros((n, n)); r = np.zeros(n); bm = np.zeros(n)
    for a, b in zip(brk[:-1], brk[1:]):
        x = (a + b) / 2 + (b - a) / 2 * g; wq = (b - a) / 2 * gw
        e = min(int((a + b) / 2 / h), ncell - 1); inb = xa < (a + b) / 2 < xb
        rho = rs if inb else rf
        f = (1 + 3 * np.sin(2 * np.pi * x / Lx)) if inb else 0.5 + 0 * x
        ph = [1 - (x - nodes[e]) / h, (x - nodes[e]) / h]; dph = [-1 / h, 1 / h]
        for i in (0, 1):
            I = e + i - 1
            if not 0 <= I < n: continue
            r[I] += (wq * dt * f * ph[i]).sum()
            if inb: bm[I] += (wq * ph[i]).sum() / (xb - xa)
            for j in (0, 1):
                J = e + j - 1
                if not 0 <= J < n: continue
                M[I, J] += (wq * rho * ph[i] * ph[j]).sum()
                if inb: K[I, J] += dt * dt * dph[i] * dph[j] * (b - a)
                else: V[I, J] += dt * eta * dph[i] * dph[j] * (b - a)
    return {eps: bm @ np.linalg.solve(M + V + K / eps, r) for eps in eps_list}

EPS = (1.0, 1e-2)
ref = plain(1600, EPS)
print("reference (plain form, 1600 cells): " + "  ".join(f"eps {e:.0e}: {ref[e]:.10f}" for e in EPS))
for nc in (50, 100, 200, 400, 800):
    o = run(nc, EPS); p = plain(nc, EPS)
    for e in EPS:
        print(f"N {nc:4d}  eps {e:.0e}  A {o[('A', e)]:.10f} ({o[('A', e)] / ref[e] - 1:+.3e})  L {o[('L', e)]:.10f} ({o[('L', e)] / ref[e] - 1:+.3e})  plain {p[e]:.10f} ({p[e] / ref[e] - 1:+.3e})")
