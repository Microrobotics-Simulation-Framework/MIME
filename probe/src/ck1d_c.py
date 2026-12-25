"""1-D check: the deformation block scaled by its hats' own diagonal first, the gauge removed after."""
import numpy as np
src = open(__file__.replace("ck1d_c.py", "ck1d_b.py")).read().split("def solve")[0]
src = src.replace("    BV, BD = BV @ G, BD @ G\n", "").replace("return MV, K, r0, nf", "return MV, K, r0, nf, mg")
exec(src)
for form in ("A", "L"):
    print(f"== form {form} ==")
    for sl in (0.5, 0.233333, 0.1, 1e-2, 1e-3, 1e-4, 1e-6):
        MV, K, r0, nf, mg = build(1.02 - sl * h, form)
        row = []
        for eps in (1.0, 1e-4, 1e-12, 0.0):
            Hb = K[nf:, nf:] + eps * MV[nf:, nf:]
            d = 1 / np.sqrt(np.diag(Hb)); Hs = Hb * d[:, None] * d[None, :]
            Zs = np.linalg.svd((mg * d)[None, :])[2][1:].T
            e = np.linalg.eigvalsh(Zs.T @ Hs @ Zs); row.append(e[-1] / e[0])
        print(f"s {sl:8.1e}  cond of the deformation block, scaled first, at eps 1, 1e-4, 1e-12, 0: " + "  ".join(f"{c:10.3e}" for c in row))
