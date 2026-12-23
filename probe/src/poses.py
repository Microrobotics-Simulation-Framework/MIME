"""The 16 poses and the random loads (seeds written in the prediction card)."""
import numpy as np
SEED = 2512
def poses(n=16, seed=SEED):
    g = np.random.default_rng(seed); off = g.random((n, 3)); d = g.standard_normal((n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    return off, d
def load_rng(i): return np.random.default_rng(SEED + 1 + i)
if __name__ == '__main__':
    o, d = poses()
    for i in range(16): print(i, np.round(o[i], 4), np.round(d[i], 4))
