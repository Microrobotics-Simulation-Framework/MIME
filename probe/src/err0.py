import numpy as np
def err(R, Q):
    """least and greatest relative difference over all motions, %"""
    L = np.linalg.cholesky((Q + Q.T) / 2); M = np.linalg.solve(L, np.linalg.solve(L, np.array(R)).T); e = np.linalg.eigvalsh((M + M.T) / 2) - 1; return float(100 * e[0]), float(100 * e[-1])
