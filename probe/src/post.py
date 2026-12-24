"""Common read-out: matrix against the exact one, by entry of the local frame."""
import numpy as np
from exact import Exact, frame


def local(d):
    Fr = frame(np.asarray(d, float))
    Q = np.zeros((6, 6))
    Q[:3, :3] = Q[3:, 3:] = Fr
    return Fr, Q


def against(Ds, d, ex):
    """relative errors: along the centres, across, coupling, spins; the part that the exact symmetry forbids; whole matrix."""
    _, Q = local(d)
    L, R = Q.T @ Ds @ Q, ex.R
    s = np.sqrt(np.diag(R))
    e = (L - R) / np.outer(s, s)
    zero = abs(R) < 1e-9 * abs(R).max()
    return dict(along=e[2, 2], across=(e[0, 0] + e[1, 1]) / 2, couple=(e[0, 4] - e[1, 3]) / 2, spin_across=(e[3, 3] + e[4, 4]) / 2,
                spin_along=e[5, 5], forbidden=float(np.linalg.norm(e[zero])), split=float(np.hypot(e[0, 0] - e[1, 1], e[3, 3] - e[4, 4])),
                whole=float(np.linalg.norm(e)), diag=np.diag(e).tolist())
