"""Six flows of each body: three shifts, three turns about its centre, each the curl of (the coat's lift c x the exact potential of that rigid flow): 1/2 e x r and -|r|^2/2 e. Rows as in kern2.raw: 9 slopes du_a/dx_e, 3 speeds."""
import numpy as np, numba as nb
from kern import HI
E3 = np.zeros((3, 3, 3)); E3[0, 1, 2] = E3[1, 2, 0] = E3[2, 0, 1] = 1; E3[0, 2, 1] = E3[2, 1, 0] = E3[1, 0, 2] = -1


@nb.njit(cache=True, nogil=True)
def rigid(c, r, HI, E3):                           # c[n, 10] jets of the lift in the room, r[n, 3] -> (n, 12, 6)
    n = len(r); O = np.zeros((n, 12, 6)); A = np.zeros(3); dA = np.zeros((3, 3)); U = np.zeros(3); dU = np.zeros((3, 3))
    for q in range(n):
        h = c[q]
        if h[0] == 0. and h[1] == 0. and h[2] == 0. and h[3] == 0. and h[4] == 0. and h[5] == 0. and h[6] == 0.: continue
        x = r[q]; s = .5 * (x[0]**2 + x[1]**2 + x[2]**2)
        for m in range(6):
            k = m % 3; A[:] = 0; dA[:] = 0; U[:] = 0; dU[:] = 0
            if m < 3:
                U[k] = 1
                for j in range(3):
                    for e in range(3): A[j] += .5 * E3[j, k, e] * x[e]; dA[j, e] = .5 * E3[j, k, e]
            else:
                A[k] = -s
                for e in range(3):
                    dA[k, e] = -x[e]
                    for a in range(3): U[a] += E3[a, k, e] * x[e]; dU[a, e] = E3[a, k, e]
            for a in range(3):
                i, j = (a + 1) % 3, (a + 2) % 3; O[q, 9 + a, m] = h[0] * U[a] + h[1 + i] * A[j] - h[1 + j] * A[i]
                for e in range(3): O[q, 3 * a + e, m] = h[1 + e] * U[a] + h[0] * dU[a, e] + h[HI[i, e]] * A[j] - h[HI[j, e]] * A[i] + h[1 + i] * dA[j, e] - h[1 + j] * dA[i, e]
    return O
