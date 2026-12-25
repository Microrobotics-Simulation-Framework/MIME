"""lists, places and small algebra shared by the runs."""
import numpy as np, scipy.linalg as sl
from cell3 import Scene, Block, EX

AT = dict(F=(4.13, 3.93), E=(5.07, 4.11), C=(5.07, 4.93), W=(8.12, 4.11), N=(8.12, 4.11), M=(6.41, 4.11)); ORG = (.37, .21, -.3)
o, x = 0, -1
LIST = {'S': (3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1), 'L54': (2,) + (1,) * 11 + (x, x), 'L30': (2, 1, 1, 1) + (o,) * 8 + (x, x), 'L21': (2,) + (o,) * 11 + (x, x), 'L15': (1,) + (o,) * 11 + (x, x),
        'P10': (2,) + (x,) * 13, 'P20': (3,) + (x,) * 13, 'I13': (2, x, x, x, o, x, x, x, x, x, x, x, o, o), 'I22': (2, x, x, x, 1, x, x, x, x, x, x, x, 1, 1), 'I19': (2, o, o, o, o, o, o, o, x, x, x, x, o, o),
        'noT': (2, 1, 1, 1, o, o, o, o, x, x, x, x, x, x), 'noz': (2, 1, 1, 1, x, x, x, x, o, o, o, o, x, x), 'G22': (2, 1, 1, 1) + (x,) * 10, 'L31': (2, 1, 1, 1, 1) + (x,) * 7 + (1, 1), 'L4': (1, o, o, o, o, x, x, x, x, x, x, x, o, o)}

LIST = {k: (v, (x, x)) for k, v in LIST.items()}; no = (x,) * 14; P = lambda q: (q,) + (x,) * 13
LIST.update(X20=(no, (3, x)), X10=(no, (2, x)), Q32=(P(1), (3, x)), Q22=(P(1), (2, x)), Q23=(P(o), (3, x)), Q50=(P(2), (3, x)), Q40=(P(2), (2, x)), Q65=(P(2), (4, x)), Q54=(P(2), (3, 1)), Q80=(P(3), (3, x)), Q95=(P(3), (4, x)), Qz=((2, x, x, x, o) + (x,) * 9, (3, x)),
            QG=((2, o, o, o) + (x,) * 10, (3, x)), QT=((2,) + (x,) * 7 + (o,) + (x,) * 5, (3, x)), Qi=((2, x, x, x, x, x, x, x, x, x, x, x, o, x), (3, x)), LX=(LIST['L30'][0], (3, x)), L54X=(LIST['L54'][0], (3, x)), R=(LIST['S'][0], (4, 2)))


def org(p): return ORG[:2] + ((-.3,) if len(p) == 1 else (-.1,))      # F: film in a cell's flat part; F2: film where two layers of cells overlap


def at(p, gap): p = p[0]; return AT[p] + ({'F': gap / 2, 'E': gap / 2, 'C': gap / 2, 'W': .2, 'M': .2, 'N': 4.2}[p],)


def scaled(K):
    d = 1 / np.sqrt(np.maximum(np.diag(K), 1e-300)); return K * d * d[:, None], d


def left(e0, K, b, rho=1e-10, own=False):
    if own: d = 1 / np.sqrt(np.maximum(np.diag(K), 1e-300)); K *= d; K *= d[:, None]; A = K
    else: A, d = scaled(K)
    A[np.diag_indices(len(d))] += rho; c = sl.cho_factor(A.T, lower=True, overwrite_a=True, check_finite=False); y = d[:, None] * b; return np.diag(e0 - y.T @ sl.cho_solve(c, y, check_finite=False)).tolist()


def ranks(K, m, cen):
    A, _ = scaled(K); w = np.linalg.eigvalsh(A); I = np.arange(cen * m, (cen + 1) * m); J = np.setdiff1d(np.arange(len(A)), I); c = np.linalg.eigvalsh(A[np.ix_(I, I)])
    B = A[np.ix_(J, J)]; B[np.diag_indices(len(J))] += 1e-13; S = A[np.ix_(I, I)] - A[np.ix_(I, J)] @ sl.cho_solve(sl.cho_factor(B, lower=True, check_finite=False), A[np.ix_(J, I)], check_finite=False)
    s = np.linalg.eigvalsh(S); f = lambda v: {('%g' % t): int((v > t * (w[-1] if v is w else c[-1])).sum()) for t in (1e-6, 1e-8, 1e-10, 1e-12, 1e-13)}
    return dict(block=f(w), alone=f(c), centre_given_rest=f(s), size=len(w), m=m, low=w[:12].tolist(), clow=c[:6].tolist(), slow=s[:6].tolist())


