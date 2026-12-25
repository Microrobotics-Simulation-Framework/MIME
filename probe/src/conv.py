"""Convexity of P+-(G) = c |G|^3 +- det G for 3x3 G, the least c, and a test of the majorant built on it."""
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

EPS = np.zeros((3, 3, 3))
for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
    EPS[i, j, k] = 1.0
    EPS[i, k, j] = -1.0


def hdet(G):
    """9x9 Hessian of det at G: D2det[H,H] = 2 G:cof(H)."""
    return np.einsum('ikm,jln,mn->ijkl', EPS, EPS, G).reshape(9, 9)


def cof(G):
    return 0.5 * np.einsum('ikm,jln,kl,mn->ij', EPS, EPS, G, G)


def hess_norm3(G):
    n = np.linalg.norm(G)
    g = G.reshape(9)
    return 3.0 * (n * np.eye(9) + np.outer(g, g) / n)


def cneed(s):
    """least c at G = diag(s)/|s| : largest gen. eigenvalue of +-Hdet against Hess(|G|^3)."""
    G = np.diag(s) / np.linalg.norm(s)
    B = hess_norm3(G)
    A = hdet(G)
    w = eigh(A, B, eigvals_only=True)
    return max(w[-1], -w[0])


def cstar():
    best = 0.0
    rng = np.random.default_rng(0)
    for _ in range(200):
        s0 = rng.normal(size=3)
        r = minimize(lambda s: -cneed(s), s0, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-14, 'maxiter': 4000})
        if -r.fun > best:
            best, sb = -r.fun, r.x / np.linalg.norm(r.x)
    return best, sb


def Ufr(J, k):
    """U = -ln J + k (J-1)^2/2 split at its least point Js into falling and rising convex parts."""
    Js = 0.5 * (1 + np.sqrt(1 + 4.0 / k))
    U = lambda x: -np.log(x) + 0.5 * k * (x - 1) ** 2
    return U, Js


def main():
    c, sb = cstar()
    print('cstar %.12f at singular values %s ; 1/3=%.6f 2/(3sqrt3)=%.6f' % (c, np.array2string(sb, precision=6), 1 / 3, 2 / (3 * np.sqrt(3))))
    rng = np.random.default_rng(1)
    for name, cc in [('c=cstar', c), ('control c=0.9cstar', 0.9 * c)]:
        worst = []
        for batch in range(100):
            wmin = 0.0
            for _ in range(1000):
                G = rng.normal(size=(3, 3)) * 10 ** rng.uniform(-3, 0.5)
                n = np.linalg.norm(G)
                Hn = cc * hess_norm3(G)
                Hd = hdet(G)
                wmin = min(wmin, np.linalg.eigvalsh(Hn + Hd)[0] / n, np.linalg.eigvalsh(Hn - Hd)[0] / n)
            worst.append(wmin)
        worst = np.array(worst)
        print('%s: 1e5 G in 100 batches: least eig / |G| over all %.3e ; batches with eig < -1e-3|G|: %d of 100' % (name, worst.min(), (worst < -1e-3).sum()))
    # majorant test
    P = lambda G, sg: c * np.linalg.norm(G) ** 3 + sg * np.linalg.det(G)
    dP = lambda G, sg: 3 * c * np.linalg.norm(G) * G + sg * cof(G)
    for k in [1.0, 1e2, 1e4]:
        U, Js = Ufr(1.0, k)
        worst = np.inf; wrel = np.inf; n_ok = 0; gapmax = 0
        for _ in range(100000):
            R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            G0 = R @ (np.eye(3) + 0.3 * rng.normal(size=(3, 3)))
            if np.linalg.det(G0) < 0.2:
                continue
            G1 = G0 + rng.normal(size=(3, 3)) * 10 ** rng.uniform(-3, 0.5)
            Jlo = 0.5 * (P(G0, 1) + np.sum(dP(G0, 1) * (G1 - G0)) - P(G1, -1))
            Jup = 0.5 * (P(G1, 1) - P(G0, -1) - np.sum(dP(G0, -1) * (G1 - G0)))
            J1 = np.linalg.det(G1)
            if not (Jlo <= J1 + 1e-12 * (1 + abs(J1)) and J1 <= Jup + 1e-12 * (1 + abs(J1))):
                worst = -np.inf
            if Jlo <= 0:
                continue  # majorant is +infinity there (barrier): nothing to compare
            n_ok += 1
            M = U(min(Jlo, Js)) + U(max(Jup, Js)) - U(Js)
            T = U(J1)
            worst = min(worst, M - T)
            wrel = min(wrel, (M - T) / (1 + abs(T)))
        print('k=%g: majorant - true energy, least over %d pairs: %.3e (relative %.3e)' % (k, n_ok, worst, wrel))


if __name__ == '__main__':
    main()
