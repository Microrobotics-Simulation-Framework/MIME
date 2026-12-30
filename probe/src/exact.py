"""Ball of radius 1 in the middle of a round room of radius R: least of int 2 D:D + beta |u|^2, speed 1, exact (stream function sin^2 x f(r), f = A/r + B r^2 + the two decaying or growing parts). python exact.py R beta,beta"""
import sys
import mpmath as mp
mp.mp.dps = 40


def force(R, be):
    R, be = mp.mpf(R), mp.mpf(be)
    k = mp.sqrt(be)
    if be:
        g = [lambda r: 1 / r, lambda r: r ** 2, lambda r: mp.e ** (-k * (r - 1)) * (1 + 1 / (k * r)), lambda r: mp.e ** (k * (r - R)) * (1 - 1 / (k * r))]
    else:
        g = [lambda r: 1 / r, lambda r: r ** 2, lambda r: r, lambda r: r ** 4]
    M = mp.matrix(4)
    for j, q in enumerate(g):
        M[0, j], M[1, j], M[2, j], M[3, j] = q(mp.mpf(1)), mp.diff(q, 1), q(R), mp.diff(q, R)
    c = mp.lu_solve(M, mp.matrix([mp.mpf(1) / 2, 1, 0, 0]))
    f = lambda r, n=0: sum(c[j] * (mp.diff(q, r, n) if n else q(r)) for j, q in enumerate(g))
    # u_r = 2 f cos / r^2, u_t = -f' sin / r
    def e(r):
        a, b, d = f(r), f(r, 1), f(r, 2)
        rr = 2 * b / r ** 2 - 4 * a / r ** 3                    # D_rr / cos
        tt = -b / r ** 2 + 2 * a / r ** 3                       # D_tt / cos = D_pp / cos
        rt = (-d / r + b / r ** 2 + b / r ** 2 - 2 * a / r ** 3) / 2      # D_rt / sin
        c2, s2 = mp.mpf(1) / 3, mp.mpf(2) / 3                    # means over the sphere
        return 4 * mp.pi * r ** 2 * (2 * (c2 * (rr ** 2 + 2 * tt ** 2) + 2 * s2 * rt ** 2) + be * (c2 * (2 * a / r ** 2) ** 2 + s2 * (b / r) ** 2))
    p = [1] + [1 + 5 * i / max(k, 5) for i in range(1, 8) if 1 + 5 * i / max(k, 5) < R] + [R]
    return mp.quad(e, p)


if __name__ == "__main__":
    for b in sys.argv[2].split(","):
        print(sys.argv[1], b, mp.nstr(force(sys.argv[1], b), 12), "over 6 pi", mp.nstr(force(sys.argv[1], b) / 6 / mp.pi, 12))
