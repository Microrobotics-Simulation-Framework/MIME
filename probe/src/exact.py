"""Soft ball (radius a, viscosity-like stiffness ns) at the centre of a round room (radius R, viscosity 1), density/step al everywhere; loads on the ball per volume:
push f = e_z, spin f = e_z x x, stretch f = (-x, -y, 2z). Closed formulas mode by mode, 40 digits. Gives work C, body and fluid dissipation Ds, Df, kinetic K (half int u.u): C = Ds + Df + 2 al K."""
import mpmath as mp, json
mp.mp.dps = 40


def il(l, x): return mp.sqrt(mp.pi / (2 * x)) * mp.besseli(l + mp.mpf(1) / 2, x)
def kl(l, x): return mp.sqrt(2 / (mp.pi * x)) * mp.besselk(l + mp.mpf(1) / 2, x)


def pol(l, nu, al, r, inner, a, R):
    """rows: (U, V, normal traction, shear traction) at r for each solution"""
    out = []
    for n in ((l,) if inner else (l, -l - 1)):
        s = a if n < 0 or inner else R; g = lambda x, s=s, n=n: (x / s) ** n; dg = lambda x, g=g, n=n: n * g(x) / x
        U = dg; V = lambda x, g=g: g(x) / x; out.append((U, V, -al * g(r)))
        if al:
            k = mp.sqrt(al / nu); f0 = il if n > 0 else kl; f = lambda x, f0=f0, s=s: f0(l, k * x) / f0(l, k * s); out.append((lambda x, f=f: l * (l + 1) * f(x) / x, lambda x, f=f: f(x) / x + mp.diff(f, x), mp.mpf(0)))
        else:
            A = mp.mpf(n + 3) / (2 * (n + 1) * (2 * n + 3)) if n != -1 else None; B = mp.mpf(n) / ((n + 1) * (2 * n + 3)); out.append((lambda x, g=g, dg=dg, A=A, B=B: A * x * x * dg(x) - B * x * g(x), lambda x, g=g, A=A: A * x * g(x), nu * g(r)))
    return [(U(r), V(r), -p + 2 * nu * mp.diff(U, r), nu * (mp.diff(V, r) - V(r) / r + U(r) / r)) for U, V, p in out]


def work(kind, ns, al, a, R, nf=1):
    ns, al, a, R, nf = map(mp.mpf, (ns, al, a, R, nf))
    if kind == 'spin':
        if al: ki, ko = mp.sqrt(al / ns), mp.sqrt(al / nf); I = lambda r: il(1, ki * r) / il(1, ki * a); part = lambda r: r / al; O = [lambda r: il(1, ko * r) / il(1, ko * R), lambda r: kl(1, ko * r) / kl(1, ko * a)]
        else: I = lambda r: r; part = lambda r: -r ** 3 / (10 * ns); O = [lambda r: r, lambda r: r ** -2]
        t = lambda f, n: n * (mp.diff(f, a) - f(a) / a)
        M = mp.matrix([[I(a), -O[0](a), -O[1](a)], [t(I, ns), -t(O[0], nf), -t(O[1], nf)], [0, O[0](R), O[1](R)]]); c = mp.lu_solve(M, mp.matrix([-part(a), -t(part, ns), 0])); return 8 * mp.pi / 3 * mp.quad(lambda r: r ** 3 * (c[0] * I(r) + part(r)), mp.linspace(0, a, 9))
    l = 1 if kind == 'push' else 2; phi = a if l == 1 else a * a; i, o, w = pol(l, ns, al, a, True, a, R), pol(l, nf, al, a, False, a, R), pol(l, nf, al, R, False, a, R); M = mp.zeros(6); b = mp.zeros(6, 1)
    for q in range(4):
        for j in range(2): M[q, j] = i[j][q]
        for j in range(4): M[q, 2 + j] = -o[j][q]
    for q in range(2):
        for j in range(4): M[4 + q, 2 + j] = w[j][q]
    b[2] = phi                                                                                      # the load is a gradient: true pressure inside = p + phi
    c = mp.lu_solve(M, b); U = sum(c[j] * i[j][0] for j in range(2)); return 4 * mp.pi * a * a / (2 * l + 1) * phi * U


def allof(kind, ns, al, a=1, R=3):
    C = work(kind, ns, al, a, R); d = lambda f, x: (f(x * (1 + mp.mpf(10) ** -8)) - f(x * (1 - mp.mpf(10) ** -8))) / (2 * mp.mpf(10) ** -8)
    Ds = -d(lambda x: work(kind, x, al, a, R), mp.mpf(ns)); Df = -d(lambda x: work(kind, ns, al, a, R, x), mp.mpf(1)); return dict(C=float(C), Ds=float(Ds), Df=float(Df), Ka=float(C - Ds - Df))


if __name__ == '__main__':
    e = 10 ** 9; print('nearly rigid push', 1 / float(work('push', e, 0, 1, 3) / (4 * mp.pi / 3) ** 2), 'closed form 56.0851541; spin', float((8 * mp.pi / 15) ** 2 / work('spin', e, 0, 1, 3)), '26.0993851')
    print('wide room, ratio 100: push', float((4 * mp.pi / 3) ** 2 / work('push', 100, 0, 1, 10 ** 7)), 'Hadamard-Rybczynski', float(2 * mp.pi * (2 + 300) / 101))
    print('rigid dense push, al=1', float((4 * mp.pi / 3) ** 2 / work('push', e, 1, 1, 3) - 4 * mp.pi / 3), '63.5512185')
    out = [dict(load=k, ratio=r, al=al, a=1, R=3, **allof(k, r, al)) for r in (1, 100, 10000) for al in (0, 1000, 10000) for k in ('push', 'spin', 'stretch')]
    for o in out: print(o)
    json.dump(out, open('exact_ball.json', 'w'), indent=0)
