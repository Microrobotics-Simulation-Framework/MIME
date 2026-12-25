# lin6.py (S6TIME): linear tests of time rules on y' = A(t) y + g(t).
# T2 stiff spring, T2b a stiffness that switches inside a step, T3 start-up channel flow.
import sys
import numpy as np

G = 1 - np.sqrt(0.5)
GT = 2 - np.sqrt(2.0)
RULES = ["be", "mid", "bdf2", "c2", "s2", "trb"]


def imp(yb, a, A, g):
    """solve y = yb + a (A y + g)"""
    return np.linalg.solve(np.eye(len(yb)) - a * A, yb + a * g)


def step(rule, y, yo, Af, gf, t, dt):
    """one step from t to t + dt; yo is the state one step back (BDF2 only; None = start with BE)"""
    if rule == "be" or (rule == "bdf2" and yo is None):
        return imp(y, dt, Af(t + dt), gf(t + dt))
    if rule == "mid":
        return 2 * imp(y, dt / 2, Af(t + dt / 2), gf(t + dt / 2)) - y
    if rule == "bdf2":
        return imp((4 * y - yo) / 3, 2 * dt / 3, Af(t + dt), gf(t + dt))
    if rule in ("c2", "s2"):
        a21, c2 = ((1 - 2 * G), 1 - G) if rule == "c2" else ((1 - G), 1.0)
        U1 = imp(y, G * dt, Af(t + G * dt), gf(t + G * dt)); k1 = (U1 - y) / (G * dt)
        yb = y + a21 * dt * k1
        U2 = imp(yb, G * dt, Af(t + c2 * dt), gf(t + c2 * dt))
        if rule == "s2":
            return U2
        return y + 0.5 * dt * (k1 + (U2 - yb) / (G * dt))
    if rule == "trb":
        f0 = Af(t) @ y + gf(t)
        U = imp(y + 0.5 * GT * dt * f0, 0.5 * GT * dt, Af(t + GT * dt), gf(t + GT * dt))
        yb = (U - (1 - GT) ** 2 * y) / (GT * (2 - GT))
        return imp(yb, (1 - GT) / (2 - GT) * dt, Af(t + dt), gf(t + dt))


def t2():
    ths = np.logspace(-2, 4, 25)
    print("T2 stiff spring: x'' = -w^2 x, start x 1 v 0, 200 steps; th = w dt")
    print("rule   amplitude after 10 steps at th 0.1, 1, 10, 100, 1e4 | steps with plain energy up > 1e-13 (of 25 x 200), largest rise | two-level energy up (bdf2) | force sign changes in steps 1..10 at th 100")
    for r in RULES:
        amp = {}; ups = 0; big = 0.0; gups = 0; gbig = 0.0; flips = None
        for th in ths:
            w = 1.0; dt = th
            A = np.array([[0.0, 1.0], [-w * w, 0.0]]); Af = lambda t: A; gf = lambda t: np.zeros(2)
            y = np.array([1.0, 0.0]); yo = None; E = [1.0]; xs = [1.0]; GE = []
            for n in range(200):
                y1 = step(r, y, yo, Af, gf, n * dt, dt)
                yo, y = y, y1
                E.append(y @ y); xs.append(y[0])
                GE.append(0.25 * (y @ y + (2 * y - yo) @ (2 * y - yo)))
            E = np.array(E); d = np.diff(E)
            ups += int((d > 1e-13).sum()); big = max(big, d.max())
            GE = np.array(GE); gd = np.diff(GE); gups += int((gd > 1e-13).sum()); gbig = max(gbig, gd.max())
            for q in (0.1, 1, 10, 100, 1e4):
                if abs(th - q) < 1e-9 * q:
                    amp[q] = np.sqrt(E[10])
            if abs(th - 100) < 1e-7:
                flips = int((np.sign(xs[1:11]) != np.sign(xs[0:10])).sum())
        print("%5s  " % r + " ".join("%9.2e" % amp[q] for q in (0.1, 1, 10, 100, 1e4)) + " | %d, %.2e | %d, %.2e | %s" % (ups, big, gups, gbig, flips))


def t2b():
    phis = np.arange(1, 20) / 20.0
    Ads = np.logspace(-2, 6, 17)
    print("T2b: y' = -a(t) y, a switches at t_d = (3 + phi) dt; 7 steps; worst over 19 phi x 17 A dt")
    print("rule  kind   max |y_new| / max(last two |y|)  at (phi, A dt) | max |y_new| / |y_old| | two-level energy: largest ratio new / old (bdf2)")
    for kind in ("death", "birth"):
        for r in RULES:
            w1 = (0, None); w2 = 0; w3 = 0
            for ph in phis:
                for Ad in Ads:
                    dt = 1.0; td = (3 + ph) * dt
                    if kind == "death":
                        Af = lambda t: np.array([[-Ad if t < td else 0.0]])
                    else:
                        Af = lambda t: np.array([[-Ad if t >= td else 0.0]])
                    gf = lambda t: np.zeros(1)
                    y = np.array([1.0]); yo = None; ys = [1.0]
                    for n in range(7):
                        y1 = step(r, y, yo, Af, gf, n * dt, dt); yo, y = y, y1; ys.append(y[0])
                    ys = np.abs(np.array(ys)) + 1e-300
                    ysg = np.array(ys)
                    a = max(ys[n + 1] / max(ys[n], ys[n - 1] if n else ys[n]) for n in range(7))
                    if a > w1[0]:
                        w1 = (a, (ph, Ad))
                    w2 = max(w2, max(ys[n + 1] / ys[n] for n in range(7)))
                    # two-level energy with signs
                    y = np.array([1.0]); yo = None; sg = [1.0]
                    for n in range(7):
                        y1 = step(r, y, yo, Af, gf, n * dt, dt); yo, y = y, y1; sg.append(y[0])
                    ge = [0.25 * (sg[n + 1] ** 2 + (2 * sg[n + 1] - sg[n]) ** 2) for n in range(7)]
                    w3 = max(w3, max(ge[n + 1] / (ge[n] + 1e-300) for n in range(1, 6)))
            print("%5s %6s  %.6f at %s | %.4g | %.6f" % (r, kind, w1[0], w1[1], w2, w3))


def t3():
    N = 64; h = 1.0 / N
    K = (np.diag(2 * np.ones(N - 1)) - np.diag(np.ones(N - 2), 1) - np.diag(np.ones(N - 2), -1)) / h
    M = (np.diag(4 * np.ones(N - 1)) + np.diag(np.ones(N - 2), 1) + np.diag(np.ones(N - 2), -1)) * h / 6
    b = h * np.ones(N - 1)
    A = -np.linalg.solve(M, K); g = np.linalg.solve(M, b)
    lam, V = np.linalg.eig(A); lam = lam.real; V = V.real; Vi = np.linalg.inv(V)
    uinf = -np.linalg.solve(A, g)
    exact = lambda t: uinf + V @ (np.exp(lam * t) * (Vi @ (-uinf)))
    Af = lambda t: A; gf = lambda t: g
    shear = lambda u: u[0] / h; mid = lambda u: u[N // 2 - 1]
    dts = [0.02, 0.01, 0.005, 0.0025, 0.00125]
    print("T3 start-up channel, 64 linear elements, read at t 0.1; exact shear %.6f, centre %.6f; stiffest eigenvalue x dt: %s" % (shear(exact(0.1)), mid(exact(0.1)), " ".join("%.0f" % (-lam.min() * d) for d in dts)))
    for r in RULES:
        es, ec, ring = [], [], None
        for dt in dts:
            n = int(round(0.1 / dt)); y = np.zeros(N - 1); yo = None; errs = []
            for i in range(n):
                y1 = step(r, y, yo, Af, gf, i * dt, dt); yo, y = y, y1
                errs.append((shear(y) - shear(exact((i + 1) * dt))) / shear(exact((i + 1) * dt)))
            es.append(abs(errs[-1])); ec.append(abs(mid(y) / mid(exact(0.1)) - 1))
            if dt == 0.02:
                e = np.array(errs[:5]); ring = (int((np.sign(e[1:]) != np.sign(e[:-1])).sum()), abs(e).max(), e)
            if dt == 0.00125:
                e = np.array(errs[:10]); ring2 = (int((np.sign(e[1:]) != np.sign(e[:-1])).sum()), abs(e).max())
        od = lambda q: " ".join("%5.2f" % np.log2(q[i] / q[i + 1]) for i in range(len(q) - 1))
        print("%5s shear err: " % r + " ".join("%8.1e" % q for q in es) + " orders " + od(es))
        print("      centre err: " + " ".join("%8.1e" % q for q in ec) + " orders " + od(ec))
        print("      shear error's sign changes in steps 1..5 at dt 0.02: %d, largest %.2e, series %s; steps 1..10 at dt 0.00125: %d, largest %.2e" % (ring[0], ring[1], " ".join("%+.3f" % q for q in ring[2]), ring2[0], ring2[1]))


def vstep():
    """BDF2 with steps alternating dt, r dt, dt, r dt ...: oscillator and decay, amplitude after 400 steps"""
    print("variable-step BDF2, steps alternate dt and r dt; worst amplitude after 400 steps over 25 th (th = w x the short dt), start by one BE step")
    for r in (1.0, 1.5, 2.0, 2.4, 3.0, 3.5, 4.0, 6.0, 10.0, 30.0):
        out = []
        for name, A in (("oscillator", np.array([[0.0, 1.0], [-1.0, 0.0]])), ("decay", np.array([[-1.0, 0.0], [0.0, -1.0]]))):
            worst = 0.0; top = 0.0
            for th in np.logspace(-2, 4, 25):
                y = np.array([1.0, 0.0]); yo = None; hp = None; mx = 0.0
                for n in range(400):
                    h = th * (r if n % 2 else 1.0)
                    if yo is None:
                        y1 = imp(y, h, A, 0.0)
                    else:
                        q = h / hp; a0 = (1 + 2 * q) / (1 + q)
                        y1 = imp(((1 + q) * y - q * q / (1 + q) * yo) / a0, h / a0, A, 0.0)
                    yo, y, hp = y, y1, h; mx = max(mx, np.sqrt(y @ y))
                worst = max(worst, np.sqrt(y @ y)); top = max(top, mx)
            out.append("%s: end %.3e, highest on the way %.6f" % (name, worst, top))
        print("r %5.1f  " % r + " | ".join(out))


if __name__ == "__main__":
    {"t2": t2, "t2b": t2b, "t3": t3, "vstep": vstep}[sys.argv[1]]()
