import numpy as np, cases25 as C
pi = np.pi

def oval(A, B, c, th):
    r = B * B / A * 1.1
    R = ((A - r) ** 2 + B * B - r * r) / (2 * (B - r))
    d = A - r
    e = R - B
    q = np.arctan2(e, d)
    return C.Curve([('a', (d, 0), r, -q, q), ('a', (0, -e), R, q, pi - q), ('a', (-d, 0), r, pi - q, pi + q), ('a', (0, e), R, pi + q, 2 * pi - q)], c, th)
SH = dict(disc=lambda c, th: C.disc(c, 2.5), box=lambda c, th: C.rectangle(2.0, 2.0, c, th), oval=lambda c, th: oval(3.0, 1.7, c, th))

def P_line(c0, d, L, T, turns=0.0, th0=0.3):
    return lambda t: C.path(min(t, T), c0, th0, d, 2 * L / T, turns, T)

def mk(own):
    name = own['case']
    k = name.split('.')
    s = SH.get(k[0])
    if k[1:] == ['line']:
        T, bx, f = (8.0, C.box(-12, 12, -8, 8), P_line((-5.6, -2.4), np.deg2rad(25), 12.0, 8.0))
        z = f(0.0)
        return dict(box=bx, bodies=[C.rigid(s(z[0], z[1]))], pose=f, T=T)
    if k[1:] == ['spin']:
        T, bx, f = (16.0, C.box(-8, 8, -7, 7), P_line((0.2, -0.1), 0.0, 0.0, 16.0, 6 * pi))
        z = f(0.0)
        return dict(box=bx, bodies=[C.rigid(s(z[0], z[1]))], pose=f, T=T)
    if k[1:] == ['wall']:
        T, bx, f = (8.0, C.box(-10, 10, 0, 10), P_line((-6.0, 2.6), 0.0, 12.0, 8.0))
        z = f(0.0)
        return dict(box=bx, bodies=[C.rigid(s(z[0], z[1]))], pose=f, T=T)
    if k[1:] == ['fall']:
        q = s((0.5, 6.5 if own['rhob'] > 1 else -6.5), 0.3)
        A = C._area(q)
        return dict(box=C.box(-7, 7, -11, 11), bodies=[C.free(q, own['rhob'], (0.0, -(own['rhob'] - 1) * A * 3.2 / abs(own['rhob'] - 1)))], T=14.0, V0=(0.0, 0.0), Om0=own.get('om0', 0.0), start_velocity=lambda x: 0 * x)
    if k[1:] == ['free']:
        q = s((-3.0, -1.5), 0.3)
        return dict(box=C.box(-9, 9, -7, 7), bodies=[C.free(q, own['rhob'])], T=8.0, V0=(own['V'], own['V'] / 2), Om0=0.8)
    if k == ['none']:

        def u0(x):
            x = np.asarray(x)
            X, Y = ((x[..., 0] + 9) / 18, (x[..., 1] + 7) / 14)
            f, g = (np.sin(pi * X) ** 2, np.sin(pi * Y) ** 2)
            return 20 * np.stack([f * pi / 14 * np.sin(2 * pi * Y), -g * pi / 18 * np.sin(2 * pi * X)], -1) * (1 + 0 * f[..., None])
        return dict(box=C.box(-9, 9, -7, 7), bodies=[], T=8.0, u0=u0)
    raise SystemExit(name)
