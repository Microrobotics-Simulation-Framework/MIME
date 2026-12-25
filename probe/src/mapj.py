"""mapj.py: an area-keeping map that moves a disc by one rigid step and leaves everything beyond a band untouched.
w = curl(chi psi), psi the stream function of the rigid velocity V + om k x (x - c), chi = 1 on the disc, 0 beyond the band
(smooth, flat at both ends). The map is one implicit-midpoint step of w, which keeps area exactly in two dimensions."""
import numpy as np
R, BAND, ZERO = 2.5, 1.5, 1


def chi(r):
    s = np.clip((r - R) / BAND, 0, 1)
    return 1 - s * s * s * (10 - 15 * s + 6 * s * s), -30 * s * s * (1 - s) ** 2 / BAND


def w(x, c, V, om):
    d = x - c
    r = np.sqrt((d ** 2).sum(-1)) + 1e-300
    ch, dch = chi(r)
    n = d / r[..., None]
    psi = V[0] * d[..., 1] - V[1] * d[..., 0] - om * (r * r - (R * R if ZERO else 0.0)) / 2      # ZERO: the spin's part is 0 on the face
    rig = np.stack([V[0] - om * d[..., 1], V[1] + om * d[..., 0]], -1)
    return ch[..., None] * rig + (dch * psi)[..., None] * np.stack([n[..., 1], -n[..., 0]], -1)


def step(x, c, V, om, dt):
    """image of x; with -dt, V, om of the forward step and the same c it is the inverse map"""
    y = x + dt * w(x, c, V, om)
    for it in range(500):
        yn = x + dt * w(.5 * (x + y), c, V, om)
        e = np.abs(yn - y).max()
        y = yn
        if e < 1e-14:
            break
    step.last = (it, float(e))
    return y
