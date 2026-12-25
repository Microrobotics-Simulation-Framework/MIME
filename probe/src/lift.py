"""The other lift: h Phi_b w instead of Phi_b / Phi, for the same weight w = 1 / (1 + h Phi), Phi = Phi_b + Phi_t."""
import numpy as np


def fields(s, X, h):
    """w, grad w, lift, grad lift; h the weight's length"""
    if len(X) == 0:
        return np.zeros(0), np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    b, t = s.phis(X)
    i = 1 / (b.v + t.v)
    w = i / (i + h)
    gw = -(h * w * w)[:, None] * (b.g + t.g)
    q = h * b.v * w
    gq = (h * w * w)[:, None] * ((1 + h * t.v)[:, None] * b.g - (h * b.v)[:, None] * t.g)
    return w, gw, q, gq
