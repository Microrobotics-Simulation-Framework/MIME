"""small plane geometry"""
import numpy as np
def segd(X, P):
    o = np.full(len(X), 1e9)
    for a, b in zip(P, np.roll(P, -1, 0)): e = b-a; t = np.clip((X-a)@e/(e@e), 0, 1); o = np.minimum(o, np.hypot(*(X-a-t[:, None]*e).T))
    return o
def inpoly(X, P):
    c = np.zeros(len(X), bool)
    for a, b in zip(P, np.roll(P, -1, 0)): m = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); c ^= m & (X[:, 0] < (b[0]-a[0])*(X[:, 1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
    return c
