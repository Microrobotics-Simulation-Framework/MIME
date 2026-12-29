"""Marks of a body's OWN closeness (seat R7INC). All in the rest shape, once.
Closeness c at an outline point y with outward normal n:  1/c^2 = half the integral over the body's own outline of max(0, n.(y' - y))/|y' - y|^4.
Flat face, outer corner: 1/c^2 = 0 (nothing faces it). Inner corner: c -> 0 linearly. Slot wall: c about the slot's width. No angle is asked, no corner is listed.
Fields along the outline for each length L, w = L^2/c^2:  even  w/(1+w) = 1/(1+c^2/L^2);  odd  w/(1+w)^2 times n_1 and n_2 (0 at the corner and far from it)."""
import numpy as np
def invc2(y, n, seg):
    a, b = seg[:, :2], seg[:, 2:]; Lg = np.hypot(*(b-a).T); t = (b-a)/Lg[:, None]; da = a[None]-y[:, None]; al = (da*n[:, None]).sum(2); be = (t[None]*n[:, None]).sum(2)
    p = -(da*t[None]).sum(2); h = np.abs(da[:, :, 0]*t[None, :, 1]-da[:, :, 1]*t[None, :, 0]); s0 = np.zeros_like(al); s1 = np.broadcast_to(Lg, al.shape).copy()
    with np.errstate(all='ignore'):
        z = -al/be; up, dn = be > 1e-9, be < -1e-9; s0 = np.where(up, np.clip(z, 0, s1), s0); s1 = np.where(dn, np.clip(z, 0, s1), s1); s1 = np.where(~up & ~dn & (al <= 1e-9), s0, s1)
        u0, u1 = s0-p, s1-p; A = al+be*p; r0, r1 = u0*u0+h*h, u1*u1+h*h; I = -be/2*(1/r1-1/r0)
        thin = h < 1e-7*np.maximum(np.minimum(abs(u0), abs(u1)), 1e-300); J = np.where(thin, -A/3*(u1**-3.-u0**-3.), A/(2*h*h)*(u1/r1-u0/r0)+A/(2*h**3)*np.arctan2(h*(u1-u0), h*h+u0*u1))
        q = np.where(s1 > s0+1e-14, I+J, 0.)
    return .5*np.nan_to_num(q, nan=0., posinf=1e300).sum(1).clip(0)
TF = np.array([.06, .36, .64, .94]); TC = np.array([.2, .5, .8]); VF = np.linalg.inv(np.stack([TF**k for k in range(4)], 1))
def fields(poly, Ls, tol=2e-3, least=2e-5):
    """-> sides (m, 4), C (m, 3 len(Ls), 4): cubics in arc place along each side, sides halved until the cubics hold to tol"""
    P = np.asarray(poly, float); seg0 = np.c_[P, np.roll(P, -1, 0)]; L2 = np.array(Ls)**2; todo = seg0.copy(); S, C = [], []
    def F(sg, T):
        a, b = sg[:, :2], sg[:, 2:]; t = b-a; n = np.stack([t[:, 1], -t[:, 0]], 1)/np.hypot(*t.T)[:, None]; y = (a[:, None]+t[:, None]*T[None, :, None]).reshape(-1, 2); nn = np.repeat(n, len(T), 0)
        w = invc2(y, nn, seg0)[:, None]*L2; ev = w/(1+w); od = w/(1+w)**2; return np.concatenate([ev, od*nn[:, :1], od*nn[:, 1:]], 1).reshape(len(sg), len(T), -1)
    while len(todo):
        c = np.einsum('kt,etf->efk', VF, F(todo, TF)); bad = (abs(np.einsum('efk,tk->etf', c, np.stack([TC**k for k in range(4)], 1))-F(todo, TC)).max((1, 2)) > tol) & (np.hypot(*(todo[:, 2:]-todo[:, :2]).T) > least)
        S.append(todo[~bad]); C.append(c[~bad]/np.hypot(*(todo[~bad, 2:]-todo[~bad, :2]).T)[:, None, None]**np.arange(4)); m = (todo[bad, :2]+todo[bad, 2:])/2; todo = np.concatenate([np.c_[todo[bad, :2], m], np.c_[m, todo[bad, 2:]]])
    return np.ascontiguousarray(np.concatenate(S)), np.ascontiguousarray(np.concatenate(C))
