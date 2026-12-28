"""Carrying: whatever moving matter stores goes with it. One map for all matter, read from one flow at the middle place of a step.
A stored thing: dict(kind='mass'|'volume'|'stretch', read=function of place, or val=values on the matter's own points, port=value brought in at open ends)."""
import numpy as np
def middle(X1, u, T, it=60, tol=1e-10):
    """places X1 at the end of a step of length T -> middle places (u: speed at a middle place). Repetition with a two-step speed-up (shear in thin gaps)"""
    X = X1-T/2*u(X1); P = X1.copy(); R0 = X-P; todo = np.arange(len(X)); B = np.repeat(np.eye(2)[None], len(X), 0)     # Broyden: root of r(X) = X1 - T/2 u(X) - X
    Xk = X1.copy(); rk = R0.copy()
    for k in range(it):
        s = np.einsum('nij,nj->ni', B[todo], rk[todo]); Xn = Xk[todo]+s; rn = X1[todo]-T/2*u(Xn)-Xn; y = rk[todo]-rn; By = np.einsum('nij,nj->ni', B[todo], y); sB = np.einsum('ni,nij->nj', s, B[todo]); den = np.einsum('ni,ni->n', s, By); ok = np.abs(den) > 1e-300
        B[todo[ok]] += np.einsum('ni,nj->nij', (s-By)[ok], sB[ok])/den[ok, None, None]; Xk[todo] = Xn; rk[todo] = rn; todo = todo[np.abs(rn).max(1) > tol]
        if not len(todo): break
    else: middle.sum += len(todo); middle.worst = max(middle.worst, float(np.abs(rk[todo]).max()))
    return Xk
middle.sum = 0; middle.worst = 0.
def foot(X1, u, T): Xm = middle(X1, u, T); return 2*Xm-X1, Xm
def slope(G, T):
    """matter's stretch over the step from the flow's slopes at the middle place"""
    A = T/2*G; n = G.shape[-1]; return np.linalg.solve(np.eye(n)-A, np.eye(n)+A)
def carry(thing, X0, J=None, inside=None):
    """value of one stored thing after the step. X0: feet (or None: the matter's own points, value kept with them); inside: which feet lie in the room"""
    s = thing['val'] if X0 is None else thing['read'](X0)
    if inside is not None and 'port' in thing: s = np.where(inside.reshape(-1, *[1]*(s.ndim-1)), s, thing['port'](X0))
    if thing['kind'] == 'volume' and J is not None: s = s/np.linalg.det(J)
    if thing['kind'] == 'stretch': s = J@s
    return s
