"""Every patch of old matter is used exactly once. Weights of the points, changed as little as possible (least sum of w ln(w/W) - w + W), so that for every lattice function B
sum w B(new place) = sum W B(new place), and for every carried thing c (and the volume itself, c = 1) sum w B(foot) c(foot) = what the old rule counted there.
Then the total of every carried thing, patch by patch, is exact, an even field stays even, and weights stay positive (so the range is kept). No such weights: a patch of old matter was seen by no foot: stop.
With B = 1 only (one column of ones): volume and whole amount, two numbers, not patch by patch."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from path import Miss
def two(W, c, Wold, cold, most=.1):
    """the usual form: the matter's own volume and the whole amount of one carried thing, both as the old points counted them (an outline that lost a little area does not touch them). Weights that must change by over a tenth: the points do not see the stuff: stop (an alarm, it changes no answer)"""
    if not (np.isfinite(c).all() and np.isfinite(cold).all()): raise Miss('a carried value that is not a number')
    o = lambda n: np.ones((n, 1)); w, it, big, left = balance(W, np.zeros((len(W), 0)), o(len(W)), [c], o(len(Wold)), Wold, [cold])
    if big > most: raise Miss('the points do not see the stuff: weights would change by %.0f %%' % (100*big))
    return w, big
def balance(W, N1, N0, c0, Nold, Wold, cold, tol=1e-10, its=60):
    """N1, N0: lattice functions at the new places and at their feet; c0: list of carried things at the feet; Nold, Wold, cold: the same at the old points with the old weights -> w, steps, largest change"""
    N1, N0, Nold = (sp.csr_matrix(z) for z in (N1, N0, Nold)); A = [N1]+[N0]+[sp.diags(c)@N0 for c in c0]; R = [N1.T@W]+[Nold.T@Wold]+[Nold.T@(Wold*c) for c in cold]; A = sp.hstack(A).tocsr(); b = np.concatenate(R); d = np.sqrt(np.asarray(A.multiply(A).T@W).ravel()); k = np.flatnonzero(d > 1e-9*d.max()); left = np.abs(np.delete(b, k)).sum(); A = (A[:, k]@sp.diags(1/d[k])).tocsr(); b = b[k]/d[k]; y = np.zeros(len(k)); At = A.T.tocsr(); scale = W.sum()
    F = lambda y: float(W@np.expm1(np.minimum(A@y, 300.)))-float(b@y); f0 = F(y)
    for i in range(its):
        w = W*np.exp(np.minimum(A@y, 300.)); r = b-At@w; miss = float(np.abs(r*d[k]).sum())/scale
        if miss < tol: return w, i, float(np.abs(w/W-1).max()), miss+left/scale
        H = (At@A.multiply(w[:, None])).tocsc(); z = sla.spsolve(H+1e-12*sp.eye(len(y), format='csc'), r); t = 1.; g = float(r@z)
        while not F(y+t*z) <= f0-1e-4*t*g+1e-14*scale and t > 1e-8: t /= 2
        y = y+t*z; f0 = F(y)
    raise Miss('no weights use every patch once: %.1e of the volume is left over' % miss)
