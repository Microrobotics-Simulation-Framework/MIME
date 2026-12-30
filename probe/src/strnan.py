"""the stripped coat's own solving lines (formstr.py 248 to 255) on its own small matrix with a bad entry; at most 60 lifts, counted. python strnan.py"""
import sys, numpy as np, scipy.linalg as la
rng = np.random.default_rng(1); A0 = rng.normal(size=(60, 40)); K0 = A0.T@A0; F = rng.normal(size=(40, 2))
def go(K, most=400):
    dg = np.diag(K); i = np.flatnonzero(dg > 1e-26*dg.max()); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d; b = d[:, None]*F[i]; M = A.copy(); lift = 1e-13; I = np.diag_indices(len(i)); n = 0
    while True:
        M[I] = A[I]+lift
        try: L = la.cho_factor(M, lower=True, check_finite=False); break
        except la.LinAlgError: lift *= 10
        n += 1
        if n > most: return 'NEVER ENDS: %d lifts, helper %g' % (n, lift)
    z = la.cho_solve(L, b)
    for _ in range(6): z += la.cho_solve(L, b-A@z)
    return 'kept %d of %d, lifts %d, res %s' % (len(i), len(dg), n, abs(b-A@z).max()/abs(b).max() if len(i) else 'none')
def t(name, K):
    try: r = go(K)
    except Exception as e: r = 'STOPS: %s %s' % (type(e).__name__, str(e)[:90])
    print(name, '->', r)
t('clean', K0)
K = K0.copy(); K[5, 5] = np.nan; t('nan on the diagonal', K)
K = K0.copy(); K[5, :] = K[:, 5] = np.nan; t('nan row (what one bad point gives)', K)
K = K0.copy(); K[5, 7] = K[7, 5] = np.nan; t('nan off the diagonal only', K)
