"""a wall that closes the room because its ends sit in the room's wall, by a little or by a lot: what passes it when a disc moves beside it"""
from scn import *
def go(i, only=None):
    r = np.random.default_rng([41, i]); y = r.uniform(-.6, .6); t = 10**r.uniform(-2, -1); a = r.uniform(.3, .6); d = Disc((r.uniform(-.8, .8), y+t/2+a+r.uniform(.15, .5)), a); M = np.eye(6)[:, 3:]; O_ = O+r.uniform(-.5, .5, 2); R = None
    for e in (3., .6, .2, .05, .01):
        b = [box((.03, y), 7.3+2*e, t, 0), d]; sc = rebase(b, M)
        if R is None: R, I = refs(b, (.35,))[0]
        far = I['X'][:, 1] < y
        for f in (1., .5, .25):
            for nm in ('all', 'xtie', 'xsplit', 'pres'):
                try:
                    A, S = lattice(b, [Src(lev(.5)*f, b[0]), Src(lev(min(a/1.6, .5))*f, d)], FO[nm], O_, 1., 1., 7); v, U = verr(S, I, M, sc, O_); U = U[far]; W = I['W'][far]; X = I['X'][far]
                    # flow crossing the far side near each end: volume moving away from the wall at 0.3 of a cell under it
                    q = [float(np.max(np.abs(U[..., k]))/sc[k]) for k in range(3)]; rms = [float(np.sqrt((W[:, None]*U[..., k]**2).sum()/W.sum())/sc[k]) for k in range(3)]; ow = S.pc[S.X[:, 1] < y]; up = S.pc[S.X[:, 1] > y]; sh = np.intersect1d(ow, up)
                    out(test='seal', i=i, e=e, f=f, form=nm, t=t, d=ferr(A, R, M)[0], v=v[0], far=max(q), rms=max(rms), shared=len(sh), split=len(np.unique(S.reg[np.unique(S.pc[S.W > 0])])))
                except Exception: out(test='seal', i=i, e=e, f=f, form=nm, bad=traceback.format_exc()[-200:])
if __name__ == '__main__':
    for x in sys.argv[1:]: go(int(x))
