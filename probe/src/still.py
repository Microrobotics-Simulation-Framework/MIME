"""Resistance of bodies at rest places with parts of the form left out: python still.py OUT.json POSE,POSE.. VARIANT,VARIANT..
Each value is the least of an energy, so a smaller resistance is the better one. Compared over all mixtures of motions (range of R_new / R_old - 1)."""
import sys, json, time, math, numpy as np, scipy.linalg as sl, leanb as L
def box(a, b, c, t=0.): q = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])/2; k, s = math.cos(t), math.sin(t); return q@np.array([[k, s], [-s, k]])+c
ell = np.array([[-.75, -.75], [.75, -.75], [.75, -.25], [-.25, -.25], [-.25, .75], [-.75, .75]])*.9
ROOM = np.array([[0., 0.], [5., 0.], [5., 4.], [0., 4.]])
POSE = dict(mid=[box(1.5, 1, (2.35, 2.))], tilt=[box(1.5, 1, (1.9, 1.8), .5)], floor=[box(1.5, 1, (1.8, .55))], floor01=[box(1.5, 1, (1.8, .51), 0.)], corner=[box(1.5, 1, (1.05, .85), .15)], plate=[box(1.6, .1, (2.2, 1.9), .1)],
            rod=[box(1.6, .02, (2.2, 1.9), .35)], disc=[L.ring((2.4, 2.1), .8)], two=[box(1.5, 1, (1.55, 2.3), .2), box(.8, .8, (3.05, 1.9), .4)], ell=[ell+(2.3, 1.9)])
REF = lambda P: [Q.mean(0) if len(Q) != 6 else np.array([2.3, 1.9]) for Q in P]
VAR = dict(old={}, faces1=dict(nk=1), faces5=dict(nk=5), share0=dict(gs=0), share2=dict(gs=2), noreach=dict(ct=2), reach15=dict(reach=1.5), nocap=dict(cap=0), r16=dict(ratio=16.), nolay=dict(cap=0, ratio=1e9), half=dict(h=.5), nq8=dict(nq=8), nat0=dict(nat=0), near=dict(gs=2, reach=1.5), fam=dict(gs=3), one=dict(gs=3, ct=2), short=dict(gs=3, ct=2, nat=0), one12=dict(gs=3, ct=2, nq=18))
AL = (0., 2667., 53333.)
def one(P, a, v):
    v = dict(v); h = v.pop('h', 1.); Ls = L.lengths(h, a, v.pop('cap', 1/16), v.pop('ratio', 4.)); S = L.Space([ROOM]+P, REF(P), (.37, .21), h, a, Ls=Ls, **{**dict(nk=3, nq=12, reach=2.), **v}); return S.R(), S.n, S.npt, len(Ls)
if __name__ == '__main__':
    out = []
    for p in sys.argv[2].split(','):
        for a in AL:
            base = None
            for v in ['old']+[x for x in sys.argv[3].split(',') if x != 'old']:
                t = time.time(); R, n, m, k = one(POSE[p], a, VAR[v]); R = (R+R.T)/2; base = R if v == 'old' else base; e = sl.eigh(R, base, eigvals_only=True)-1; d = np.diag(R)/np.diag(base)-1
                out.append(dict(pose=p, a=a, var=v, R=R.tolist(), n=n, npt=m, lengths=k, lo=float(e.min()), hi=float(e.max()), single=d.tolist())); print('%-8s a %6.0f %-8s n %5d pts %7d len %d  mix %+.3f %+.3f %%  single %s  %.0f s' % (p, a, v, n, m, k, 100*e.min(), 100*e.max(), np.round(100*d, 3), time.time()-t), flush=True)
            json.dump(out, open(sys.argv[1], 'w'))
