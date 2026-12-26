"""The measures, one definition for both codes and for the reference's own error. python measure.py runs the planted controls."""
import numpy as np
from iface import placed, pose, inpoly, influid, solid_at, rigid, nbody, nend
LINE = dict(force=.05, joint=.10, speed=.05, probe=.10, cut=.01, vol=1e-3, kick=.02, energy=1e-6, iters=40)


def speeds(sc, solids):
    """fastest speed on the boundary for each column of R: 1 for a push, reach for a spin; ends: None (scaled by the fastest speed of that flow)"""
    n = len(sc['paths']); o = []
    for k in range(n):
        s = [q for q in solids if q['body'] == k][0]; c = np.array(s['ref'])
        r = np.hypot(*(np.array(s['disc'][:2])-c))+s['disc'][2] if s['disc'] else max(np.hypot(*(np.array(p)-c).T).max() for p in s['conv']); o += [1., 1., r]
    return o+[None]*len(sc['wall']['ends'])


def force(A, R):
    """largest |A_ij - R_ij| / sqrt(R_ii R_jj): every force, torque and end flow for every unit motion; and where"""
    A, R = np.asarray(A, float), np.asarray(R, float); d = np.sqrt(np.abs(np.diag(R))); d = np.maximum(d, 1e-9*d.max()); E = np.abs(A-R)/np.outer(d, d); return float(E.max()), tuple(int(i) for i in np.unravel_index(E.argmax(), E.shape))


def joint(A, R, nb):
    """largest relative error of the work over ALL joint motions of the bodies (signed: + too stiff, - too soft), worst of each sign"""
    m = 3*nb; A, R = [.5*(np.asarray(z, float)[:m, :m]+np.asarray(z, float)[:m, :m].T) for z in (A, R)]
    w, V = np.linalg.eigh(R); V = V/np.sqrt(np.maximum(w, 1e-300)); e = np.linalg.eigvalsh(V.T@(A-R)@V); return float(e.max()), float(e.min())


def speed(u, v, cell, scale, few=5):
    """u, v: (columns, points, 2) of the code and the reference; cell: square of each point (-1 probe).
    Mean velocity of the points of a square: error over the larger of true mean and fastest boundary speed (flow driven by an end: its fastest true speed at any asked point). Probe points: the same, point by point.
    Squares with fewer than `few` of the 256 points are left out. Returns worst square, worst probe, share of square means over 5 %, largest true-zero leak"""
    c = np.asarray(cell); m = c >= 0; n = c.max()+1; N = np.bincount(c[m], minlength=n); ok = N >= few; W = P = 0.; bad = tot = 0
    for a, b, s in zip(np.asarray(u, float), np.asarray(v, float), scale):
        M = lambda z: np.stack([np.bincount(c[m], z[m, d], n) for d in (0, 1)], 1)[ok]/N[ok, None]
        t = np.hypot(*M(b).T); s = max(np.nanmax(np.hypot(*b.T)), 1e-300) if s is None else s; e = np.hypot(*M(a-b).T)/np.maximum(t, s); W = max(W, e.max()); bad += (e > .05).sum(); tot += len(e)
        if (~m).any(): W2 = np.hypot(*(a-b)[~m].T)/np.maximum(np.hypot(*b[~m].T), s); P = max(P, np.nanmax(W2))
    return dict(cell=float(W), probe=float(P), share=bad/max(tot, 1))


def kick(F, G, skip=2, least=0.):
    """ONE kick measure. F: force and torque a step of the code, (steps, c); G: the reference's at the SAME steps with the SAME dt.
    e = F - G. A true change of the force is in both and drops out; an error that varies smoothly gives steps of e that shrink like dt.
    kick_k = |e_k - e_(k-1)| / max(rms of |G| over the path, |G_k|), a body at a time (its torque over its reach: do that before the call).
    least: floor of the scale (a tenth of the largest rms force of any body on the path, so that a hardly loaded body is not judged on nothing);
    top: largest; fifth: fifth largest (a single event, or many); at: its step; err: rms of e over rms of G; level: median step."""
    F, G = np.asarray(F, float)[skip:], np.asarray(G, float)[skip:]; e = F-G; g = np.hypot(*G.T) if G.shape[1] == 2 else np.sqrt((G**2).sum(1)); r = max(np.sqrt((g**2).mean()), least, 1e-300); s = np.maximum(r, g)[1:]
    d = np.sqrt((np.diff(e, axis=0)**2).sum(1))/s; o = np.sort(d)[::-1]; true = np.sqrt((np.diff(G, axis=0)**2).sum(1))/s
    return dict(top=float(o[0]), fifth=float(o[min(4, len(o)-1)]), at=int(d.argmax())+skip+1, level=float(np.median(d)), err=float(np.sqrt((e**2).sum(1).mean())/r), true=float(true.max()))


def cuts(sc, t=0.):
    """points on two straight cuts across the room, from floor to roof (floor = first side of the hull): one through body 0, one halfway from it to the farther
    side wall. Returns points, weights, number of the cut of each point, and what the solids carry through each cut, (cuts, columns of R)."""
    S = placed(sc, pose(sc, t)); H = np.array(sc['wall']['hull'], float); o = H[0]; e = H[1]-o; X = np.hypot(*e); e = e/X; f = H[-1]-o; Y = np.hypot(*f); f = f/Y; m = 3*nbody(sc)+nend(sc)
    a = float((np.array([s for s in S if s['body'] == 0][0]['ref'])-o)@e); P = []; W = []; I = []; C = np.zeros((2, m)); gx, gw = np.polynomial.legendre.leggauss(6)
    for i, x in enumerate((a+.0137, (a/2 if a > X/2 else (a+X)/2)+.0071)):
        b = o+x*e; z = [0., Y]
        for p in list(sc['wall']['rooms'])+[p for s in S for p in s['rim']]:
            p = np.array(p, float); q = np.roll(p, -1, 0); u, v = (p-b)@e, (q-b)@e; k = (u > 0) != (v > 0); z += list(((p-b)@f)[k]+(u/np.where(u == v, 1, u-v))[k]*((q-p)@f)[k])
        for s in S:
            if s['disc']:
                c = np.array(s['disc'][:2])-b; d = s['disc'][2]**2-(c@e)**2
                if d > 0: z += [c@f-d**.5, c@f+d**.5]
        z = np.unique(np.clip(z, 0, Y))
        for y0, y1 in zip(z[:-1], z[1:]):
            if y1-y0 < 1e-12: continue
            M = (b+.5*(y0+y1)*f)[None]
            if influid(sc, S, M)[0]:
                n = max(2, int(np.ceil((y1-y0)/.25))); g = np.linspace(y0, y1, n+1); h = np.diff(g)/2; y = (g[:-1, None]+h[:, None]*(1+gx)).ravel(); P.append(b+y[:, None]*f); W.append((h[:, None]*gw).ravel()); I.append(np.full(len(y), i))
            else:
                j = solid_at(S, M)[0]
                if j >= 0 and S[j]['body'] >= 0:
                    for d in range(3): C[i, 3*S[j]['body']+d] += (y1-y0)*float(rigid(M, S[j]['ref'], np.eye(3)[d])[0]@e)
    return np.concatenate(P), np.concatenate(W), np.concatenate(I), C


def through(sc, u, R, t=0.):
    """does what flows through a cut equal what comes in at end 0 (nothing in a closed room)? u: (columns, cut points, 2) at the points of cuts(). Largest difference over
    the larger of that flow and size 1 x fastest body speed. Measured from the speeds alone, the same for every code; not the net volume of a room, which a code declares."""
    P, w, i, C = cuts(sc, t); H = np.array(sc['wall']['hull'], float); e = (H[1]-H[0])/np.hypot(*(H[1]-H[0])); m = len(C[0]); n = m-nend(sc); u = np.asarray(u, float)@e; s = speeds(sc, placed(sc, pose(sc, t)))
    want = np.asarray(R, float)[n] if nend(sc) else np.zeros(m); got = np.array([(u*w*(i == k)).sum(1)+C[k] for k in (0, 1)]); return float(np.max(np.abs(got-want)/np.maximum(np.abs(want), [1e-300 if z is None else z for z in s])))


def ratio(a, b, floor=0., n=4000):
    """paired reading of two codes on the same scenes: median of a/b and its 95 % range from drawing the scenes again; errors under `floor` (the reference's own) count as the floor"""
    x = np.log(np.maximum(np.asarray(a, float), np.maximum(floor, 1e-9))/np.maximum(np.asarray(b, float), np.maximum(floor, 1e-9))); r = np.random.default_rng(0)
    q = np.quantile(np.median(x[r.integers(0, len(x), (n, len(x)))], 1), (.025, .975)); return [float(np.exp(z)) for z in (np.median(x), *q)]


def rate95(k, n):
    """95 % range of the true rate behind k of n"""
    from scipy.stats import beta
    return (0. if k == 0 else float(beta.ppf(.025, k, n-k+1)), 1. if k == n else float(beta.ppf(.975, k+1, n-k)))


def verdict(top, dts, line=LINE['kick'], floor=0.):
    """top at three (or more) time steps, dt falling. slope p of log(top) against log(dt) between the two finest: 1 = smooth error, 0 = a step that stays, -1 = a birth.
    over the line at the finest step: falls (p > .5), grows (p < -.25), stays (the rest); at or under it: 'small, falling', 'small, growing', 'small'.
    `floor`: the reference's own kick; under three times it nothing is said of a slope ('small'), or 'not decided' over the line"""
    t = np.maximum(np.asarray(top, float), 1e-15); p = np.log(t[-2]/t[-1])/np.log(dts[-2]/dts[-1])
    if t[-1] < 3*floor and t[-1] > line: return 'not decided', float(p)
    if t[-1] <= max(3*floor, 1e-6): return 'small', float(p)
    if t[-1] <= line: return ('small, falling' if p > .5 else 'small, growing' if p < -.25 else 'small'), float(p)
    return ('falls' if p > .5 else 'grows' if p < -.25 else 'stays'), float(p)


def energy(r, dt, sc, tol=LINE['energy']):
    """balance of every step: K + Kd - Kw + dt (D - P) = 0 for driven bodies (over the largest term), and the steps in which the work-free part rises"""
    a = {k: np.asarray(r[k], float) for k in ('K', 'Kw', 'Kd', 'D', 'P')}; b = a['K']+a['Kd']-a['Kw']+dt*(a['D']-a['P']); s = np.maximum.reduce([a['K'], a['Kw'], dt*a['D'], dt*np.abs(a['P']), np.full(len(b), 1e-300)])
    up = a['K']-a['Kw']+dt*(a['D']-a['P'])          # over 0: more energy than was put in
    return dict(gap=float(np.max(np.abs(b)/s)), up=float(np.max(up/s)), rises=int((up/s > tol).sum()), low=float(min(a['D'].min(), a['Kd'].min())))


def sizes(c):
    """stored numbers and work of a run, everything a code must keep to run, the same way for all.
    apply: what is held to apply the equations (matrix or triangles, integration data).  store_direct: that + the common factor.  store: that + the code's own iterative
    solver (None if it has none).  fill: the factor alone, printed beside, never compared by itself.
    work_direct: points + factor + one solve and two corrections (each: factor twice, equations twice).  work: points + patches + steps x numbers touched."""
    a = c['matrix']+(c.get('geo') or 0); it = c.get('solver') is not None and c.get('iters') is not None; f = c['fill']; fl, fw = (f['fill'], f['fillwork']) if isinstance(f, dict) else (f, c.get('fillwork', np.nan))
    return dict(store_apply=a, store_direct=a+fl, fill=fl, store=a+c['solver'] if it else None, work_direct=c['setup']+fw+6*(fl+a), work=c['setup']+(c.get('patches') or 0)+c['iters']*c['touched'] if it else None)


def at_budget(x, e, budget):
    """error a code can promise for `budget` numbers: the worst error of all its runs that cost AT LEAST as much as the dearest run within the budget.
    A lucky low reading at a coarse size does not count. None: nothing within the budget."""
    x, e = np.asarray(x, float), np.asarray(e, float); m = x <= budget*(1+1e-9); return None if not m.any() else float(e[x >= x[m].max()].max())


def budgets(xa, xb, n=3):
    """n budgets spread evenly in the logarithm over the range both codes cover (from the dearer of the two cheapest runs to the cheaper of the two dearest); None if they do not meet"""
    lo, hi = max(min(xa), min(xb)), min(max(xa), max(xb)); return None if hi < lo else np.geomspace(lo, hi, n)


if __name__ == '__main__':
    rng = np.random.default_rng(3); ok = True
    def say(n, c): global ok; ok &= bool(c); print('%-62s %s' % (n, 'ok' if c else 'FAILS'))
    f = lambda t: np.stack([20+3*np.sin(3*t)+8*np.exp(-((t-.5)/.05)**2), 5*np.cos(2*t)], 1); N = (32, 128, 512); D = [1/n for n in N]; T = [np.arange(1, n+1)/n for n in N]
    say('kick of 0.1, 0.4, 1.5 %: under the line, but growing', verdict([.001, .004, .015], D)[0] == 'small, growing' and verdict([.001, .004, .015], D, floor=.006)[0] == 'small')
    from iface import examples, turned
    for k in ('hole', 'slot-turned', 'film-disc', 'sealed'):            # a field that conserves volume by itself: solids and fluid move as one
        s = examples()[k]; s = s if k != 'hole' else turned(s, .3); P, w, i, C = cuts(s); u = np.zeros((C.shape[1], len(P), 2)); H = np.array(s['wall']['hull'], float); e = (H[1]-H[0])/np.hypot(*(H[1]-H[0])); L = [((w*(i == q)).sum()) for q in (0, 1)]
        say('cut lengths, fluid + solid = room height (%s)' % k, all(L[q]+sum(abs(C[q, 3*b:3*b+2]@e) for b in range(nbody(s))) <= 6+1e-9 and L[q] > 0 for q in (0, 1)) and (k == 'hole' or abs(L[1]-6) < 1e-9 or k == 'sealed'))
    say('ratio of equal errors is 1, of doubled ones 2', ratio([.1, .2, .3], [.1, .2, .3])[0] == 1 and abs(ratio([.2, .4, .6], [.1, .2, .3])[1]-2) < 1e-9)
    v = lambda bad: verdict([kick(f(t)*1.03+bad(t, d), f(t))['top'] for t, d in zip(T, D)], D)
    say('smooth 3 % error with a true peak of 40 %: falls', v(lambda t, d: 0)[0] in ('falls', 'small, falling') and kick(f(T[0]), f(T[0]))['true'] > .1)
    say('step of 5 %: stays', v(lambda t, d: 1.*(t > .333)[:, None])[0] == 'stays')
    say('birth, 1/dt: grows', v(lambda t, d: (.03/d*(np.abs(t-.7) < d/2))[:, None])[0] == 'grows')
    hit = np.mean([v(lambda t, d: 1.2*(t > z)[:, None])[0] == 'stays' for z in rng.uniform(.1, .95, 200)]); say('step of 6 %% at 200 random times: seen in %d %%' % (100*hit), hit == 1)
    q = [v(lambda t, d: z*(t > .4)[:, None])[0] for z in (.1, .3)]; print('step of 0.5 and 1.5 %, under the line, reads', q)
    A = rng.normal(size=(6, 6)); A = A@A.T+np.eye(6); B = A.copy(); B[1, 2] += .2*np.sqrt(A[1, 1]*A[2, 2]); say('one wrong entry of 20 % found', abs(force(B, A)[0]-.2) < 1e-9 and force(B, A)[1] == (1, 2))
    say('budget reading ignores a lucky run', at_budget([1, 2, 4, 8], [.3, .01, .2, .05], 2) == .2)
    raise SystemExit(0 if ok else 1)
