"""finder.py: where a curve jumps"""
import time, numpy as np
def search(F, done, X, sc, least, line=.02, budget=150, mins=45.):
    """F(x): values, kept in done. X: places to begin with. sc: one % of each value's scale. For every interval: what its two ends differ by beyond the mean slope of its neighbours: a jump J reads J, what is smooth falls 8 times a halving. The worst interval is halved until none is over the line, or it is `least` wide: then it is a jump. -> jumps (a jump's two neighbours read half of it: only the largest of three counts), largest reading left in the others"""
    born = time.time(); xs = sorted(X)
    while True:
        Z = np.array([done[x]/sc for x in xs]).reshape(len(xs), -1); w = np.diff(xs); d = np.diff(Z, axis=0); s = d/w[:, None]; r = np.zeros(len(w)); r[1:-1] = abs(d[1:-1]-w[1:-1, None]*(s[:-2]+s[2:])/2).max(1); thin = w <= least*1.01; k = np.where(thin, 0, r); i = int(k.argmax())
        if k[i] < line or len(done) > budget or time.time()-born > 60*mins: return [(float(xs[i]), float(xs[i+1]), float(r[i])) for i in np.flatnonzero(thin&(r > line/10)) if r[i] >= r[max(i-1, 0):i+2].max()], float(k.max())
        x = (xs[i]+xs[i+1])/2; F(x); xs = sorted(xs+[x])
if __name__ == '__main__':                          # how often is a jump of .05 % found on a made-up wobble of 1 %?
    R = np.random.default_rng(5); hit = false = n = 0; most = []
    for t in range(200):
        a, p = R.normal(size=(6, 6))/np.arange(1, 7)[None], R.uniform(0, 6.28, (6, 6)); j = R.uniform(0, .25); J = .05*R.choice([-1, 1]); done = {}; c = R.integers(6)
        def F(x): y = np.array([sum(a[q, m]*np.sin(2*np.pi*(m+1)*x/.25+p[q, m]) for m in range(6)) for q in range(6)])*.3; y[c] += J*(x > j); done[x] = y; return y
        X = np.arange(-2, 51)*.25/48
        for x in X: F(x)
        o, w = search(F, done, X, 1., .25/48/256); h = [z for z in o if z[0] < j <= z[1] and abs(z[2]-.05) < .005]; hit += bool(h); false += len(o)-len(h); most.append(len(done))
    print('planted .05 %% found %d of 200; other alarms %d; places used: middle %d, most %d' % (hit, false, np.median(most), max(most)))
