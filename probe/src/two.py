"""The two numbers in the weights, without any flow (the matter does not move): python two.py"""
import numpy as np, field as Fd, balance as Ba, path
room = np.array([[0, 0], [5, 0], [5, 4], [0, 4.]]); G = Fd.Field([room], .25, (0., 0.), 6); F = Fd.Field([room], .25, (.11, .07), 6)           # the same matter counted by other points: what the balance must bridge
r = np.random.default_rng(568651); D = lambda X, c, R: 1.*(np.hypot(*(X-np.array(c)).T) < R); one = np.ones
def run(c0, law='quad', most=.1): w, big = Ba.two(G.W, c0(G.X), F.W, c0(F.X), most); p, *_ = G.step(law, c0(G.X), .1, 1e-4, W=w, trace=0.); return w, big, G.value(law, p)
print('a. stuffs that fill the room between them'); c = r.uniform([1, 1], [4, 3], (2, 2)); A = lambda X: D(X, c[0], .6); B = lambda X: D(X, c[1], .4)*(1-A(X)); C = lambda X: 1-A(X)-B(X)
for name, L in (('two: A, 1 - A', (A, lambda X: 1-A(X))), ('three: A, B, rest', (A, B, C))):
    for law in ('quad', 'share'): R = [run(f, law) for f in L]; s = sum(z[2](G.X) for z in R)-1; w = [z[0]/G.W for z in R]; print('  %-20s %-6s sum of the parts off by at most %.1e, mean %.1e | weights of the parts apart by %.1e | changed by %s' % (name, law, abs(s).max(), G.W@abs(s)/20, max(abs(a-w[0]).max() for a in w), ['%.1e' % z[1] for z in R]))
print('b. two blobs, far apart; the near one is missed by the points by a planted share')
P = lambda X: D(X, (1.2, .3), .25); Q = lambda X: D(X, (4, 3), .5); d = np.hypot(*(G.X-[4, 3]).T) < .8; dF = np.hypot(*(F.X-[4, 3]).T) < .8
for m in (0., .1, .3):                                  # the new points see m less of the near blob than there was
    f = lambda X: P(X)+Q(X); c1 = (1-m)*P(G.X)+Q(G.X); w, big = Ba.two(G.W, c1, F.W, f(F.X), 9.); far = (w[d]@c1[d])/(G.W[d]@c1[d])-1; near = (w[~d]@c1[~d])/(F.W[~dF]@f(F.X)[~dF])-1; print('  near blob missed by %.0f %%: far one changed by %+.2f %%, near one still off by %+.1f %%, largest change of a weight %.3f' % (100*m, 100*far, 100*near, big))
print('c. one small sharp blob: 40 places each')
for R in (.03, .06, .1, .15, .25, .5):
    st, bg = 0, []
    for k in range(40):
        c = r.uniform([.6, .6], [4.4, 3.4])
        try: bg.append(Ba.two(G.W, D(G.X, c, R), F.W, D(F.X, c, R))[1])
        except path.Miss: st += 1
    print('  radius %.2f (%.2f cells): stopped %d of 40; else weights changed by %.3f mean, %.3f most' % (R, R*4, st, np.mean(bg) if bg else np.nan, max(bg, default=np.nan)))
print('d. least weight over the plain one, any values: ', end=''); lo = 9
for k in range(200):
    c = r.normal(size=len(G.W))*10**r.uniform(-3, 3); T = float(G.W@c)*(1+r.uniform(-.02, .02))
    try: w, big = Ba.two(G.W, c, np.array([G.W.sum()]), np.array([T/G.W.sum()])); lo = min(lo, (w/G.W).min())
    except path.Miss: pass
print('%.3f' % lo)
print('a2. control, the same without weights: ', end='')
for law in ('quad', 'share'): s = sum(G.value(law, G.step(law, f(G.X), .1, 1e-4, trace=0.)[0])(G.X) for f in (A, B, C))-1; print(law, 'parts off by at most %.1e, mean %.1e' % (abs(s).max(), G.W@abs(s)/20), end='; ')
