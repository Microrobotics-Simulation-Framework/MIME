"""jump.py: after a march, one more step over the SAME old flow to places moved a little (all bodies move only by the first moving body's shift): the force as a function of place. What a smooth curve can't carry is a jump. And slopes by differences of many sizes.
python jump.py FILE.json:NAME --dt .05 --H .25 --T .5 --n 41 --by .0005"""
import json, argparse, numpy as np, march
def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--T', type=float, default=.5); a.add_argument('--passes', type=int, default=2); a.add_argument('--n', type=int, default=41); a.add_argument('--by', type=float, default=.0005); a.add_argument('--rule', default='plain'); a.add_argument('--out', default='out.json'); z = a.parse_args()
    f, _, n = z.scene.partition(':'); d = json.load(open(f))[n]; rho = d['rho'][z.point]; o, S = march.told(d, rho, z.dt, z.H, z.rule, z.passes, z.T, z.point == 'HARD'); q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); mv = int(np.flatnonzero(abs(V).sum(1))[0]); t = z.T; e = V[mv]/np.hypot(*V[mv, :2]) if np.hypot(*V[mv, :2]) else np.array([0, 0, 1.]); pose = lambda s: q0+march.ramp(s)[0]*V; rate = lambda s: march.ramp(s)[1]*V
    def F(s):
        D = np.zeros_like(q0); D[mv] = s*e; v0 = S.end['v'].reshape(-1, 3); sh = lambda g: ((pose(t+g*z.dt)+g*D).ravel(), (rate(t+g*z.dt)+D/z.dt).ravel()); return S.step(z.dt, pose(t+z.dt)+D, rate(t+z.dt), sh, two=z.rule == 'two')[0].ravel()
    s = z.by*(np.arange(z.n)-(z.n-1)/2); Y = np.array([F(x) for x in s]); big = np.abs(Y).reshape(len(Y), -1, 3).max(0); sc = np.repeat(np.c_[np.hypot(big[:, 0], big[:, 1])[:, None]], 3, 1).ravel(); out = {}
    for deg in (4, 8): u = s/s[-1]; c = np.polynomial.chebyshev.chebfit(u, Y, deg); r = Y-np.polynomial.chebyshev.chebval(u, c).T; out[deg] = (abs(r).max(0)/sc*100).tolist()
    st = np.diff(Y, axis=0); kink = abs(np.diff(st, n=2, axis=0)).max(0)/sc*100; print('largest departure from a smooth curve, % of the force: degree 4', np.round(out[4], 5), 'degree 8', np.round(out[8], 5), 'third differences', kink.round(6), flush=True)
    near = []
    for x in (s[0], s[len(s)//3], s[-1]):
        G = {h: (F(x+h)-F(x-h))/2/h for h in (1e-2, 1e-3, 1e-4, 1e-5, .25e-6)}; near.append({str(h): g.tolist() for h, g in G.items()}); w = np.abs(G[1e-4]).max(); print('slopes against that of 1e-4, % of the largest:', {h: float((abs(g-G[1e-4]).max()/w*100).round(5)) for h, g in G.items()}, flush=True)
    json.dump(dict(scene=n, point=z.point, dt=z.dt, H=z.H, passes=z.passes, rule=z.rule, s=s.tolist(), F=Y.tolist(), scale=sc.tolist(), left=out, kink=kink.tolist(), slopes=near), open(z.out, 'w'))
if __name__ == '__main__': main()
