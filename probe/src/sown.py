"""more plane scenes drawn from a seed. at rest: thin-SEED-NAME; marches: mar-SEED-NAME"""
import math, numpy as np, mscene as ms
from mscene import *
from mfresh import push, dist
R0 = np.array(PLAIN, float); R1 = np.array(INWARD, float)
def band(C, t, taper=False):
    """band of thickness t about a smooth line; taper: thickness falls to zero at both ends"""
    d = np.gradient(C, axis=0, edge_order=2); d /= np.hypot(*d.T)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1); s = np.linspace(-1, 1, len(C)); w = (t/2*(1-s*s) if taper else np.full(len(C), t/2))[:, None]; a, b = C-w*n, C+w*n; P = np.concatenate([a, b[1:-1][::-1]] if taper else [a, b[::-1]]); return P if area(P) > 0 else P[::-1]
def lens(n, L, t): s = t/2; R = (L*L/4+s*s)/2/s; a = math.asin(L/2/R); u = np.linspace(-a, a, n//2+1); q = np.stack([R*np.sin(u), R-R*np.cos(u)-s], 1); return np.concatenate([q[:-1], -q[:-1]])
def wave(n, L, t, A, k, ph): x = np.linspace(-L/2, L/2, n//2); return band(np.stack([x, A*np.sin(2*math.pi*k*x/L+ph)], 1), t)
def leaf(n, L, t, b): a = np.linspace(-b, b, n//2+1); R = L/2/b; return band(np.stack([R*np.sin(a), R-R*np.cos(a)], 1), t, True)
def roll(n, r0, pitch, turns, t):
    a = np.linspace(0, turns*2*math.pi, 2000); r = r0+pitch*a/(2*math.pi); l = np.r_[0, np.cumsum(np.hypot(np.diff(r*np.cos(a)), np.diff(r*np.sin(a))))]; th = np.interp(np.linspace(0, l[-1], n//2), l, a); r = r0+pitch*th/(2*math.pi); return band(np.stack([r*np.cos(th), r*np.sin(th)], 1), t)
def rest(seed):
    S = {}; r = np.random.default_rng([seed, 11]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); N = lambda: 2*int(r.integers(10, 25)); down = lambda P, x, g: push(P+[x, 2.3], [R0], (0, -1), g)
    def new(name, bodies, open=(), **kw): q = np.random.default_rng([seed, len(S), 13]); S[name] = scene(name, PLAIN, bodies, open, th=float(q.uniform(-.6, .6)), sh=(float(q.uniform(.5, 1.5)), float(q.uniform(.5, 1.5))), **kw)
    new('L_lens_free', [(rot(lens(N(), u(1.4, 2.2), lg(.04, .15)), u(-1.2, 1.2))+[u(2.7, 3.3), u(1.9, 2.5)], mat(lg(1, 1e3)))]); new('L_lens_gap', [(down(rot(lens(N(), u(1.4, 2.2), lg(.04, .15)), u(-.05, .05)), u(2.4, 3.6), lg(.02, .1)), mat(lg(1, 1e3)))])
    new('L_lens_squeezed', [(rot(lens(N(), u(1.4, 2.2), lg(.06, .2)), u(-1.2, 1.2))+[u(2.7, 3.3), u(1.9, 2.5)], mat(lg(1, 10), lam=lg(1, 30)))], [1])
    new('L_wave_free', [(rot(wave(N(), u(1.4, 2.2), lg(.04, .12), u(.1, .25), u(.8, 1.3), u(0, 6)), u(-1.2, 1.2))+[u(2.7, 3.3), u(1.9, 2.5)], mat(lg(1, 1e3)))]); new('L_wave_gap', [(down(wave(N(), u(1.4, 2.2), lg(.04, .12), u(.1, .25), u(.8, 1.3), u(0, 6)), u(2.4, 3.6), lg(.02, .1)), mat(lg(1, 1e3)))])
    new('L_leaf_gap', [(down(leaf(N(), u(1.4, 2.2), lg(.06, .2), u(.4, 1.)), u(2.4, 3.6), lg(.02, .1)), mat(lg(1, 1e3)))]); new('L_roll_free', [(roll(2*int(r.integers(16, 24)), u(.25, .35), u(.2, .32), u(1.05, 1.5), lg(.04, .08))+[u(2.7, 3.3), u(1.9, 2.5)], mat(lg(1, 1e3)))])
    for i, (a, b) in enumerate(((.05, .1), (.01, .03), (.003, .006), (.001, .0015))):                      # rigid bodies: flat side, then corner, over the floor
        t = 'need' if a >= .01 else 'extreme'; new('G_flat_%d' % i, [(down(bar(0, 0, u(1., 1.8), u(.4, .8)), u(2.4, 3.6), lg(a, b)), mat(None))], tag=t); new('G_corner_%d' % i, [(down(bar(0, 0, u(1., 1.6), u(.3, .7), u(.15, 1.2)), u(2.4, 3.6), lg(a, b)), mat(None))], tag=t)
    return S
def paths(seed):
    M = {}; r = np.random.default_rng([seed, 12]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); kw = dict(th=u(-.5, .5), sh=(u(.5, 1.5), u(.5, 1.5))); th = kw['th']
    P = rot(bar(0, 0, u(1., 1.5), u(.35, .6)), u(-.3, .3))+[1.8, 1.7]; w = np.array([1., u(-.3, .5)]); w /= np.hypot(*w); rho = u(60, 200); om = u(-.3, .3)
    for q in (12, 24, 48):                                                                                    # rigid box, dense fluid, the same path of 1.6 cells with three steps
        o = []
        for i in range(1, int(1.6*q)+1): s = i/q; c = P.mean(0); o.append(scene('B', PLAIN, [(rot(P, om*s, c)+w*s, mat(None))], (), mat(1., rho=rho), a=float(q), given=[[*rot([w], th)[0].tolist(), om]], noload=True, **kw))
        M['B_rigid_%d' % q] = o
    o = []; n = 24; R = u(.3, .4); g = u(.04, .1); c = push(disc(1.4, 1., R, 64), [R1], (1.6, 1.2), g).mean(0); f = lambda t: math.pi*R*R*(1-.33*.5*(1-math.cos(math.pi*t)))
    for i in range(1, n+1): V0, V1 = f((i-1)/n), f(i/n); Q = disc(*c, math.sqrt(V1/math.pi), 64); o.append(scene('A', INWARD, [swell(Q, mat(1.), (V1-V0)*n)], [1], mat(1.), a=float(n), noload=True, **kw))
    M['A_shrink_inward'] = o; o = []; t, g, L = lg(.05, .1), lg(.03, .1), u(1.1, 1.6); m = mat(lg(3, 100), rho=5.); 
    for i in range(1, 31): Q = bar(1.8+i/24, g+t/2, L, t); s = scene('T', PLAIN, [(Q, m)], fluid=mat(1., rho=5.), a=24., noload=True, **kw); s['drive'] = [dict(loads(np.array(s['bodies'][0]['poly']), m, 0)[0], f0=(rot([[20., -4.]], th)[0]/area(Q)).tolist())]; o.append(s)
    M['T_sheet_wall'] = o; o = []; m = mat(lg(.1, 10), rho=10.); Q = rot(bar(0, 0, u(1.1, 1.6), u(.15, .4)), u(-.5, .5)); Q = push(Q+[3, 2], [R0], (0, -1), u(.05, .2))
    for i in range(24): s = scene('D1', PLAIN, [(Q, m)], fluid=mat(1., rho=10.), a=20., noload=True, **kw); s['drive'] = [dict(loads(np.array(s['bodies'][0]['poly']), m, 0)[2], f0=[20., 5.])] if i < 6 else []; o.append(s)
    M['D1_left_alone'] = o; o = []; q = []; d = np.array([1., u(.2, .6)]); Q = rot(bar(0, 0, u(1.1, 1.6), u(.15, .4)), u(-.2, .2))+[2.6, 0]; Q = push(Q+[0, 1.5], [R0], (0, -1), u(.1, .3)); m = mat(lg(1, 100))
    for i in range(20): o.append(scene('E1', PLAIN, [(Q+1e-3*i*d, m)], **kw)); q.append(scene('E1', PLAIN, [(Q+1e-3*i*d, mat(None))], **kw))
    M['E1_soft'] = o; M['E1_rigid'] = q; return M
