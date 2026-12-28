"""more plane scenes drawn from a seed. at rest: scs:SEED:NAME; paths of scenes (told places, at rest): path:SEED:NAME; steps with inertia: mv:SEED:NAME"""
import math, numpy as np, mscene as ms
from mscene import *
from mfresh import push, dist
R0 = np.array(PLAIN, float); R1 = np.array(INWARD, float)
def ribbon(M, t):
    M = np.asarray(M, float); d = np.diff(M, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1); N = [n[0]]+[(a+b)/(1+a@b) for a, b in zip(n[:-1], n[1:])]+[n[-1]]; N = np.array(N)*t/2; return np.concatenate([M-N, (M+N)[::-1]])
def hull(r, n, a, b):
    while True:
        t = np.sort(r.uniform(0, 2*math.pi, n)); g = np.diff(np.r_[t, t[0]+2*math.pi])
        if g.min() > .5 and g.max() < 2.6: return rot(np.stack([a*np.cos(t), b*np.sin(t)], 1), r.uniform(0, math.pi))
def oval(a, b, t, n=36): s = np.arange(n)*2*math.pi/n; return rot(np.stack([a*np.cos(s), b*np.sin(s)], 1), t)
def pie(c, deg, r, turn): k = max(2, int(math.ceil(deg/60))); a = turn+np.radians(np.linspace(0, deg, k+1)); return np.concatenate([[c], np.asarray(c)+r*np.stack([np.cos(a), np.sin(a)], 1)])
def rest(seed):
    S = {}; r = np.random.default_rng([seed, 31]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); sg = lambda: float(r.choice([-1., 1.])); O = [1]
    down = lambda P, x, g, y=2.6: push(P+[x, y], [R0], (0, -1), g); inn = lambda P, g: push(P+[1.2, 1.], [R1], (1.8, 1.2), g); on_ = lambda P, x, base, g: push(P+[x, 3.4], [base], (0, -1), g); on = lambda P, x, base, g: (lambda Q: Q-[0, dist(Q, base)-g])(on_(P, x, base, g))
    def new(name, bodies, open=(), room=PLAIN, **kw): q = np.random.default_rng([seed, len(S), 33]); S[name] = scene(name, room, bodies, open, th=float(q.uniform(-.6, .6)), sh=(float(q.uniform(.5, 1.5)), float(q.uniform(.5, 1.5))), **kw)
    corner = lambda P, g, h: push(push(P+[2., 2.], [R0], (-1, 0), g), [R0], (0, -1), h)
    # V: bodies that shrink or swell, mostly in corners
    new('V_hull_inward', [swell(inn(hull(r, 5, .45, .3), lg(.004, .03)), mat(lg(1, 1e3)), sg())], O, INWARD)
    P = rot(np.array([[-.35, -.3], [.35, -.3], [0, .5]]), 0); P = rot(P, math.atan2(1.2, 1.8)-math.pi/2); new('V_tip_inward', [swell(inn(P, lg(.004, .03)), mat(lg(1, 100)), -1.)], O, INWARD)
    new('V_oval_corner', [swell(corner(oval(u(.3, .5), u(.2, .3), u(0, 3)), lg(.004, .03), lg(.004, .03)), mat(lg(1, 100)), sg())], O)
    w, h = u(.8, 1.4), u(.3, .6); new('V_lies', [swell(np.array([[2.4, 0], [2.4+w, 0], [2.4+w-u(0, .2), h], [2.4+u(0, .2), h]]), mat(lg(1, 100)), sg())], O)
    B = bar(3., .3, 1.6, .6); new('V_on_stiff', [swell(on(hull(r, 4, .4, .3), 3+u(-.4, .4), B, lg(.004, .05)), mat(lg(1, 30)), sg()), (B, mat(lg(1e2, 1e6)))], O)
    x = u(.5, .7); new('V_side_by_side', [swell(np.array([[2.2, 1.5], [3., 1.5], [3., 1.5+x], [2.3, 1.4+x]]), mat(lg(1, 10)), -1.), (np.array([[3., 1.5], [3.7, 1.6], [3.7, 2.], [3., 1.5+x]]), mat(None))], O)
    # H: thin soft sheets
    for n, t in (('thin', lg(.008, .02)), ('mid', lg(.02, .06))):
        new('H_v_alone_'+n, [(bar(u(2.6, 3.4), u(1.8, 2.5), u(1.4, 2.), t, u(-1.5, 1.5)), mat(lg(10, 1e4)))]); new('H_c_alone_'+n, [(bar(u(2.6, 3.4), u(1.8, 2.5), u(1.4, 2.), t, u(-1.5, 1.5)), mat(lg(1, 100), lam=lg(1, 100)))], O)
    t = lg(.02, .06); new('H_v_near', [(down(bar(0, 0, u(1.4, 2.), t, u(-.03, .03)), u(2.4, 3.6), lg(.003, .02)), mat(lg(10, 1e4)))])
    t = lg(.02, .06); new('H_c_near', [(down(bar(0, 0, u(1.4, 2.), t, u(-.03, .03)), u(2.4, 3.6), lg(.003, .02)), mat(lg(1, 100), lam=lg(1, 100)))], O)
    t = lg(.02, .06); new('H_v_lies', [(bar(u(2.4, 3.6), t/2, u(1.4, 2.), t), mat(lg(1, 1e3)))]); t = lg(.02, .06); new('H_c_lies', [(bar(u(2.4, 3.6), t/2, u(1.4, 2.), t), mat(lg(1, 100), lam=lg(1, 30)))], O)
    t = lg(.03, .08); m = np.linspace(-.9, .9, 19); A, f, ph = u(.05, .15), u(1., 2.), u(0, 6); new('H_wave', [(down(ribbon(np.stack([m, A*np.sin(f*math.pi*m+ph)], 1), t), u(2.6, 3.4), lg(.01, .1)), mat(lg(10, 1e3)))])
    t = lg(.03, .08); A, f, ph = u(.05, .15), u(1., 2.), u(0, 6); new('H_c_wave', [(ribbon(np.stack([m, A*np.sin(f*math.pi*m+ph)], 1), t)+[3, 2.1], mat(lg(1, 30), lam=lg(1, 30)))], O)
    t = lg(.02, .06); new('H_edge', [(drop(bar(u(2.6, 3.4), 0, u(1.4, 2.), t, u(.15, .8)), 0.), mat(lg(10, 1e3)))]); t, g = lg(.02, .06), lg(.003, .02); new('H_pair', [(bar(3, 1.8, 1.7, t, 0), mat(lg(10, 1e3))), (bar(3+u(-.5, .5), 1.8+t+g, u(1.2, 1.7), t, 0), mat(lg(10, 1e3)))])
    # G: rigid bodies that touch
    a, L, h = u(-.6, .6), u(1., 1.6), u(.4, .7); c = np.array([3., 1.7]); lo = bar(0, -h/2, L, h); x = u(-.5, .5)*L; up = np.array([[-.4, 0], [u(.3, .6), 0], [u(.2, .5), u(.3, .6)], [-.4+u(-.1, .2), u(.3, .6)]])+[x, 0]; new('G_face', [(rot(lo, a)+c, mat(None)), (rot(up, a)+c, mat(None))])
    B = rot(bar(0, 0, u(1.2, 1.8), u(.4, .7)), u(-.4, .4))+[3, 1.2]; new('G_corner', [(B, mat(None)), (on(hull(r, 3, .5, .4), u(2.7, 3.3), B, 0.), mat(None))])
    B = bar(3., 1.2, 1.6, .5); T = rot(np.array([[0, 0], [1.1, 0], [1.1, .4], [0, .4]]), u(.04, .15))+[2.6, 1.45]; new('G_wedge', [(B, mat(None)), (T, mat(None))])
    x = u(.8, 1.1); new('G_bridge', [(np.array([[2., .8], [2.6, .8], [2.6, 1.5], [2.1, 1.5]]), mat(None)), (np.array([[2.6+x, .7], [3.3+x, .7], [3.2+x, 1.5], [2.6+x, 1.5]]), mat(None)), (np.array([[2.3, 1.5], [3.+x, 1.5], [2.9+x, 1.9], [2.4, 2.]]), mat(None))])
    B = np.array([[2.2, 0], [3.8, 0], [3.8, .5], [2.2, .5]]); new('G_on_soft', [(B, mat(lg(1, 1e3))), (np.array([[2.6, .5], [3.5, .5], [3.4, 1.], [2.5, 1.1]]), mat(None))])
    new('G_leans', [(drop(rot(bar(0, 0, 1.3, .3), u(.3, 1.))+[3, 0], 0.), mat(None))]); B = rot(bar(0, 0, u(1.2, 1.8), .5), u(-.4, .4))+[3, 1.2]; new('G_near', [(B, mat(None)), (on(rot(bar(0, 0, .9, .5), u(-.4, .4)), u(2.7, 3.3), B, lg(.003, .01)), mat(None))])
    B = drop(hull(r, 4, .8, .5)+[3, 0], lg(.003, .006)); new('G_one_near', [(B, mat(None))])
    # J: three stuffs and more at a point
    q = lambda: lg(1, 1e6); z = [np.array([3+u(-.15, .15), 2+u(-.15, .15)]), np.array([2.2, 1.9]), np.array([3.1, 1.3]), np.array([3.8, 2.1]), np.array([2.9, 2.7])]; c00, c10, c11, c01 = (np.array(v) for v in ([2.2, 1.3], [3.8, 1.35], [3.7, 2.7], [2.3, 2.6]))
    Q = [np.array(v) for v in ([c00, z[2], z[0], z[1]], [z[2], c10, z[3], z[0]], [z[0], z[3], c11, z[4]], [z[1], z[0], z[4], c01])]; new('J_cross', [(p, mat(m)) for p, m in zip(Q, (lg(1, 5), lg(10, 100), lg(1, 5), lg(1e3, 1e5)))]); new('J_cross_rigid', [(Q[0], mat(None)), (Q[1], mat(lg(1, 100))), (Q[2], mat(lg(1, 5), k=lg(10, 1e3)))])
    x = u(2.7, 3.3); new('J_tee', [(np.array([[2.2, .5], [3.8, .5], [3.8, .9], [2.2, .9]]), mat(lg(1, 10))), (np.array([[2.3, .9], [x, .9], [x, 1.3], [2.4, 1.4]]), mat(q())), (np.array([[x, .9], [3.7, .9], [3.6, 1.3], [x, 1.3]]), mat(q()))])
    a = u(200, 345); w = u(0, 6); None
    a = u(300, 345); f = u(.4, .8); new('J_sliver', [(pie([3, 2.2], a, .8, w), mat(lg(1, 10))), (pie([3, 2.2], (360-a)*f, .8, w-math.radians((360-a)*f)), mat(lg(1e2, 1e6)))])
    x = u(2.7, 3.3); new('J_on_wall', [(np.array([[2.2, 0], [x, 0], [x, .6], [2.3, .5]]), mat(lg(1, 100))), (np.array([[x, 0], [3.9, 0], [3.7, .5], [x, .6]]), mat(q()))])
    new('J_squeezed', [(np.array([[2.2, 1.6], [3., 1.6], [3., 2.1], [2.3, 2.2]]), mat(lg(1, 10), lam=lg(1, 30))), (np.array([[3., 1.4], [3.8, 1.6], [3.7, 2.2], [3., 2.1]]), mat(lg(10, 1e3)))], O)
    # P, Q: porous, shear-dependent
    new('P_near', [(down(hull(r, 5, .8, .5), u(2.6, 3.4), lg(.003, .02)), mat(1., k=lg(30, 1e4)))]); B = bar(3., .8, 1.8, .4); new('P_on_soft', [(B, mat(lg(1, 100))), (np.array([[2.5, 1.], [3.5, 1.], [3.3, 1.5], [2.6, 1.4]]), mat(1., k=lg(30, 1e3)))]); new('P_sheet', [(bar(3, 2, 1.7, lg(.03, .08), u(-1, 1)), mat(1., k=lg(1e2, 1e4)))])
    new('Q_near', [(down(hull(r, 4, .7, .4), u(2.6, 3.4), lg(.005, .03)), mat(lg(10, 100)))], fluid=mat(1., n=u(.35, .8)), amp=10.); new('Q_thick', [(down(hull(r, 5, .7, .4), u(2.6, 3.4), lg(.01, .1)), mat(None))], fluid=mat(1., n=u(1.2, 1.5)), amp=5.); new('Q_body', [(down(hull(r, 5, .7, .4), u(2.6, 3.4), lg(.01, .1)), mat(lg(5, 50), n=u(.4, .8)))], amp=10.)
    # M: stiffness against narrow gaps
    for n, a, b in (('a', 1., 30.), ('b', 30., 1e3), ('c', 1e4, 1e6)): new('M_near_'+n, [(down(hull(r, 4, .75, .45), u(2.5, 3.5), lg(.003, .03)), mat(lg(a, b)))])
    B = rot(bar(0, 0, 1.6, .5), u(-.3, .3))+[3, .9]; new('M_two', [(B, mat(lg(1, 100))), (on(hull(r, 4, .6, .4), u(2.7, 3.3), B, lg(.003, .02)), mat(lg(1e3, 1e6)))])
    return S
def paths(seed):
    """told places, at rest, unit loads: closing to touch, sliding while touching, tilting flat"""
    r = np.random.default_rng([seed, 32]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); M = {}; kw = dict(th=u(-.5, .5), sh=(u(.5, 1.5), u(.5, 1.5))); gaps = (.1, .05, .025, .0125, .006, .003, .0015, 7e-4, 3e-4, 1e-4, 3e-5, 0.)
    lo = np.array([[2.1, 1.1], [3.8, 1.1], [3.8, 1.6], [2.2, 1.6]]); up = np.array([[2.7, 0], [3.5+u(0, .5), 0], [3.6, .5], [2.8, .45]]); so = mat(lg(3, 30)); st = mat(lg(1e2, 1e4)); rg = mat(None); tt = lg(.03, .06)
    for n, (a, b) in dict(rr=(rg, rg), rs=(rg, so), ss=(st, so)).items(): M['close_'+n] = [scene(n, PLAIN, [(lo, a), (up+[0, 1.6+g], b)], **kw) for g in gaps]
    M['close_wall'] = [scene('w', PLAIN, [(up+[0, g], so)], **kw) for g in gaps]; M['close_sheet'] = [scene('w', PLAIN, [(bar(3, tt/2+g, 1.6, tt), so)], **kw) for g in gaps]
    s = np.r_[np.arange(0, .45, .06), .47, .49, .4975, .5, .5025, .51, .53, .6]                         # the upper body's left lower corner passes the lower one's right upper corner at .5 (touching at one point, then apart)
    for n, (a, b) in dict(rr=(rg, rg), ss=(st, so)).items(): M['slide_'+n] = [scene(n, PLAIN, [(lo, a), (up+[.6+x, 1.6], b)], **kw) for x in s]
    M['tilt_rr'] = [scene('t', PLAIN, [(lo, rg), (rot(up-[2.7, 0], a)+[2.7, 1.6], rg)], **kw) for a in (.3, .2, .1, .05, .025, .012, .006, .003, .001, 3e-4, 0.)]
    M['calm_rr'] = [scene('c', PLAIN, [(lo, rg), (up+[.1+1e-3*i, 1.6], rg)], **kw) for i in range(10)]; M['calm_soft'] = [scene('c', PLAIN, [(bar(2.6+1e-3*i, .03, 1.6, tt)+[0, .01], so)], **kw) for i in range(8)]
    return M
def moves(seed):
    """steps with inertia: a body that shrinks in a corner; a soft sheet sliding down on a wall and stopping; two rigid bodies pushed on while they touch"""
    r = np.random.default_rng([seed, 34]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); M = {}; kw = dict(th=u(-.5, .5), sh=(u(.5, 1.5), u(.5, 1.5)), noload=True); n = 12
    H = hull(r, 5, .5, .35); H = H-cen(H); H = push(push(H+[2., 2.], [R0], (-1, 0), .02), [R0], (0, -1), .02); c = cen(H); A = area(H); m = mat(lg(1, 30), rho=30.); o = []
    for i in range(1, n+1): V0, V1 = (A*(1-.4*.5*(1-math.cos(math.pi*z/n))) for z in (i-1, i)); o.append(scene('s', PLAIN, [swell((H-c)*math.sqrt(V1/A)+c, m, (V1-V0)*n)], [1], mat(1., rho=30.), a=float(n), **kw))
    M['shrink'] = o; o = []; t = .05; v = .003; a = 300.; m = mat(20., rho=a*v)
    for i in range(12):                                                      # a sheet pushed down to a gap of .003, then along the wall
        y = max(.006-i*.0006, .003); x = max(i-5, 0)*v; s = scene('d', PLAIN, [(bar(2.8+x, y+t/2, 1.6, t), m)], fluid=mat(1., rho=a*v), a=1/v, **kw); f = [0., -3e3] if i < 6 else [20., 0.]; s['drive'] = [dict(loads(np.array(s['bodies'][0]['poly']), m, 0)[0], f0=(rot([f], kw['th'])[0]/(1.6*t)).tolist())]; o.append(s)
    M['sheet_wall'] = o; o = []; lo = np.array([[2.1, 1.1], [3.8, 1.1], [3.8, 1.6], [2.2, 1.6]]); up = np.array([[2.7, 1.6], [3.7, 1.6], [3.6, 2.1], [2.8, 2.05]]); dt = 1/24; m = mat(None, rho=100.)
    for i in range(12):                                                      # two rigid bodies apart by .02, come together in six steps, go on as one
        g = max(.02*(1-(i+1)/6), 0.); s = scene('r', PLAIN, [(lo+[i*dt*.5, 0], m), (up+[i*dt*.5, g], m)], fluid=mat(1., rho=100.), a=1/dt, **kw); s['drive'] = [dict(loads(np.array(s['bodies'][b]['poly']), m, b)[0], f0=(rot([f], kw['th'])[0]/area(np.array(s['bodies'][b]['poly']))).tolist()) for b, f in ((0, [20., 5.]), (1, [20., -40.]))]; o.append(s)
    M['join'] = o; return M
def get(n):
    k, s, m = n.split(':'); s = int(s)
    if k == 'scs': return rest(s)[m]
    if k == 'fresh': import mfresh; return mfresh.fresh(s)[m]
    raise KeyError(n)
if __name__ == '__main__':
    import sys
    s = int(sys.argv[1]); X = lambda a, b, z: (b[0]-a[0])*(z[1]-a[1])-(b[1]-a[1])*(z[0]-a[0])
    def look(k, sc):
        R = np.array(sc['room']); B = [np.array(b['poly']) for b in sc['bodies']]; bad = []
        for p in B:
            if area(p) <= 0: bad.append('neg')
            if not (ms.inpoly(p, R) | (ms.segd(p, R) < 1e-8)).all(): bad.append('out')
            q = np.roll(p, -1, 0); n = len(p); bad += ['cross' for i in range(n) for j in range(i+2, n) if not (i == 0 and j == n-1) and X(p[i], q[i], p[j])*X(p[i], q[i], q[j]) < 0 and X(p[j], q[j], p[i])*X(p[j], q[j], q[i]) < 0]
        for i, a in enumerate(B):
            for j, b in enumerate(B):
                z = ms.within(a)[0]
                if i != j and (ms.inpoly(z, b) & (ms.segd(z, b) > 1e-6)).any(): bad.append('overlap')
        g = [float('%.3g' % dist(p, R)) for p in B]+[float('%.3g' % dist(B[i], B[j])) for i in range(len(B)) for j in range(i)]; return g, bad
    for k, sc in rest(s).items(): print(k, *look(k, sc), [(b['mat']['mu'] and float('%.3g' % b['mat']['mu']), b['mat']['lam'] and round(b['mat']['lam'], 1), round(b['mat']['k']), round(b['mat']['n'], 2)) for b in sc['bodies']])
    for f in (paths, moves):
        for k, L in f(s).items(): q = [look(k, sc) for sc in L]; print(k, len(L), [x[0] for x in q][::4], sorted({y for x in q for y in x[1]}))
