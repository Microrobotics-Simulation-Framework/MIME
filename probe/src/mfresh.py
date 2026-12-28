"""fresh scenes from a seed picked after the freeze: the families of the open set, other shapes, angles, gaps, materials"""
import math, sys, numpy as np, mscene as ms
from mscene import *
def dist(P, Q): return min(ms.segd(P, Q).min(), ms.segd(Q, P).min())
def push(P, others, d, g):
    """move P along d until its distance to the outlines in others is g (P starts far away)"""
    d = np.asarray(d, float)/np.hypot(*d); lo, hi = 0., None; f = lambda s: min(dist(P+s*d, Q) for Q in others)-g; s = 0.
    for _ in range(4000):
        r = f(s)
        if r < 1e-10: return P+s*d
        s += r*.999+1e-12 if r > 1e-6 else r
    return P+s*d
def fresh(seed):
    S = {}; k = [0]
    def new(name, room, bodies, open=(), a=0., **kw):
        r = np.random.default_rng([seed, len(S), 7]); S[name] = scene(name, room, bodies, open, th=float(r.uniform(-.6, .6)), sh=(float(r.uniform(.5, 1.5)), float(r.uniform(.5, 1.5))), **kw)
    r = np.random.default_rng([seed, 1]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); O = [1]; R0 = np.array(PLAIN, float); R1 = np.array(INWARD, float); sg = lambda: float(r.choice([-1., 1.]))
    egg = lambda a, b, t: rot(np.stack([a*np.cos(np.arange(100)*2*math.pi/100), b*np.sin(np.arange(100)*2*math.pi/100)], 1), t); tri = lambda s, t: rot(s*np.array([[-.7, -.45], [.8, -.35], [.05, .65]]), t); down = lambda P, x, g: push(P+[x, 2.2], [R0], (0, -1), g)
    inn = lambda P, g: push(P+[1.2, 1.], [R1], (1.8-.0, 1.2), g)                      # towards the corner that sticks in
    # S
    new('S_egg_flat', PLAIN, [swell(down(egg(u(.3, .6), u(.2, .3), u(0, 3)), u(2, 4), lg(.02, .2)), mat(lg(.1, 10)), sg())], O)
    P = bar(0, 0, u(.8, 1.4), u(.12, .3), u(.3, 1.2)); new('S_bar_corner', PLAIN, [swell(push(push(P+[2., 2.], [R0], (-1, 0), lg(.03, .15)), [R0], (0, -1), lg(.03, .1)), mat(lg(.1, 10)), sg())], O)
    new('S_egg_inward', INWARD, [swell(inn(egg(u(.25, .45), u(.2, .3), u(0, 3)), lg(.03, .15)), mat(lg(.1, 10)), sg())], O); new('S_tri_inward', INWARD, [swell(inn(tri(u(.6, .9), u(0, 6)), lg(.03, .15)), mat(1.), sg())], O)
    new('S_bent_flat', PLAIN, [swell(down(rot(elle(-.4, -.4, u(.8, 1.2), u(.2, .35)), u(-.5, .5)), u(2, 4), lg(.04, .2)), mat(lg(.1, 10)), sg())], O); new('S_resists', INWARD, [swell(inn(egg(.35, .25, u(0, 3)), lg(.03, .1)), mat(1., lam=lg(10, 100)), sg())], O)
    a, b = inn(egg(.3, .25, u(0, 3)), lg(.04, .15)), down(tri(.6, u(0, 6)), 4.4, .3); new('S_pair_closed', INWARD, [swell(a, mat(1.)), swell(b+[0, 0], mat(lg(1, 10)), -1.)])
    # T
    t = lg(.04, .3); new('T_v_free', PLAIN, [(bar(u(2.5, 3.5), u(1.8, 2.6), u(1.2, 2.2), t, u(-1.5, 1.5)), mat(lg(1, 1e3)))]); t = lg(.04, .3); new('T_c_free', PLAIN, [(bar(u(2.5, 3.5), u(1.8, 2.6), u(1.2, 2.2), t, u(-1.5, 1.5)), mat(lg(1, 100), lam=lg(1, 30)))], O)
    for i in (1, 2): t = lg(.04, .3); new('T_v_gap%d' % i, PLAIN, [(down(bar(0, 0, u(1.2, 2.2), t, u(-.04, .04)), u(2.2, 3.8), lg(.01, .1)), mat(lg(1, 1e3)))])
    t = lg(.05, .3); new('T_c_gap', PLAIN, [(down(bar(0, 0, u(1.2, 2.2), t, u(-.04, .04)), u(2.2, 3.8), lg(.03, .2)), mat(lg(1, 10), lam=lg(1, 30)))], O)
    t = lg(.05, .4); new('T_v_lies', PLAIN, [(bar(u(2.2, 3.8), t/2, u(1.2, 2.2), t), mat(lg(1, 100)))]); t = lg(.1, .4); new('T_c_lies', PLAIN, [(bar(u(2.2, 3.8), t/2, u(1.2, 2.2), t), mat(lg(1, 10), lam=lg(1, 30)))], O)
    new('T_bent', PLAIN, [(down(arc(0, 0, u(.7, 1.3), lg(.06, .2), u(.6, 1.1), int(sg())), u(2.4, 3.6), lg(.03, .2)), mat(lg(1, 1e3)))])
    # M
    for n, (a, b) in dict(M_low=(1., 5.), M_mid=(5., 200.), M_high=(1e3, 1e6)).items(): new(n, PLAIN, [(down((tri(u(.7, 1.1), u(0, 6)) if r.random() < .5 else egg(u(.5, .8), u(.2, .4), u(0, 3))), u(2, 4), lg(.02, .3)), mat(lg(a, b)))])
    new('M_drop', PLAIN, [(down(egg(u(.4, .7), u(.25, .4), u(0, 3)), u(2, 4), lg(.05, .3)), mat(lg(.01, .3)))], tag='extreme')
    # P Q
    new('P_gap', PLAIN, [(down(tri(u(1., 1.5), u(0, 6)), u(2.4, 3.6), lg(.03, .3)), mat(1., k=lg(10, 1e3)))]); new('P_lies', PLAIN, [(bar(3, .3, u(1.2, 2.), .6), mat(1., k=lg(10, 1e3)))])
    w = lg(.08, .5); new('Q_slot', slot(w, u(.3, .8)), [], [5, 11], fluid=mat(1., n=u(.35, .8)), extra=[dict(side=11, p=6./w)]); new('Q_soft', PLAIN, [(down(egg(u(.4, .7), u(.2, .35), u(0, 3)), u(2.4, 3.6), lg(.05, .2)), mat(lg(1, 100)))], fluid=mat(1., n=u(.35, .8)), amp=10.)
    # J C K
    L, h, a, c = u(.6, 1.), u(.25, .5), u(-.8, .8), np.array([u(2.6, 3.4), u(1.8, 2.4)]); two = [rot(bar(c[0]-L/2, c[1], L, h), a, c), rot(np.array([[c[0], c[1]-h/2], [c[0]+L, c[1]-h/2-u(0, .3)], [c[0]+L*.8, c[1]+h/2+u(0, .3)], [c[0], c[1]+h/2]]), a, c)]
    new('J_soft_stiff', PLAIN, [(two[0], mat(lg(1, 5))), (two[1], mat(lg(20, 1e4)))]); new('J_soft_rigid', PLAIN, [(two[0], mat(None)), (two[1], mat(lg(1, 20)))]); new('J_soft_porous', PLAIN, [(two[0], mat(1., k=lg(30, 1e3))), (two[1], mat(lg(1, 20)))])
    new('J_on_wall', PLAIN, [(np.array([[2.5, 0], [3.3, 0], [3.2+u(-.3, .3), u(.4, .9)], [2.6+u(-.3, .3), u(.4, .9)]]), mat(lg(1, 100)))])
    g = lg(.03, .2); y = g+u(.3, .5); x = u(2.2, 2.8); new('C_flat', PLAIN, [(np.array([[x, g], [x+1.5, g], [x+1.4, y], [x+.1, y]]), mat(lg(1, 10))), (bar(x+u(.8, 1.5), y+.2, u(.8, 1.4), .4), mat(lg(1, 1e3)))]); new('C_gap', PLAIN, [(np.array([[x, g], [x+1.5, g], [x+1.4, y], [x+.1, y]]), mat(lg(1, 10))), (push(egg(.5, .3, u(-.5, .5))+[x+.8, y+1.5], [np.array([[x+.1, y], [x+1.4, y], [x+1.4, y-.1], [x+.1, y-.1]])], (0, -1), lg(.02, .1)), mat(lg(1, 1e3)))])
    new('K_tri_gap', PLAIN, [(down(tri(u(1., 1.4), u(0, 6)), u(2.4, 3.6), lg(.01, .1)), mat(None))]); new('K_box_gap', PLAIN, [(down(bar(0, 0, 1.6, .7, u(-.05, .05)), u(2.4, 3.6), lg(.01, .1)), mat(None))])
    return S
def marches(seed):
    r = np.random.default_rng([seed, 2]); u = lambda a, b: float(r.uniform(a, b)); th = u(-.5, .5); sh = (u(.5, 1.5), u(.5, 1.5)); M = {}; o = []; n = 40; a, b, t = u(.3, .45), u(.2, .3), u(0, 3); egg = lambda s: rot(np.stack([s*a*np.cos(np.arange(100)*2*math.pi/100), s*b*np.sin(np.arange(100)*2*math.pi/100)], 1), t)
    c = push(egg(1.)+[1.2, 1.], [np.array(INWARD, float)], (1.8, 1.2), u(.04, .12)); c = c.mean(0); A = area(egg(1.))
    for i in range(1, n+1): V0, V1 = (A*(1-.35*.5*(1-math.cos(math.pi*z/n))) for z in (i-1, i)); m = mat(1.); o.append(scene('A', INWARD, [swell(egg(math.sqrt(V1/A))+c, m, (V1-V0)*n)], [1], mat(1.), a=float(n), noload=True, th=th, sh=sh))
    M['A_egg_inward'] = o; o = []; P = rot(bar(0, 0, 1.4, u(.15, .3)), u(-.3, .3))+[1.9, 1.5]; w = np.array([1., u(-.2, .5)]); w = w/np.hypot(*w); rho = u(50, 200); m = mat(u(5, 50), rho=rho)
    for i in range(1, n+1):
        s = scene('B', PLAIN, [(P+w*i/24, m)], (), mat(1., rho=rho), a=24., noload=True, th=th, sh=sh); s['drive'] = [dict(loads(np.array(s['bodies'][0]['poly']), m, 0)[0], f0=(20*rot([w], th)[0]/area(P)).tolist())]; o.append(s)
    M['B_soft_carried'] = o; o = []
    for i in range(1, n+1): s = scene('B', PLAIN, [(P+w*i/24, mat(None))], (), mat(1., rho=rho), a=24., given=[[*rot([w], th)[0].tolist(), 0.]], noload=True, th=th, sh=sh); o.append(s)
    M['B_rigid_carried'] = o; return M
if __name__ == '__main__':
    for sd in map(int, sys.argv[1:]):
        F = fresh(sd); 
        for k, s in F.items():
            R = np.array(s['room']); B = [np.array(b['poly']) for b in s['bodies']]
            for p in B: assert ms.area(p) > 0 and (ms.inpoly(p, R) | (ms.segd(p, R) < 1e-8)).all(), (sd, k)
            g = [round(dist(p, R), 4) for p in B]+([round(dist(*B), 4)] if len(B) > 1 else [])
            if len(B) > 1 and len(sys.argv) < 3: pass
            if len(sys.argv) < 3: print(k, g, [(round(b['mat']['mu'], 2) if b['mat']['mu'] else None, b['mat']['lam'] and round(b['mat']['lam'], 1), round(b['mat']['k'], 1)) for b in s['bodies']], s['tag'])
        marches(sd)
    print('ok', len(F))
