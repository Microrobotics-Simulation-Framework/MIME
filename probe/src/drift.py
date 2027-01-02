"""drift.py OUT [turn=deg of the soft grid] [roomturn=deg] [rigid=1] [more of sft.py's]: the disc in the round room, motion split in waves round the circle: m = 0 (turning), 1 (sideways), 2, 3, and the books of the momentum"""
import sys, json, time, numpy as np, form as fo, step as st, sft, ring as rg, grid as gr, matter as mt
a = sys.argv[1:]; o = dict(z.split('=') for z in a[1:]); f = lambda k, d: float(o.get(k, d)); o['ring'] = '1'; np.set_printoptions(linewidth=220, precision=5, suppress=True)
s = sft.Layer(o, o.get('point') == 'HARD'); dt = f('dt', .05); st.STILL = f('next', 1e-5); rt = np.deg2rad(f('roomturn', 0)); tu = np.deg2rad(f('turn', 0)); c0 = s.q0[0, :2].copy(); R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
if f('roomturn', 0):
    room = rg.room
    def turned(R2, H):
        G, d, g, P = room(R2, H); G2 = gr.Grid((G.X-c0)@R(rt).T+c0, G.T); return G2, d, g@R(rt).T, (P-c0)@R(rt).T+c0
    rg.room = turned
if f('even', 0):                                                 # rings of the matter's grid without a seam: every ring keeps all corners of the last one or every second
    def inside(X, on, s_, m):
        Y = X[on]; Z_ = np.roll(Y, -1, 0); R_ = ((Y[:, 0]*Z_[:, 1]-Y[:, 1]*Z_[:, 0])/np.hypot(*(Z_-Y).T)).min(); d = gr.even(s_, m, R_); N = len(X); new = []; T = []; k0 = np.arange(len(Y)); q0_ = np.asarray(on)
        for i in range(1, m):
            P = (1-d[i]/R_)*Y[k0]; h = d[i]-d[i-1]; l = np.hypot(*(np.roll(P, -1, 0)-P).T).mean(); z = 2 if l < .75*h and len(P) % 2 == 0 and len(P) > 8 else 1; keep = np.arange(0, len(P), z); q = N+np.arange(len(keep)); N += len(q); new.append(P[keep]); n = len(P)
            for c in range(len(q)):
                u, v = q[c], q[(c+1) % len(q)]
                if z == 2: a_, b_, e_ = q0_[2*c], q0_[2*c+1], q0_[(2*c+2) % n]; T += [(a_, b_, u), (b_, e_, v), (b_, v, u)]
                else: a_, b_ = q0_[c], q0_[(c+1) % n]; T += [(a_, b_, u), (b_, v, u)] if c % 2 else [(a_, b_, v), (a_, v, u)]
            q0_, k0 = q, k0[keep]
        return np.concatenate([X, *new, np.zeros((1, 2))]), np.array(T+[(q0_[e], q0_[(e+1) % len(q0_)], N) for e in range(len(q0_))])
    gr.inside = inside
if f("mend", 0):                                                 # a place ON the chord of an arc is inside the body too (a disc is two half arcs: its whole middle line was taken as outside)
    import outline as ol
    def within(S, X, old=ol.inside):
        o = old(S, X)
        for p in S:
            if p[4] > 0: m_, h_, T_, N_, R_, c_ = ol.geom(p); o = o | ((np.hypot(*(np.atleast_2d(X)-c_).T) < abs(R_)*(1-1e-12)) & (abs((np.atleast_2d(X)-m_)@N_) <= 1e-12*abs(R_)))
        return o
    ol.inside = within
rigid = f('rigid', 0) > 0
if rigid:
    b = s.bodies[0]; b.pop('G'); b.pop('stretch'); s.carried = None; w = 2*np.pi/s.Ts; A = s.amp*2*np.pi*(2/6-1/4); s.push = lambda p, q: np.array([[0, 0, -A*(np.cos(w*p)-np.cos(w*q))/w/(q-p)]]); s.mass = np.array([[s.rho*np.pi, s.rho*np.pi, s.rho*np.pi/2]])
    if f('kick', 0): pu = s.push; s.push = lambda p, q: pu(p, q)+np.array([[0, f('kick', 0)*s.amp, 0]])
else:
    s.q0[0, 2] = tu
    if f('scale', 1) != 1: pass
F = fo.Form(s.room, s.bodies, s.rho, s.mu, min(.025, dt), f('level', 1), s.mass); F.area = F.B[0].area; m = st.March(F, s, lambda z: None); D = s.rho*np.pi; out = []
if not rigid:
    M = m.m[1]; C = s.carried; s.carried = lambda t, Y: C(t, Y@R(tu).T); th = np.arctan2(*(M.rest@R(tu).T).T[::-1]); r = np.hypot(*M.rest.T); k = abs(r-1) < 1e-3; Yr = M.rest@R(tu).T; L = lambda t: (M.products(M.area)@C(t, Yr)).sum(0); print('load at rest, net / sum of sizes', L(.05), (M.products(M.area)@np.hypot(*C(.05, Yr).T)).sum(), 'amounts', F.n, 'middle', M.products(M.area).sum(0)@M.rest/M.area.sum())
for i in range(int(f('steps', 10))):
    h = m.advance(dt)
    if rigid: z = [*(m.q[0, :2]-c0), m.q[0, 2]]; print('t %.2f moved %.2e %.2e turned %.4f trials %d book %.1e' % (m.t, *z, h['trials'], h['book'])); out.append(z); continue
    c = F.place(m.q[m.r], None, {1: (m.P[1], 0*m.P[1])}); V = M.speeds(c, m.X[1]); u = (V@m.x).reshape(-1, 2); U = M.X if 0 else m.X[1]-c0-Yr; W = M.products(M.area); ps = np.arctan2(*(m.X[1]-c0).T[::-1]); e = np.stack([np.cos(ps), np.sin(ps)], 1); g = np.stack([-np.sin(ps), np.cos(ps)], 1); q = []
    for n in range(5): cs, sn = np.cos(n*ps), np.sin(n*ps); q.append([np.sqrt((1 if n == 0 else 2)*sum(((W@((u*d).sum(1)*y)).sum()/M.area.sum())**2 for y in ((cs,) if n == 0 else (cs, sn)))) for d in (e, g)])
    n_ = M.area.sum(); mo = s.rho*(W@u).sum(0); dv = (W@u).sum(0)/n_; z = dict(t=m.t, mean=dv.tolist(), waves=np.array(q).tolist(), det=M.det(m.X[1]), trials=h['trials'], book=h['book'], mid=((W@(m.X[1]-c0)).sum(0)/n_).tolist()); out.append(z)
    print('t %.2f drift speed %s place %s | waves m=0..4 out %s round %s | det %.3f trials %d book %.0e' % (m.t, dv, np.array(z['mid']), np.array(q)[:, 0], np.array(q)[:, 1], z['det'], z['trials'], z['book']), flush=True)
json.dump(out, open(a[0], 'w'))
