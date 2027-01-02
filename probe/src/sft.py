"""sft.py: soft bodies, one switch at a time.
python sft.py SCENE|layer STEP OUT.json [grid=.025] [level=1] [inn=1] [coat=1] [room=1] [flow=1e-3] [most=25] [next=1e-5] [cure=1] [steps=N] [T=] [mu=1] [Gx=1] [trials=] [point=FLAGSHIP|HARD] [len=7] [swing=.6] [amp=]
inn, coat: 2 cuts every triangle inside the body / of its coat in four (the sides on the skin stay, so each part is changed alone); room: size of the room's cells over the usual; level: all cells.
lay (0: no cell for the water's layer in one step), across, along: the size law's numbers.
mu, Gx: viscosity, stiffness times this (planted faults)."""
import sys, json, time, resource, numpy as np
import scene as sc, form as fo, solve as so, step as st, grid as gr, outline as ol
def finer(G, on, what):                                          # what: tags whose triangles are cut; on: corners on the skin
    X = G.X; t = G.tag[:, None].repeat(3, 1); cut = np.zeros(len(G.E), bool)
    for k in what: cut[G.TE[G.tag == k]] = True
    cut &= ~on[G.E].all(1)
    n = np.full(len(G.E), -1); n[cut] = len(X)+np.arange(cut.sum()); Y = np.concatenate([X, X[G.E[cut]].mean(1)]); T, tag = [], []
    for v, e, k in zip(G.T, n[G.TE], G.tag):                     # sides 01, 12, 20
        c = e >= 0; m = c.sum()
        if m == 0: q = [v]
        elif m == 3: q = [[v[0], e[0], e[2]], [e[0], v[1], e[1]], [e[2], e[1], v[2]], [e[0], e[1], e[2]]]
        elif m == 2: i = int(np.flatnonzero(~c)[0]); a, b, d = v[i], v[(i+1) % 3], v[(i+2) % 3]; f, g = e[(i+1) % 3], e[(i+2) % 3]; q = [[a, b, f], [a, f, g], [g, f, d]]
        else: i = int(np.flatnonzero(c)[0]); a, b, d = v[i], v[(i+1) % 3], v[(i+2) % 3]; f = e[i]; q = [[a, f, d], [f, b, d]]
        T += [list(z) for z in q]; tag += [k]*len(q)
    return gr.Grid(Y, np.array(T), np.array(tag))
def bent(s, P1, z, dt=1., bow=None):
    """the cure tried: at the inner times too the coat stands at least distortion round the matter's own places there; its speed is that place's slope in time"""
    o = {}
    for b, m in s.m.items():
        X = lambda z: s.X[b]+z*(s.X1[b]-s.X[b])+(0 if bow is None else 4*z*(1-z)*bow[b]); h = 1e-3; A, B, C = (m.coat(X(y)) for y in (z-h, z, z+h)); o[b] = (B, (C-A)/(2*h*dt))
    return o
class March(st.March):
    def trial(s, dt, z1, old): s.X1 = s.unpack(z1, s.t+dt)[1]; return super().trial(dt, z1, old)
class Layer:
    """a soft block LEN x 1 in the middle of a still room LEN + 2 by 2, pushed to and fro across by amp sin(w t) y"""
    def __init__(s, o, hard):
        k = 10. if hard else 1.; L = float(o.get('len', 7)); s.rho, s.mu, s.T, s.jumps, s.points = 100.*k, 1., float(o.get('T', .5)), [], None; G = 1000.*k*float(o.get('soft', 1)); s.G, s.amp, s.Ts = G, float(o.get('amp', 1000.*k)), float(o.get('swing', .6)); w = 2*np.pi/s.Ts
        s.ring = bool(float(o.get('ring', 0))); s.room = [L+2, 2.]; s.bodies = [dict(box=[L, 1.], G=G, rho=s.rho, stretch=[[1, 0], [0, 1]])]; s.q0 = np.array([[L/2+1.03, 1., 0.]]); s.mass = np.zeros((1, 3)); s.told = np.zeros((1, 3), bool); z = np.zeros((1, 3)); s.pose = lambda t: s.q0; s.rate = s.after = lambda t: z; s.push = lambda a, b: z; s.carried = lambda t, Y: s.amp*np.sin(w*t)*np.stack([Y[:, 1], 0*Y[:, 1]], 1)
        if s.ring:                                               # a soft disc of radius 1 in a round still room of radius 2, pushed round by amp sin(w t) r (2 r^2 - 1)
            import ring as rg
            C = rg.middle(2., fo.NUM['H']*float(o.get('level', 1))*float(o.get('room', 1)))[1]; s.room = [2*C, 2*C]; s.bodies = [dict(R=1., G=G, rho=s.rho, stretch=[[1, 0], [0, 1]])]; s.q0 = np.array([[C, C, 0.]]); s.carried = lambda t, Y: s.amp*np.sin(w*t)*(2*(Y**2).sum(1)-1)[:, None]*np.stack([Y[:, 1], -Y[:, 0]], 1); fo.Walls = Round
            ol.wall = lambda p, W, H: [(W/2-np.hypot(*(p[:, :2]-W/2).T).max(), p[0, :2], np.array([1., 0]))]
class Round:
    """the round room in place of the four walls (layout only, R11OUT's)"""
    def __init__(s, W, H, k): import ring as rg; h = fo.NUM['H']*k; s.soft = False; s.rho = 0.; s.G, d, g, P = rg.room(2., h*ROOM[0]); s.K = P; s.on = d < 1e-12; s.F = gr.fade(s.G, d, g, fo.NUM['L'], fo.NUM['B']); s.fixed = np.flatnonzero(s.on); s.rows = fo.pack(np.stack([P, np.roll(P, -1, 0)], 1)); s.cap = s.kor = np.zeros((3*len(s.G.T), 3)); s.rim = np.zeros((0, 2), int); x, y = P.T; s.area = .5*(x*np.roll(y, -1)-y*np.roll(x, -1)).sum()
ROOM = [1.]
def coatdet(F, P, M): f = np.einsum('tij,tj->ti', M.L, P.ravel()[M.J]); return (f[:, 0]*f[:, 3]-f[:, 1]*f[:, 2]).min()
def at(F, g, P, x):                                              # the flow's speed at the places P in the water
    o = []
    for p in P:
        tag = np.full((1, F.nb), -1)
        for b in range(F.nb):
            i = slice(F.off[b], F.off[b]+F.coat[b]) if b else slice(0, F.off[1]); V = g['V'][i]; c = [(V[:, (k+1) % 3, 0]-V[:, k, 0])*(p[1]-V[:, k, 1])-(V[:, (k+1) % 3, 1]-V[:, k, 1])*(p[0]-V[:, k, 0]) for k in range(3)]; c = np.min(c, 0); j = int(c.argmax())
            if c[j] > -1e-13: tag[0, b] = F.off[b]+j
        pc = (np.array([p], float), np.ones(1), np.array([0, 1]), tag, np.array([0, 1]), np.array([0, 0])); z = F.sums(g, pc, 8, x).sum(0); o.append(z[-2:].tolist())
    return o
def main(a):
    name, dt, out = a[0], float(a[1]), a[2]; o = dict(z.split('=') for z in a[3:]); g = lambda k, d: float(o.get(k, d)); odd = set(o)-set('grid level inn coat room flow most steps T mu Gx point len swing amp soft next lay across along cure file ring far'.split())
    if odd: raise SystemExit('not known: %s' % odd)
    hard = 'HARD' in name or o.get('point') == 'HARD'; layer = name == 'layer'; s = Layer(o, hard) if layer else sc.Scene(o.get('file', 'soft_scenes.json'), name, 'HARD' if hard else 'FLAGSHIP'); s.mu *= g('mu', 1); [b.update(G=b['G']*g('Gx', 1)) for b in s.bodies]; st.FLOW = g('flow', 1e-3); st.MOST = int(g('most', 25)); st.STILL = g('next', 1e-5); st.so.FAR = g('far', 1e-6); cols = gr.columns; fo.NUM.update({q: type(fo.NUM[q])(float(o[k])) for k, q in dict(lay='layer', across='across', along='along').items() if k in o}); room = gr.room; what = ([1] if g('inn', 1) == 2 else [])+([0] if g('coat', 1) == 2 else [])
    ROOM[0] = g('room', 1); gr.room = lambda W, H, h: room(W, H, h*g('room', 1))
    if what:
        S = ol.shape(s.bodies[0])
        def new(b, u, d, filled=0): G = cols(b, u, d, filled); return finer(G, abs(ol.dist(S, G.X)[0]) < 1e-9, what)
        gr.columns = new
    log = []; say = lambda z: (print(z, flush=True), log.append(z)); np.set_printoptions(linewidth=200, precision=5); w0 = time.time(); F = fo.Form(s.room, s.bodies, s.rho, s.mu, g('grid', min(.025, dt)), g('level', 1), s.mass); F.area = getattr(F.B[0], 'area', F.area); pieces = F.pieces
    def kept(c, *z):                                             # a cut that loses area: keep the grids for a look
        try: return pieces(c, *z)
        except fo.Stop: np.savez_compressed(out.replace('.json', '_stop.npz'), V0=c['Vl'][0], V1=c['Vl'][1], rim=c['rim'][1], S=c['S'], K=c['K'], X=m.X[1]); raise
    F.pieces = kept; March.bent = bent if g('cure', 0) else st.March.bent; m = March(F, s, say); M = m.m[1]
    say('%s step %g %s: %d amounts, %.1f s; first cell %.3g factor %.3g, triangles coat %d inside %d room %d' % (name, dt, o, F.n, time.time()-w0, F.B[1].first, F.B[1].growth, F.coat[1]//3, (F.off[2]-F.off[1]-F.coat[1])//3, F.off[1]//3))
    R = dict(name=name, step=dt, options=o, n=F.n, t=[], P=[], V=[], J=[], W=[], E=[], book=[], turn=[], rise=[], trials=[], coat=[], passes=[], u=[], d=[], det=[], sec=[], left=[], mid=[], log=log, end='done', soft=[s.rho, s.bodies[0]['G'], s.mu])
    Z = st.Z; D = s.rho*M.area.sum(); mid0 = s.q0[0, :2]; V0 = np.zeros(3); yi, yo = ((.3, .6, 1.), (1.1, 1.3, 1.6)) if layer and s.ring else ((.2, .4, .5), (.6, .7, .8)); node = int(np.hypot(*(M.rest-[0, yi[2]]).T).argmin()) if layer else 0
    def bodies(x):
        c = F.place(m.q[m.r], None, {1: (m.P[1], 0*m.P[1])}); Vm = M.speeds(c, m.X[1]); h, mid = M.means(c, Vm); W = c['V'][M.i]; A = fo_areas(W); Y = np.einsum('ki,tix->tkx', S6, W).reshape(-1, 2)[M.pick]-mid; return c, Vm, h@x, mid, s.rho*float((M.products(A)@Y*Y).sum())
    from matter import areas as fo_areas, S6
    n = int(o['steps']) if 'steps' in o else int(round(g('T', s.T)/dt))
    try:
        for i in range(n):
            t0 = m.t; h = m.advance(dt); c, Vm, V, mid, J = bodies(m.x); X = m.X[1]; dr = h['push'].ravel().copy()
            if s.carried:
                for z in Z: q = s.carried(t0+z*dt, M.rest); p = M.products(M.area)@q; r = X-mid; dr += .5*np.array([*p.sum(0), (r[:, 0]*p[:, 1]-r[:, 1]*p[:, 0]).sum()])
            P = dr-np.array([D, D, J])*(V-V0)/dt; V0 = V
            for k, v in dict(t=m.t, P=P.tolist(), V=V.tolist(), J=J, W=h['stored'], E=h['energy'], book=h['book'], turn=max(h['work'], h['loss'], -h['work']), rise=h['rise'], trials=h['trials'], passes=h['passes'], det=M.det(X), coat=float(coatdet(F, m.P[1], M)), sec=h['wall'], left=h['left'], mid=mid.tolist()).items(): R[k].append(v)
            if layer: ys = np.array(yo); u = (Vm@m.x).reshape(-1, 2); R['u'].append([u[int(np.hypot(*(M.rest-[0, y]).T).argmin())].tolist() for y in yi]+at(F, c, s.q0[0, :2]+np.stack([0*ys, ys], 1), m.x)); R['d'].append((X[node]-M.rest[node]-mid0).tolist()); R['y'] = [*(float(M.rest[int(np.hypot(*(M.rest-[0, y]).T).argmin())][1]) for y in yi), *ys]
            say('t %.4f P %s V %s W %.4g book %.1e rise %.1e left %.1e trials %d %s %.0fs %.1fGB %s' % (m.t, P, V, h['stored'], h['book']/max(R['turn'][-1], 1e-300), h['rise']/max(R['turn'][-1], 1e-300), h['left'], h['trials'], ' '.join('%.0e' % z for z in h['passes']), h['wall'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, np.round(np.array(R['u'][-1]), 5).tolist() if layer else '')); json.dump(R, open(out, 'w'))
    except fo.Stop as e: R['end'] = 'STOP at t %.4f: %s' % (m.t, e); say(R['end'])
    json.dump(R, open(out, 'w'))
if __name__ == '__main__': main(sys.argv[1:])
