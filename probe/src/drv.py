"""A soft body with a drive in the room, and its force. python drv.py OUT scene=... key=value
The drive is a push spread over the whole body: f_x/A, f_y/A and turn*(r across)/I at every point of it; each of the three is either found so that the body's mean speed (momentum over mass, turning momentum over I) is as told, or given.
Read after every step: `drive` (3), `P` = force of the body on the water (x, y, turn about the body's middle, and shear = sum of t_x*(y-yc)+t_y*(x-xc)), from the WATER's cells at the outline; `Pb` the same from momentum and stress inside the body (another sum of the same solve)."""
import sys, json, time, resource, numpy as np, rm, run, scn, soft
from rm import W5, N5, D5
class Drv(soft.Soft):
    def __init__(s, rest, F0, c, G, room, rho, dt, order, f, geo, told, force, mub=0., foot=None, corners=True, field=None):
        s.foot, s.told, s.force, s.sharp = foot, told, force, corners; s.field = field; s.Y = s.gu = None; super().__init__(rest, F0, c, G, room, rho, dt, order, f, geo, mub=mub); s.lam = np.zeros(3); s.Z0 = s.M.small()[s.sub()]-np.array(c, float); s.c1 = np.array(c, float);
    def sized(s, g):                               # foot = (half width, size): a fine strip of outline that will come near the floor
        old = g.size
        if s.foot:
            w, h0 = s.foot
            def size(x):
                m = np.array([s.now()[0], s.low()]); d = np.hypot(np.maximum(0, abs(x[:, 0]-m[0])-w), x[:, 1]-m[1]); return np.minimum(old(x), (h0+.3*d)*s.f)
            g.size = size
        return g
    def now(s): return s.shape0.mean(0) if s.inner is None else s.inner[0].mean(0)
    def low(s): return (s.shape0 if s.inner is None else s.inner[0])[:, 1].min()
    def shape_corners(s): return super().shape_corners() if s.sharp else []
    def build(s):
        if s.inner is None:
            g = s.sized(rm.Geo(s.S['room'], [s.shape0], f=s.f, **s.geo)); s.ring = rm.cutl(s.shape0, g.size); h = rm.Geo(s.ring, [], f=1., **s.geo); h.size = lambda x: np.minimum(g.size(x), .4*s.f); X, t, mk = rm.mesh(h, [s.ring], 'Y'); s.inner = [X, t]; s.nr = len(s.ring)
        X, t = s.inner; ring = X[:s.nr]; g = s.sized(rm.Geo(s.S['room'], [ring], f=s.f, **s.geo)); c0 = s.shape_corners(); g.c = ring[c0]; wall = rm.cutl(s.S['room'], g.size); Y, r, mk = rm.mesh(g, [wall, ring], 'Y'); s.nreb += 1; nw = len(wall); ny = len(Y); mp = np.r_[nw+np.arange(s.nr), ny+np.arange(len(X)-s.nr)]
        M = rm.Tri(np.concatenate([Y, X[s.nr:]]), np.concatenate([r, mp[t]]), np.r_[np.where(np.arange(ny) < nw, 1, 0), np.zeros(len(X)-s.nr, int)], 0, None); M.mark[mp] = 2; M.bv = [mp]; return M
    def to(s, M, q1):                              # places of the body's corners: kept by the same rule as its stretch (Y), the mesh goes where the last two speeds send it
        if s.Y is None: s.Y = s.Yo = M.X[M.bv[0]].copy()
        o2 = s.order == 2 and not s.first; return [(4*s.Y-s.Yo)/3+2*s.dt/3*(2*s.uv-s.uo if s.gu is None else s.gu) if o2 else s.Y+s.dt*(s.uv if s.gu is None else s.gu)]
    # the law without its hidden pressure: for matter that keeps its volume |F|^2 - 2 det F = (F00-F11)^2+(F01+F10)^2, nought at rest, never below nought, quadratic in F (kind 0: |F|^2 itself, as in round 9)
    kind = 1
    def dv(s, F): return np.stack([F[..., 0, 0]-F[..., 1, 1], F[..., 0, 1]+F[..., 1, 0]], -1)
    def W(s, F): return .5*s.G*np.einsum('e,q,eqk->', s.Ar, W5, s.dv(F)**2)+(0 if s.kind else s.G*np.einsum('e,q,eq->', s.Ar, W5, np.linalg.det(F)))
    def soft(s, K, Z, Gb, o2, dt):
        if not s.kind: return super().soft(K, Z, Gb, o2, dt)
        s.o2 = o2; k = s.sub(); s.k = k; g = np.einsum('qik,ekc->eqic', D5, Gb[k]); s.Fh, s.Fs, s.co = (2*s.F1-s.F0, (4*s.F1-s.F0)/3, 2*dt/3) if o2 else (s.F1, s.F1, dt); a = np.einsum('eqic,eqcd->eqid', g, s.Fh); s.gF = a
        b = np.concatenate([np.stack([a[..., 0], a[..., 1]], -1), np.stack([-a[..., 1], a[..., 0]], -1)], 2); W = s.G*s.Ar[:, None]*W5; K[k] += s.co*np.einsum('eq,eqik,eqjk->eij', W, b, b); o = np.zeros((len(K), 12)); o[k] = -np.einsum('eq,eqk,eqik->ei', W, s.dv(s.Fs), b)
        if s.field: s.fp = s.field(s.t+s.dt, np.einsum('qi,eic->eqc', rm.Q5, s.Z0)); o[k] += np.einsum('eq,qi,eqc->eci', s.Ar[:, None]*W5, N5, s.fp).reshape(-1, 12)
        return o
    def loads(s, X1, Z, A):                        # columns: what a unit of each drive (times s.ls) puts on the nodes
        k = s.sub(); w = A[k][:, None]*W5; x = np.einsum('qi,eic->eqc', rm.Q5, Z[k]); s.Ab = w.sum(); s.c1 = np.einsum('eq,eqc->c', w, x)/s.Ab; r = x-s.c1; s.Ib = np.einsum('eq,eqc->', w, r**2); o = np.zeros((2*s.M.N, 3)); I = s.M.I[k]; a = np.einsum('eq,qi->ei', w, N5); s.ls = s.S['rho']*1.5/s.dt*s.Ab
        np.add.at(o[:, 0], I[:, :6], a/s.Ab); np.add.at(o[:, 1], I[:, 6:], a/s.Ab); np.add.at(o[:, 2], I[:, :6], -np.einsum('eq,qi,eq->ei', w, N5, r[..., 1])/s.Ib); np.add.at(o[:, 2], I[:, 6:], np.einsum('eq,qi,eq->ei', w, N5, r[..., 0])/s.Ib); s.L = o; return o*s.ls
    def drive(s, C, t):                            # C[j, 0] = speed j (times ls) without a drive, C[j, 1+k] by a unit of drive k
        C = C/s.ls; V, f = np.array(s.told(t), float), np.array(s.force(t), float); z = np.isnan(V); lam = np.where(z, f, 0)/s.ls; w = ~z
        if w.any(): lam[w] = np.linalg.solve(C[np.ix_(w, np.r_[False, w])], V[w]-C[w, 0]-C[np.ix_(w, np.r_[False, z])]@lam[z])
        s.lam = lam*s.ls; s.Vm = C[:, 0]+C[:, 1:]@lam; return lam
    def after_soft(s, row, un, Gb, commit):
        super().after_soft(row, un, Gb, commit)
        if s.kind: row['W'] += s.G*s.Ar.sum(); row['Wo'] += s.G*s.Ar.sum()
        if not commit: s.gu = s.vert(un, s.M.bv[0])
        else: s.gu = None
        if commit: s.Y, s.Yo = ((4*s.Y-s.Yo)/3+2*s.dt/3*s.uv if s.o2 else s.Y+s.dt*s.uv), s.Y; row['late'] = float(abs(s.Y-s.M.X[s.M.bv[0]]).max())
        w = float(s.lam@s.Vm)*s.dt; A_ = s.Ar; row['work'] += w; row['false'] -= w; row['book'] -= w; D = s.lam.copy()
        if s.field: wq = A_[:, None]*W5; up = np.einsum('qi,eic->eqc', N5, un[s.k]); w2 = float(np.einsum('eq,eqc,eqc->', wq, s.fp, up))*s.dt; row['work'] += w2; row['false'] -= w2; row['book'] -= w2; D[:2] += np.einsum('eq,eqc->c', wq, s.fp)
        row['drive'] = D.tolist(); row['Vm'] = s.Vm.tolist(); row['c'] = s.c1.tolist()
def water_side(m, r):                              # after a step: nodal pull of the water's cells on the outline -> x, y, turn, shear; and the same from inside
    q = m.q_; M = m.M; nw = np.setdiff1d(np.arange(M.ns), m.sub()); U = np.concatenate([q['un'][..., 0], q['un'][..., 1]], 1); e = np.einsum('eij,ej->ei', q['K'], U)-np.einsum('evi,ev->ei', q['B'], q['pt'])-q['h']; res = np.zeros(2*M.N); np.add.at(res, M.I[nw], e[nw]); rb = np.zeros(2*M.N); np.add.at(rb, M.I[m.sub()], e[m.sub()]); XN = q['XN']-m.c1; N = M.N
    b = np.zeros(N, bool); b[np.unique(M.G[m.sub()])] = True; b[M.fix] = False; f = np.zeros(N, bool); f[np.unique(M.G[nw])] = True; g = b & f; T = np.zeros((4, 2*N)); T[0, :N] = 1; T[1, N:] = 1; T[2, :N], T[2, N:] = -XN[:, 1], XN[:, 0]; T[3, :N], T[3, N:] = XN[:, 1], XN[:, 0]; g2 = np.r_[g, g]
    r['P'] = (T[:, g2]@res[g2]).tolist(); r['Pb'] = (-(T@(rb-m.L@m.lam))).tolist(); y = M.X[M.bv[0]][:m.nr]; i = int(np.argmin(y[:, 1])); r['gap'] = float(y[i, 1]); r['gapx'] = float(y[i, 0]-m.c1[0]); return r
def disc_near(r, g): return scn.disc(r, 200, (-np.pi/2, .5, .004))
RELS = {'relsoft': {'h': [0.9891154451033788, 0.7977818784386704], 'c': [4.268154374156679, 3.123012907611403], 'th': 1.5377406018745177, 'F0': [[1.0, 0.24798338426764893], [0.056558559668830936, 1.0140255830359806]], 'G': 571.7533423264722, 'rho': 127.18244840472451}, 'relheavy': {'h': [0.9729591410080698, 0.6886111813606165], 'c': [3.9627219301833083, 3.107863293243553], 'th': 2.5405188605642692, 'F0': [[1.0, 0.1445300137174615], [-0.13096335788456406, 0.9810718640884591]], 'G': 907.7248916979349, 'rho': 271.25233868880053}, 'relstiff': {'h': [1.0498874778716243, 0.6675144849645643], 'c': [3.7794966051463446, 2.963978403728087], 'th': 2.0262198582542092, 'F0': [[1.0, -0.1408789377067154], [0.08025070322331267, 0.9886943661796828]], 'G': 2303.5028727408626, 'rho': 79.18090906020977}, 'relfirst': {'h': [0.9924826979582737, 0.7487746524179104], 'c': [3.8288561324552504, 2.9754856537646965], 'th': 1.0009717245614325, 'F0': [[1.0, -0.15474198102985842], [-0.09186031846397001, 1.0142146476571483]], 'G': 1000.0, 'rho': 100.0}}
def scene(k):
    g = lambda z, d: float(k.pop(z, d)); n = k.pop('scene'); G, rho = g('G', 1000), g('rho', 100); I0 = np.eye(2); nan = np.nan; zero = lambda t: [0, 0, 0]; room = scn.rect(8, 6)
    if n == 'release': return dict(rest=scn.box(2, 1.6), F0=[[1, .2], [0, 1]], c=[3.87, 3.06], told=lambda t: [nan]*3, force=zero, T=2., corners=True), G, rho
    if n in ('dense', 'hard'):                     # round 9's pushed block: push per area f0 sin^2(pi t/.6) (a + B X) until .6, X = place in the block's own rest axes
        G, rho, f0 = (1000., 100., 250.) if n == 'dense' else (1e4, 1e3, 2500.); Q = run.rot(.3); B = np.array([[0, .5], [.5, 0]]); fd = lambda t, X: f0*(np.sin(np.pi*t/.6)**2 if t < .6 else 0.)*(np.array([1., .3])+(X@Q)@B.T); return dict(rest=scn.box(2, 1.6)@Q.T, F0=I0, c=[3.87, 3.06], told=lambda t: [nan]*3, force=zero, T=1., corners=True, field=fd), G, rho
    if n == 'file':                                # a scene of a file in the sheet's soft format (R11JB)
        d = json.load(open(k.pop('file')))['scenes'][k.pop('name')]; b = d['rest']; c = d['middle']; D = d.get('drive', {}); w, h0 = g('footw', .25), g('footh', 0); foot = (w, h0) if h0 else None
        if b['kind'] == 'disc': rest = scn.disc(b['R'], 200, (-np.pi/2, .5, .004))
        if b['kind'] == 'outline': w_, h_ = np.array(b['outline']['wh'])/2; r_ = b['outline']['r']; an = (np.arange(16)+.5)/16*np.pi/2; rest = np.concatenate([np.array([x-sx*r_, y-sy*r_])+r_*np.stack([np.cos(an+q*np.pi/2), np.sin(an+q*np.pi/2)], 1) for q, (x, y, sx, sy) in enumerate([(w_, h_, 1, 1), (-w_, h_, -1, 1), (-w_, -h_, -1, -1), (w_, -h_, 1, -1)])])
        if 'push_per_area' in d: f0 = float(d['push_per_area'].split('*')[0]); Q = run.rot(d['turned']); B = np.array([[0, .5], [.5, 0]]); fd = lambda t, X: f0*(np.sin(np.pi*t/.6)**2 if t < .6 else 0.)*(np.array([1., .3])+(X@Q)@B.T); return dict(rest=scn.box(b['w'], b['h'])@Q.T, F0=I0, c=c, told=lambda t: [nan]*3, force=zero, T=d['T'], corners=True, field=fd), d['G'], d['density']
        if D['y'].startswith('given'): F = float(D['y'].split()[1].split('*')[0]); return dict(rest=rest, F0=I0, c=c, told=lambda t: [0, nan, 0], force=lambda t: [0, F*scn.ramp(t)[1], 0], T=d['T'], corners=False, foot=foot), d['G'], d['density']
        return dict(rest=rest if b['kind'] != 'box' else scn.box(b['w'], b['h']), F0=I0, c=c, told=lambda t: [scn.ramp(t)[1], 0, 0], force=zero, T=d['T'], corners=b['kind'] == 'box', foot=foot), d['G'], d['density']
    if n in RELS: z = RELS[n]; return dict(rest=scn.box(2*z['h'][0], 2*z['h'][1]), F0=run.rot(z['th'])@np.array(z['F0']), c=z['c'], told=lambda t: [nan]*3, force=zero, T=1., corners=True), z['G'], z['rho']
    if n == 'glide': return dict(rest=scn.box(2, 1.6), F0=I0, c=[3.65, 3.05], told=lambda t: [scn.ramp(t)[1], 0, 0], force=zero, T=1., corners=True), G, rho
    if n == 'glidisc': return dict(rest=scn.disc(.8, 240), F0=I0, c=[3.65, 3.05], told=lambda t: [scn.ramp(t)[1], 0, 0], force=zero, T=1., corners=False), G, rho
    gap = g('gap', .04); w, h0 = g('footw', .25), g('footh', 0); F = g('F', 150); foot = (w, h0) if h0 else None
    if n == 'slide': return dict(rest=disc_near(.8, gap), F0=I0, c=[3.65, .8+gap], told=lambda t: [scn.ramp(t)[1], 0, 0], force=zero, T=1., corners=False, foot=foot), G, rho
    if n == 'twist': return dict(rest=scn.disc(.8, 240), F0=I0, c=[4., 3.], told=lambda t: [0, 0, scn.ramp(t)[1]*3.], force=zero, T=1., corners=False, room=scn.disc(2.4, 480)+np.array([4., 3.])), G, rho
    if n == 'eddy': return dict(rest=scn.disc(.8, 120), F0=I0, c=[4.6, 3.6], told=lambda t: [nan]*3, force=zero, T=1., corners=False), G, rho
    if n == 'press': return dict(rest=disc_near(.8, gap), F0=I0, c=[4., .8+gap], told=lambda t: [0, nan, 0], force=lambda t: [0, -F*scn.ramp(t)[1], 0], T=1.25, corners=False, foot=foot), G, rho
def main(out, kw):
    k = dict(kw); S, G, rho = scene(k); room0 = scn.rect(8, 6); g = lambda z, d: float(k.pop(z, d)); dt, T, o, f, tw, mub, mu, again = g('dt', .0125), g('T', S.pop('T')), int(g('order', 2)), g('f', 1), int(g('twin', 0)), g('mub', 0), g('mu', 1), int(g('again', 1)); Drv.kind = int(g('law', 1)); geo = {z[2:]: float(k.pop(z)) for z in list(k) if z.startswith('g_')}; assert not k, k
    m = Drv(room=S.pop('room', room0), G=G, rho=rho, dt=dt, order=o, f=f, geo=geo, mub=mub, **S); m.S['mu'] = mu; k0 = dict(kw).get('scene'); m.set(scn.eddy) if k0 == 'eddy' else None; m.cn = np.array(m.shape_corners(), int); res = dict(args=kw, rows=[], W0=m.W(m.F1)-(0 if m.kind else G*m.Ar.sum())); t0 = time.time(); n = int(round(T/dt))
    for i in range(n):
        
        for z in range(again): m.step(commit=False, force_rebuild=bool(z == 0 and tw and i and i % tw == 0))      # same step again with the body's outline where the last try puts it
        r = m.step(force_rebuild=bool(again == 0 and tw and i and i % tw == 0)); water_side(m, r); X = m.M.X[m.M.bv[0]][:m.nr]; r['corners'] = X[m.cn].tolist(); r['area'] = float(.5*abs((X[:, 0]*np.roll(X[:, 1], -1)-X[:, 1]*np.roll(X[:, 0], -1)).sum())); r['nreb'] = m.nreb; r.pop('F', 0); r.pop('V', 0); r.pop('q', 0); res['rows'].append(r); res['rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20; bad = not np.isfinite(r['E']+r['W']+r['book'])
        if i < 4 or i % max(1, n//40) == 0 or i == n-1 or bad: print('%.4f drive %s P %s Pb-P %s Vm %s c %s gap %.5f E %.4f W %.4f diss %.3e num %.1e book %.1e own %.1e area %.6f det %.3f %.3f late %.1e ns %d its %d reb %d' % (r['t'], np.round(r['drive'], 4).tolist(), np.round(r['P'], 4).tolist(), ['%.1e' % z for z in np.subtract(r['Pb'], r['P'])], np.round(r['Vm'], 4).tolist(), np.round(r['c'], 5).tolist(), r['gap'], r['E'], r['W'], r['diss'], r['num'], r['book'], r['book']-r['num'], r['area'], *r['det'], r['late'], r['ns'], r['its'], m.nreb), '%.0fs' % (time.time()-t0), flush=True)
        if i % 20 == 0 or i == n-1 or bad: json.dump(res, open(out, 'w'))
        assert not bad, 'an energy is not a number'
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
