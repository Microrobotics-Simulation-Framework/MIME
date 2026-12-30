"""Best fit of the form's functions to an outside flow, in the form's own energy: ONE plain solve of weight density / g at the pose of the
later kept flow, held against the earlier kept flow read where the matter came from (way back along the outside flow itself).
python twin3.py SCENE-DENSITY-b OUT.json a=EARLIER_full.npz b=LATER_full.npz [c=OTHER_GRID_LATER_full.npz] key=value ...
keys: h, skew (own axes turned), near=1 (nearest-point distance), ladder, reach, n, off, gl (the step share that sets the layer lengths), sub, workers
Out: force of the fit against the outside force; the miss e = fit - outside flow, as sums of |e|^2 by way from the wall, way to the nearest
edge line, edge, side and corner; maps over the six faces. With c: the same sums for the two outside grids against each other (floor)."""
import json, sys, time, resource
import numpy as np
from scipy.interpolate import RegularGridInterpolator as RG
import run, rule, travel, scenes, lean


class Ref:
    """outside flow at one time on staggered nodes in body axes; nodes inside the body carry its motion, those next to a wall the mirror value"""
    def __init__(s, f):
        z = np.load(f); X = [z['X%d' % i] for i in range(3)]; C = [(x[1:]+x[:-1])/2 for x in X]; H = z['half']
        s.c, s.Q, s.V, s.w, s.t, s.G, s.half, s.room = z['c'], z['Q'], z['V'], z['w'], float(z['t']), z['G'], H, z['room']; s.I = []
        for i in range(3):
            P = [X[j] if i == j else C[j] for j in range(3)]; u = z['u%d' % i].astype(float); G = np.meshgrid(*P, indexing='ij', sparse=True)
            U = s.V[i]+s.w[(i+1) % 3]*G[(i+2) % 3]-s.w[(i+2) % 3]*G[(i+1) % 3]+0*u
            ins = [np.abs(G[j]) < H[j]-1e-9 for j in range(3)]; on = np.abs(np.abs(G[i])-H[i]) < 1e-9
            deep = ins[0] & ins[1] & ins[2]; body = deep | (on & ins[(i+1) % 3] & ins[(i+2) % 3]); u[body] = U[body]
            acc = np.zeros_like(u); cnt = np.zeros_like(u)
            for j in range(3):
                if j == i: continue
                for sg in (1, -1):
                    sl_b = [slice(None)]*3; sl_f = [slice(None)]*3; sl_b[j] = slice(None, -1) if sg > 0 else slice(1, None); sl_f[j] = slice(1, None) if sg > 0 else slice(None, -1); sl_b, sl_f = tuple(sl_b), tuple(sl_f)
                    m = deep[sl_b] & ~body[sl_f]; acc[sl_b][m] += (U[sl_b]+U[sl_f]-u[sl_f])[m]; cnt[sl_b][m] += 1
            g = cnt > 0; u[g] = acc[g]/cnt[g]; s.I.append(RG(P, u, bounds_error=False, fill_value=0.))
    def at(s, X, c, R):
        """speed seen from the room at X, the kept flow standing in the body at the pose (c, R)"""
        y = (X-c)@R; u = np.zeros_like(X)
        for i in range(3): u += s.I[i](y)[:, None]*R[:, i]
        return u


def grown(a, b, d0=.003, r=1.3, top=.2):
    """cuts from a to b, cells growing from d0 at a"""
    x = [0.]; d = d0
    while x[-1] < abs(b-a): x.append(x[-1]+d); d = min(d*r, top)
    x = np.array(x)*abs(b-a)/x[-1]; return a+np.sign(b-a)*x


def axis(H, lo, hi):
    ins = np.unique(np.round(np.r_[-grown(H, 0.), grown(H, 0.)], 12)); out = np.unique(np.r_[grown(-H, lo), ins, grown(H, hi)]); return out


def sums(y, w, e2, k2, H, V6):
    """tables of w |e|^2 (and of volume and of the outside flow's own w |u - body|^2)"""
    e = np.abs(y)-H; pos = np.maximum(e, 0); r = np.sqrt((pos**2).sum(1)); nout = (e > 0).sum(1)
    de = np.stack([np.sqrt(e[:, (l+1) % 3]**2+e[:, (l+2) % 3]**2+pos[:, l]**2) for l in range(3)], 1); l = de.argmin(1); dedge = de.min(1); dcor = np.sqrt((e**2).sum(1))
    RB = [0, .01, .03, .1, .3, 1., 1e9]; EB = [0, .1, .25, .5, 1e9]; ir = np.digitize(r, RB)-1; ie = np.digitize(dedge, EB)-1; o = {}
    for nm, q in (('miss', w*e2), ('vol', w), ('flow', w*k2)):
        T = np.zeros((6, 4)); np.add.at(T, (ir, ie), q); o[nm+'_wall_by_edge'] = T.tolist(); o[nm+'_corner'] = [float(q[(dcor < .25) & (r < x)].sum()) for x in (.1, .3)]; o[nm] = float(q.sum())
    sj, sk = y[np.arange(len(y)), (l+1) % 3] > 0, y[np.arange(len(y)), (l+2) % 3] > 0; eid = l*4+sj*2+sk                 # edge: along axis l, at the signs of the two other axes
    ej, ek = e[np.arange(len(y)), (l+1) % 3], e[np.arange(len(y)), (l+2) % 3]; side = np.where((ej > 0) & (ek > 0), 2, np.where(ej > 0, 0, 1))    # 0: over the face across axis l+1; 1: over the face across l+2; 2: beyond both
    for nm, m in (('near', (r < .1) & (dedge < .1)), ('wide', (r < .3) & (dedge < .25))):
        for q_, nn in ((w*e2, 'miss'), (w, 'vol')):
            T = np.zeros((12, 3)); np.add.at(T, (eid[m], side[m]), q_[m]); o[nn+'_edges_'+nm] = T.tolist()
    F = np.zeros((6, 2, 20, 20)); k = e.argmax(1); one = (nout == 1) & (r < .3)                                            # maps over the faces: face 2 k + (sign > 0), wall way under .1 and .1 to .3
    for kk in range(3):
        a_, b_ = (kk+1) % 3, (kk+2) % 3; m = one & (k == kk); f = 2*kk+(y[m, kk] > 0); ia = np.clip(((y[m, a_]/H[a_]+1)*10).astype(int), 0, 19); ib = np.clip(((y[m, b_]/H[b_]+1)*10).astype(int), 0, 19)
        np.add.at(F, (f, (r[m] >= .1).astype(int), ia, ib), (w*e2)[m])
    o['faces'] = F.tolist(); return o


def mapped(new, x, R1, room, H, V1, rho, al, P):
    """the flow of the numbers x against the kept outside flow R1: sums of the miss, and the points for a floor"""
    inroom = lambda Y: np.all((Y >= room.lo) & (Y <= room.hi), 1); res = {}
    Q = R1.Q; cor = np.array([[i_, j_, k_] for i_ in (0, 1) for j_ in (0, 1) for k_ in (0, 1)])*(room.hi-room.lo)+room.lo; pr = (cor-R1.c)@Q
    ax = [axis(H[i_], pr[:, i_].min(), pr[:, i_].max()) for i_ in range(3)]; C = [(x_[1:]+x_[:-1])/2 for x_ in ax]; D = [np.diff(x_) for x_ in ax]
    y = np.stack(np.meshgrid(*C, indexing='ij'), -1).reshape(-1, 3); w = (D[0][:, None, None]*D[1][None, :, None]*D[2][None, None]).ravel(); X = y@Q.T+R1.c; ok = inroom(X) & ~(np.abs(y) < H).all(1); y, w, X = y[ok], w[ok], X[ok]
    uo = R1.at(X, R1.c, Q); uf = new.look(X, x); e2 = ((uf-uo)**2).sum(1); ub = V1[:3]+np.cross(V1[3:], X-R1.c); k2 = ((uo-ub)**2).sum(1)
    res['map'] = sums(y, w, e2, k2, H, V1); res['K_outside'] = .5*rho*float((w*(uo**2).sum(1)).sum()); res['K_fit_seen'] = .5*rho*float((w*(uf**2).sum(1)).sum()); res['miss_over_power'] = al*res['map']['miss']/P; res['miss_share_K'] = .5*rho*res['map']['miss']/res['K_outside']
    return res, (X, y, w, uo, k2)


def main():
    a = dict(g='', gl='.01875', h='1', skew='0', near='0', n='3', ladder='4', reach='1.5', off='0,0,0', workers='4', sub='1', ntet='0', rise='4', nang='60', a='', b='', c='', exact='0', own='0')
    name, out = sys.argv[1:3]
    for z in sys.argv[3:]: k, v = z.split('='); assert k in a, k; a[k] = v
    if a['exact'] == '1':
        import quick; quick.EXACT = True
    if float(a['own']):                                                                                                    # functions that belong to one face, cells own x h along it
        import quick, wide; wide.attach(quick.March); wide.use(a['own'], True)
    t0 = time.time(); R0, R1 = Ref(a['a']), Ref(a['b']); g = R1.t-R0.t; assert not a['g'] or abs(g-float(a['g'])) < 1e-9; print('kept flows at', R0.t, R1.t, 'g', g, round(time.time()-t0), 's', flush=True)
    s = run.scene(name); s['soft'], s['stop'] = True, 0.; h, rho, n = float(a['h']), s['rho'], int(a['n']); r = s['room']; room = lean.Room(r['lo'], r['hi'])
    s['skew'] = None if a['skew'] == '0' else run.apart(s['body']['half']) if a['skew'] == 'least' else scenes.rot((0, 0, 1), float(a['skew']))
    b0, b1 = run.solid(s, R0.t), run.solid(s, R1.t); V1 = run.rate(s, R1.t)
    Rb = lambda b: b.R if s['skew'] is None else b.R@s['skew'].T                                                          # the sides' axes
    assert np.abs(b1.c-R1.c).max() < 1e-9 and np.abs(Rb(b1)-R1.Q).max() < 1e-9 and np.abs(b0.c-R0.c).max() < 1e-9, (b1.c, R1.c, Rb(b1), R1.Q)
    kw = dict(mu=1., rho=rho, extra=0., fields='ap', ntet=int(a['ntet']) or max(2, n-2), n=n, reach=float(a['reach']), off=tuple(float(v) for v in a['off'].split(',')), gs=2, tensor=2, inward=True, rise=int(a['rise']), ends=True, nang=int(a['nang']),
              layers=lean.lengths(1., rho/float(a['gl']), h, float(a['ladder']), lean.least(b0, h)), sub=int(a['sub']), workers=int(a['workers']), near=a['near'] == '1')
    m = rule.March(room, b0, h, e=.25, follow='pull', order=4, **kw); q = rule.March.rest(m, b0, run.rate(s, R0.t)); print('rest', {k: v for k, v in m.info.items()}, round(time.time()-t0), 's', flush=True)
    path = travel.Told(b0, b1, g); inroom = lambda Y: np.all((Y >= room.lo) & (Y <= room.hi), 1)
    def flow(X, tau):
        b, V = path.at(tau); R = Rb(b); f = tau/g; u = (1-f)*R0.at(X, b.c, R)+f*R1.at(X, b.c, R); i = b.inside(X); u[i] = V[:3]+np.cross(V[3:], X[i]-b.c); u[~i & ~inroom(X)] = 0.; return u
    V0 = np.r_[R0.Q@R0.V, R0.Q@R0.w]
    def speed(Y):
        u = R0.at(Y, R0.c, R0.Q); i = b0.inside(Y); u[i] = V0[:3]+np.cross(V0[3:], Y[i]-b0.c); u[~i & ~inroom(Y)] = 0.; return u
    mat = travel.Material(lambda Y: ~b0.inside(Y) & inroom(Y), dict(speed=speed)); way = lambda X: travel.back(X, flow, g, int(a['sub']), 4)
    new, x, Y_, st = m.stage(b1, g, [(1., mat, way)], travel.Bits.rigid(V1), V1)
    F = np.array(st['fluid']); G = R1.G; i = 5 if 'turn' in name else 0; P = float(G@V1)
    res = dict(args=a, scene=name, t=R1.t, g=g, rho=rho, force=F.tolist(), outside=G.tolist(), miss_force=float(F[i]/G[i]-1), power=P, unknowns=st['unknowns'], points=st['points'], K=st['K'], loss=st['loss'], lost=st['lost'], layers=list(kw['layers']), sec=time.time()-t0)
    print('fit: force', np.round(F, 3), 'outside', np.round(G, 3), 'miss %+.2f %%' % (100*res['miss_force']), 'unknowns', st['unknowns'], 'points', st['points'], round(time.time()-t0), 's mem %.1f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6), flush=True)
    H = np.array(s['body']['half']); al = rho/g; r_, (X, y, w, uo, k2) = mapped(new, x, R1, room, H, V1, rho, al, P); res.update(r_)
    print('map: points', len(X), 'K outside %.1f, fit %.1f (own sum %.1f) | density/g |e|^2 over power %.4f | share of motion energy %.5f' % (res['K_outside'], res['K_fit_seen'], st['K'], res['miss_over_power'], res['miss_share_K']), round(time.time()-t0), 's', flush=True)
    if a['c']:
        R2 = Ref(a['c']); u2 = R2.at(X, R2.c, R2.Q); res['floor'] = sums(y, w, ((u2-uo)**2).sum(1), k2, H, V1); res['floor_over_power'] = al*res['floor']['miss']/P; res['floor_force'] = float(R2.G[i]/G[i]-1); print('floor: other grid, over power %.5f, force %+.2f %%' % (res['floor_over_power'], 100*res['floor_force']), flush=True)
    T = np.array(res['map']['miss_wall_by_edge']); print('by wall way (rows 0 .01 .03 .1 .3 1) x way to edge (0 .1 .25 .5), share of the miss:\n', np.round(T/T.sum(), 3), flush=True)
    json.dump(res, open(out, 'w'), default=float)


if __name__ == '__main__':
    main()
