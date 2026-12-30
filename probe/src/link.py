"""What the flow that the form's functions miss costs in force. Outside flow kept at two times (o=PREFIX: PREFIX_full#####.npz); the form is started from it and marched by the frozen rule.
python link.py SCENE-DENSITY-b OUT.json o=PREFIX t0=.45 key=value ...
do: list of  march  (from from=TIME, the outside flow put through the functions there, by whole steps to t0; then its flow is written for the outside code)
             put    (outside flow at t0 put through the functions: nearest flow in motion energy, no time passes)
             true   (outside flow at t0 as it is, held by the first step)
each then goes on by n steps. Written for the outside code (init=): OUT_march.npz, OUT_put.npz (the form's flow on its nodes), and mixes OUT_march_PART.npz = the form's flow + cut x (outside flow - form's flow), PART: back, lead, near.
other keys as twin3.py (h, skew, own, workers)"""
import json, resource, sys, time
import numpy as np
import lean, rule, run, scenes, travel, twin3


class Kept:
    """the outside flow at one time in the place of the form's own old flow: asked for at any later pose, it rides with the solid as the form's does"""
    def __init__(s, ref, body, box):
        s.ref, s.body, s.box = ref, body, box
    def scal(s, *a): return None
    def pulled(s, X, x, Y, body, V): return s.ref.at(X, body.c, s.box(body))


class March(rule.March):
    def fluid(self, old, x):
        if not isinstance(old, Kept): return super().fluid(old, x)
        b, room, R0 = old.body, self.room, old.ref; V = x[-6:]; inroom = (lambda Y: room.ball.inside(Y)) if room.round else (lambda Y: np.all((Y >= room.lo) & (Y <= room.hi), 1))
        def speed(Y):
            u = R0.at(Y, R0.c, R0.Q); i = b.inside(Y); u[i] = V[:3]+np.cross(V[3:], Y[i]-b.c); u[~i & ~inroom(Y)] = 0.; return u
        return travel.Material(lambda Y: ~b.inside(Y) & inroom(Y), dict(speed=speed))


    def stage(self, body, g, held, bits, V=None, F=None):
        new, x, Y, q = super().stage(body, g, held, bits, V, F); tap = getattr(self, 'tap', None)
        if tap:                                              # this solve on the nodes of a fine grid: old flow it held against, its flow, its answer to the push alone
            f, grid, box = tap.pop(0); z = np.load(grid); X_ = [z['X%d' % i] for i in range(3)]; C = [(v[1:]+v[:-1])/2 for v in X_]; Q = box(body); V = np.asarray(V, float); o = {}; H = np.asarray(body.half); xw = np.concatenate([Y@V, V]); room = self.room
            for i in range(3):
                P = [X_[j] if i == j else C[j] for j in range(3)]; sh = tuple(len(v) for v in P); y = np.stack(np.meshgrid(*P, indexing='ij'), -1).reshape(-1, 3); X = y@Q.T+body.c; inn = (np.abs(y) <= H+1e-9).all(1); ok = ~inn & np.all((X > room.lo) & (X < room.hi), 1); rig = (V[:3]+np.cross(V[3:], X-body.c))@Q[:, i]
                for k, fn in (('old', lambda Z: self.source(Z)[0]), ('uh', lambda Z: new.look(Z, x)), ('wh', lambda Z: new.look(Z, xw))):
                    u = np.zeros(len(y)); u[inn] = rig[inn]; u[ok] = np.concatenate([fn(Z)@Q[:, i] for Z in np.array_split(X[ok], ok.sum()//200000+1)]); o['%s%d' % (k, i)] = u.reshape(sh)
            np.savez(f, **o, t=self.whens.pop(0), g=g, c=body.c, V=V, F=np.array(q['fluid']), S=float(V@np.array(q['S'])@V)); print('solve written', f, flush=True)
        return new, x, Y, q


def smooth(t): t = np.clip(t, 0, 1); return t*t*(3-2*t)


def cuts(y, H, turning):
    """shares of each part at places y (body axes): 1 in it, falling to 0 over .05"""
    e = np.abs(y)-H; pos = np.maximum(e, 0); r = np.sqrt((pos**2).sum(1)); near = smooth((.35-r)/.05)
    if turning:                                              # the 4 edges along the axis: within .25 of them (lead: over the walls that draw back, downstream; back: over the walls that push ahead)
        q = np.sqrt(e[:, 0]**2+e[:, 1]**2); ed = smooth((.3-q)/.05)*near; s = y[:, 0]*y[:, 1]*(np.where(e[:, 0] > e[:, 1], -1, 1))    # over a face across x: speed of that wall along x is -y w; it goes outward where x y < 0
        a = smooth(s/.1+.5); return dict(near=near, lead=ed*(1-a), back=ed*a)
    b = smooth((-1+.0-y[:, 0])/.02+1)*near*(y[:, 0] < -H[0]+1e-9); f = smooth(y[:, 0]/.1+.5)*near          # behind the back face; the front half (front face and the sides behind the leading edges)
    return dict(near=near, back=b, lead=f)


def main():
    a = dict(o='', t0='.45', do='put,true', n='1', **{'from': '.2'}, h='1', skew='0', own='0', workers='4', parts='1', ntet='0', grid='')
    name, out = sys.argv[1:3]
    for z in sys.argv[3:]: k, v = z.split('='); assert k in a, k; a[k] = v
    if float(a['own']):
        import quick, wide; wide.attach(quick.March); wide.use(a['own'], True)
    tic = time.time(); s = run.scene(name); isb = s['body']['kind'] == 'ball'; s['soft'], s['stop'] = True, 0.; h, rho, dt, t0, n = float(a['h']), s['rho'], s['dt'], float(a['t0']), 3; r = s['room']; turning = 'turn' in name
    f = lambda t: '%s_full%05d.npz' % (a['o'], round(1e5*t+1e-6)); mk = (lambda t: twin3.RefBall(f(t), r['cen'])) if isb else (lambda t: twin3.Ref(f(t)))
    room = lean.Room(r['lo'], r['hi']) if r['kind'] == 'box' else lean.RoundRoom(r['cen'], r['rad']); s['skew'] = None if a['skew'] == '0' else run.apart(s['body']['half']) if a['skew'] == 'least' else scenes.rot((0, 0, 1), float(a['skew']))
    box = lambda b: np.eye(3) if isb else b.R if s['skew'] is None else b.R@s['skew'].T; e = .25; g = (1-e)*dt/2; comp = 5 if turning else 2 if isb else 0
    kw = dict(mu=1., rho=rho, extra=0., fields='ap', ntet=int(a['ntet']) or (n if isb else max(2, n-2)), n=n, reach=1.5, off=(0., 0., 0.), gs=2, tensor=2, inward=True, rise=4, ends=True, nang=60, layers=lean.lengths(1., rho/g, h, 4., lean.least(run.solid(s, 0.), h)), sub=1, workers=int(a['workers']))
    res = dict(args=a, scene=name, rows=[]); say = lambda *q: print(*q, round(time.time()-tic), 's mem %.1f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6), flush=True)

    def begin(t):
        b = run.solid(s, t); m = March(room, b, h, e=e, follow='pull', order=4, **kw); rule.March.rest(m, b, run.rate(s, t)); return m, b

    def put(m, b, t):
        """the kept flow of time t put through the functions: a solve in which no time passes"""
        R0 = mk(t); V = run.rate(s, t); assert np.abs(b.c-R0.c).max() < 1e-9; K0 = Kept(R0, b, box); mat = March.fluid(m, K0, V)
        new, x, Y, q = m.stage(b, 1e-7, [(1., mat, lambda X: X)], travel.Bits.rigid(V), V); m.space, m.x, m.y, m.last, m.old = new, x, Y, 2*q['K']/rho, None
        say('put through at', t, 'motion energy before %.3f after %.3f lost %.4f' % (q['Kcarried'][0], q['K'], q['lost'])); res.setdefault('put', []).append(dict(t=t, before=q['Kcarried'][0], after=q['K'], lost=q['lost']))

    def hold(m, b, t):
        """the kept flow of time t as it is"""
        R0 = mk(t); V = run.rate(s, t); m.space, m.x, m.y, m.old = Kept(R0, b, box), np.concatenate([np.zeros(m.space.nf), V]), None, None

    def go(m, t, k, tag):
        for i in range(k):
            if a['grid'] and i == 0 and tag in ('put', 'true', 'march'): m.tap = [('%s_solve_%s_%s.npz' % (out.replace('.json', ''), tag, j), a['grid'], box) for j in ('first', 'last')]; m.whens = [t+g, t+dt]
            q = m.go(dt, (lambda u, t=t: (run.solid(s, t+u), run.rate(s, t+u)))); F = [np.array(q[j]['fluid']) for j in ('first', 'last')]; w = (1-e)*F[0]+e*F[1]; t = t+dt
            res['rows'].append(dict(tag=tag, step=i+1, t=t, first=F[0].tolist(), last=F[1].tolist(), force=w.tolist(), part=float(w[comp]), K=q['last']['K'], loss=q['last']['loss'])); say('%s step %d to %.3f: first %.2f last %.2f step force %.3f' % (tag, i+1, t, F[0][comp], F[1][comp], w[comp])); json.dump(res, open(out, 'w'), default=float)
        return t

    def write(m, t, tag):
        """the form's flow on the outside code's nodes, and the mixes"""
        z = dict(np.load(f(t))); S, x = m.space, m.x; b = S.body; V = run.rate(s, t); stem = out.replace('.json', '')
        if isb:
            R0 = mk(t); nn, mm = R0.n, R0.m; B, th = np.arange(2*mm+1)/(2*mm), np.arange(2*nn+1)*np.pi/(2*nn); sn, cs = np.sin(th), -np.cos(th); L = -R0.z*cs+np.sqrt(R0.R**2-R0.z**2*sn**2); D = L-1; be = np.log1p(D/R0.d0); rr = 1+D*np.expm1(be*B[:, None])/np.expm1(be); y = np.stack([(rr*sn).ravel(), (rr*cs).ravel()], 1)
            u = np.zeros((len(y), 2)); ok = (np.hypot(y[:, 0], y[:, 1]) > 1+1e-9) & (np.tile(np.arange(2*nn+1), 2*mm+1)*0+np.repeat(np.arange(2*mm+1), 2*nn+1) < 2*mm)
            for p in (np.arange(8)+.5)*np.pi/4:
                X = np.stack([y[:, 0]*np.cos(p), y[:, 0]*np.sin(p), y[:, 1]], 1)+b.c; v = S.look(X[ok], x); u[ok] += np.stack([v[:, 0]*np.cos(p)+v[:, 1]*np.sin(p), v[:, 2]], 1)/8
            i = np.hypot(y[:, 0], y[:, 1]) <= 1+1e-9; u[i] = [0., V[2]]; u[y[:, 0] < 1e-12, 0] = 0.; old = z['u'].astype(float); near = smooth((.35-(np.hypot(y[:, 0], y[:, 1])-1))/.05)[:, None]
            np.savez(stem+'_%s.npz' % tag, **{**z, 'u': u}); np.savez(stem+'_%s_near.npz' % tag, **{**z, 'u': u+near*(old-u)}); return say('written', tag)
        XX = [z['X%d' % i] for i in range(3)]; C = [(q[1:]+q[:-1])/2 for q in XX]; H = z['half']; Q, c = z['Q'], z['c']; made = {}; Vb, wb = Q.T@V[:3], Q.T@V[3:]
        for i in range(3):
            P = [XX[j] if i == j else C[j] for j in range(3)]; y = np.stack(np.meshgrid(*P, indexing='ij'), -1).reshape(-1, 3); X = y@Q.T+c; inn = (np.abs(y) <= H+1e-9).all(1); rm = np.all((X > room.lo) & (X < room.hi), 1); ok = ~inn & rm; u = np.zeros(len(y)); u[inn] = Vb[i]+wb[(i+1) % 3]*y[inn, (i+2) % 3]-wb[(i+2) % 3]*y[inn, (i+1) % 3]
            u[ok] = S.look(X[ok], x)@Q[:, i]; was = z['u%d' % i].astype(float).ravel(); made.setdefault('', {})['u%d' % i] = u.reshape(z['u%d' % i].shape)
            if a['parts'] == '1':
                for k, v in cuts(y, H, turning).items(): w = u+np.where(ok, v*(was-u), 0.); made.setdefault('_'+k, {})['u%d' % i] = w.reshape(z['u%d' % i].shape)
        for k, v in made.items(): np.savez(stem+'_%s%s.npz' % (tag, k), **{**z, **v})
        say('written', tag, list(made))
    for what in a['do'].split(','):
        if what == 'march':
            t = float(a['from']); m, b = begin(t); put(m, b, t); t = go(m, t, int(round((t0-t)/dt)), 'march to'); write(m, t, 'march')
            z = twin3.mapped(m.space, m.x, mk(t), room, s['body']['rad'] if isb else np.array(s['body']['half']), run.rate(s, t), rho, 1., 1.)[0]; res['march_miss_share'] = z['miss_share_K']; res['march_map'] = z['map']; say('march at t0: off the outside flow by %.1f e-4 of the motion energy' % (1e4*z['miss_share_K']))
        else:
            m, b = begin(t0); put(m, b, t0) if what == 'put' else hold(m, b, t0)
            if what == 'put':
                write(m, t0, 'put'); z = twin3.mapped(m.space, m.x, mk(t0), room, s['body']['rad'] if isb else np.array(s['body']['half']), run.rate(s, t0), rho, 1., 1.)[0]; res['put_miss_share'] = z['miss_share_K']; res['put_map'] = z['map']; say('put through at t0: off the outside flow by %.1f e-4 of the motion energy' % (1e4*z['miss_share_K']))
        go(m, t0, int(a['n']), what)
    json.dump(res, open(out, 'w'), default=float)


if __name__ == '__main__':
    main()
