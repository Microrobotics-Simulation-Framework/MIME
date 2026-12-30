"""A short march in 3-D of any of the round's forms: the time rule, the way back and the carrying flow are rule.py's (the lean form's own lines); only the solve and the reading of a flow are swapped.
python mv3.py SCENE-DENSITY-b OUT.json form=lt3|lean o=PREFIX start=put|hold|state from=.45 n=1 key=value ...
start: put = the outside flow kept at `from` (PREFIX_full#####.npz) put through the form's functions (a solve in which no time passes); state = the state another run wrote (init=FILE)
lean=1: the lean form marches from rest to `from` and hands its flow over (ball in a box room). After every step OUT_state.npz is written (restart), and with nodes=1 OUT_march.npz: the form's flow on the outside code's nodes."""
import json, resource, sys, time, copy, os
import numpy as np, numba as nb
import link, lean, rule, run, scenes, travel, twin3, s3
from travel import hat
from concurrent.futures import ThreadPoolExecutor
WORK = int(os.environ.get('WORK', '4')); POOL = ThreadPoolExecutor(WORK)

class Stand(s3.Scene3):
    """one told rigid body without weight inside; loads: what the old flow asks, and the six unit pushes and turns"""
    def __init__(s, room, body, al, weight, source, name='step'):
        ball = hasattr(body, 'a'); b = dict(name='body', shape='ball' if ball else 'box', ratio='rigid', rho=0., c=body.c.tolist()); b.update(dict(R=body.a) if ball else dict(half=np.asarray(body.half).tolist(), Q=np.asarray(body.R).tolist()))
        super().__init__(dict(name=name, kind='march', room=(room.hi-room.lo).tolist(), al=float(al), bodies=[b], loads=[dict(name='old')]+[dict(name=k, parts=[]) for k in ('fx', 'fy', 'fz', 'tx', 'ty', 'tz')])); s.weight, s.source = float(weight), source; assert np.abs(room.lo).max() == 0
    def rho(s, lab): return np.array([0., s.weight])[lab]
    def force(s, j, x, lab):
        o = np.zeros((len(x), 3))
        if j == 0: k = np.flatnonzero(lab == -1); o[k] = s.weight*s.source(x[k])
        return o
    def resultant(s, j, i): return np.eye(6)[j-1] if j else np.zeros(6)

@nb.njit(parallel=True, cache=False)
def gather(G, bx, by, bz, F, C, still, out):
    """adds the curl of F x (splines x numbers C); still: grad F x grad(splines x C[:, 0])"""
    n = len(G)
    for th in nb.prange(16):
        S = np.zeros((3, 4))
        for p in range(n*th//16, n*(th+1)//16):
            f, fx, fy, fz = F[0, p], F[1, p], F[2, p], F[3, p]
            if f == 0. and fx == 0. and fy == 0. and fz == 0.: continue
            S[:] = 0
            for i in range(4):
                for j in range(4):
                    a = bx[p, i, 0]*by[p, j, 0]; ax = bx[p, i, 1]*by[p, j, 0]; ay = bx[p, i, 0]*by[p, j, 1]
                    for k in range(4):
                        q = G[p, 16*i+4*j+k]
                        if q < 0: continue
                        z0, z1 = bz[p, k, 0], bz[p, k, 1]; v0, v1, v2, v3 = a*z0, ax*z0, ay*z0, a*z1
                        for c in range(1 if still else 3): w = C[q, c]; S[c, 0] += w*v0; S[c, 1] += w*v1; S[c, 2] += w*v2; S[c, 3] += w*v3
            if still: out[p, 0] += fy*S[0, 3]-fz*S[0, 2]; out[p, 1] += fz*S[0, 1]-fx*S[0, 3]; out[p, 2] += fx*S[0, 2]-fy*S[0, 1]
            else:
                out[p, 0] += (fy*S[2, 0]+f*S[2, 2])-(fz*S[1, 0]+f*S[1, 3]); out[p, 1] += (fz*S[0, 0]+f*S[0, 3])-(fx*S[2, 0]+f*S[2, 1]); out[p, 2] += (fx*S[1, 0]+f*S[1, 1])-(fy*S[0, 0]+f*S[0, 2])

class LT3:
    """r8lt3's frozen form: functions, points, solver and settings its own (lt3.py = its form3.py, digits 13a505cd27a8)"""
    def __init__(s, S, cell, opt): import lt3; s.m = lt3; s.f = lt3.Form(S, cell, S.weight/S.al if S.source else 1., **opt)      # where no time passes (put) the weight is 1000 times a step's and the helper term with it, so its share stays the form's own
    def solve(s):
        f = s.m.build(s.f); np.save('V.npy', f.V)
        for k in range(4):                               # if the factor stops: ten times the helper, said aloud
            try: s.m.solve_form(f); break
            except Exception as x:
                if k == 3 or 'code -4' not in str(x): raise
                f.lift *= 10; f.V = np.load('V.npy'); print('  FACTOR STOPS: helper now %.0e' % f.lift, flush=True)
        os.remove('V.npy'); c = np.zeros((f.n, 7)); c[f.i] = f.d[:, None]*f.z; P = f.Pw; i = np.arange(1, 7); Mi = np.linalg.inv(P[np.ix_(i, i)]); s.B = (c[:, 1:]@Mi).reshape(-1, 3, 6); s.A = c[:, 0].reshape(-1, 3)-s.B@P[i, 0]; s.S6, s.push = Mi, Mi@P[i, 0]      # flow = A + B U; force of the body on the fluid = S6 U - push
        s.info = dict(n=int(f.nsolve), pts=int(f.pts), res=f.res, idle=f.idle, gib=f.gib, stored=int(f.stored), t=[round(v) for v in (f.t_points, f.t_pattern, f.t_build, f.t_factor)], vol=float(f.vol[0])); s.strip()
    def strip(s):
        f = s.f
        for k in 'V F FR KR RR ptr ind i d z v'.split(): f.__dict__.pop(k, None)
        f.S.source = None
    def flow(s, X, U):
        f = s.f; r, O, _ = f.factors(X, np.full(len(X), -1)); C = np.ascontiguousarray(s.A+s.B@U); out = np.zeros((len(X), 3)); b = f.b[0]; H, F = O[0]; coat = b.dist(X) < b.W
        ln = f.ln; i = [ln[a].at(X[:, a])-3 for a in range(3)]; n = [q.n for q in ln]; G = f.rm[(((i[0][:, None]+np.arange(4))[:, :, None, None]*n[1]+(i[1][:, None]+np.arange(4))[:, None, :, None])*n[2]+(i[2][:, None]+np.arange(4))[:, None, None]).reshape(len(X), 64)]; gather(G, *[ln[c](X[:, c])[1] for c in range(3)], r, C, False, out)
        if coat.any():
            k = np.flatnonzero(coat); Y = X[k]; u = np.zeros((len(k), 3))
            for I, (c, l, mp) in zip(b.ids(Y), b.lat):
                q = [l[a](Y[:, a])[1] for a in range(3)]
                for g, P in enumerate(F+([H] if b.gauge else [])): J = np.where(I >= 0, I+f.of[0]+g*b.np, -1); gather(J, *q, np.ascontiguousarray(P[:, k]), C, g == len(F), u)
            y = Y-b.c; V, w = U[:3], U[3:]; L = .5*np.cross(V, y)-.5*(y*y).sum(1)[:, None]*w; u += np.cross(H[1:4, k].T, L)+H[0, k, None]*(V+np.cross(w, y)); out[k] += u
        return out
FORMS = dict(lt3=LT3)
try:
    import jo3ad; FORMS['jo3'] = jo3ad.JO3
except ImportError: pass

class Space:
    """an answer at its place, in the shape rule.py asks for: body, look, pulled. x = the six speeds"""
    def __init__(s, room, body, ans, arg): s.room, s.body, s.ans = room, body, ans; s.lift = lean.Space(room, body, **arg); s.far, s.h = s.lift.far, s.lift.h; s.nf = 0
    def look(s, X, x): U = np.asarray(x)[-6:]; return np.concatenate(list(POOL.map(lambda q: s.ans.flow(q, U), np.array_split(X, max(WORK, len(X)//8000+1) if len(X) > 2000 else 1)))) if len(X) else np.zeros((0, 3))
    def velocity(s, X, x):
        i = s.body.inside(X) | ~np.all((X > s.room.lo) & (X < s.room.hi), 1); V = x[-6:]; o = V[:3]+np.cross(V[3:], X-s.body.c); o[~np.all((X > s.room.lo) & (X < s.room.hi), 1)] = 0; o[~i] = s.look(X[~i], x); return o
    def pulled(s, X, x, Y, body, V):                     # quick.Space.pulled, line by line: whole flow at M(x), carried by adj(grad M); the lift is the lean coat's
        if len(X) > 30000: return np.concatenate([s.pulled(q, x, Y, body, V) for q in np.array_split(X, len(X)//20000+1)])
        Q = s.body.R@body.R.T; U = np.concatenate([Q@V[:3], Q@V[3:]]); M, G = X.copy(), None; near = np.flatnonzero(body.dist(X)[0] < s.far)
        if len(near):
            S = copy.copy(s.lift); S.body = body; Z = X[near]; q = S.scal(Z, True)[:, 0, len(S.names()[0])]; H, H1 = q[:, 0], q[:, 1:4]/s.h; d = Z-(s.body.c+(Z-body.c)@Q.T); M[near] = Z-H[:, None]*d; J = np.eye(3)-H[:, None, None]*(np.eye(3)-Q)-d[:, :, None]*H1[:, None, :]; G = np.stack([np.cross(J[:, 1], J[:, 2]), np.cross(J[:, 2], J[:, 0]), np.cross(J[:, 0], J[:, 1])], 2)
        v = s.velocity(M, U)
        if G is not None: v[near] = np.einsum('nij,nj->ni', G, v[near])
        return v
    def save(s, f, V, t): a = s.ans; np.savez(f, A=a.A, B=a.B.astype('f4'), S6=a.S6, push=a.push, c=s.body.c, R=s.body.R, V=V, t=t, al=a.al, **{k: getattr(a.f, k) for k in ('num', 'nm', 'ng', 'N') if hasattr(a.f, k)})

class March(link.March):
    FORM, OPT, CELL, putting, only = 'lt3', {}, 1., False, False
    def stage(self, body, g, held, bits, V=None, F=None):
        if self.FORM == 'lean': return super().stage(body, g, held, bits, V, F)
        t0 = time.time(); self.looks = 0.
        def source(X):
            t = time.time(); u = 0.
            for a, mat, way in held: u = u+a*mat.holds['speed'](way(X))
            self.looks += time.time()-t; return u
        al = self.rho/(self.gput if self.putting else g); S = Stand(self.room, body, al, self.rho/g, source); ans = FORMS[self.FORM](S, self.CELL, self.OPT); ans.al = al; ans.solve(); V = np.asarray(V, float); new = Space(self.room, body, ans, self.arg)
        q = dict(V=V.tolist(), fluid=(ans.S6@V-ans.push).tolist(), S=ans.S6.tolist(), K=np.nan, loss=np.nan, mirror=np.nan, Kcarried=[np.nan], lost=np.nan, **ans.info, sec=round(time.time()-t0), looks=round(self.looks)); print('  solve g %.3g: force %s' % (g, np.round(q['fluid'], 3).tolist()), {k: q[k] for k in ('n', 'pts', 'res', 'gib', 't', 'sec', 'looks')}, 'mem %.2f GiB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
        if self.only: print('FIRST SOLVE ONLY: STEP share %.4f %.4f' % (q['fluid'][0], q['fluid'][5]), flush=True); json.dump(q, open('first.json', 'w'), default=float); sys.exit()
        return new, V.copy(), None, q

def main():
    a = dict(form='lt3', o='o', start='put', n='1', cell='1', init='', nodes='0', lean='0', run='.1', map='0', put2='0', only='0', **{'from': '.45'}); opt = {}; name, out = sys.argv[1:3]
    for z in sys.argv[3:]:
        k, v = z.split('=')
        if k in a: a[k] = v
        else: opt[k] = float(v)
    s = run.scene(name); ball = s['body']['kind'] == 'ball'; s['soft'], s['stop'], s['skew'] = True, 0., None; rho, dt, t, n = s['rho'], s['dt'], float(a['from']), int(a['n']); r = s['room']; room = lean.Room(r['lo'], r['hi']); e = .25; g = (1-e)*dt/2; comp = 5 if 'turn' in name else 0; nq = 3; tic = time.time(); stem = out.replace('.json', '')
    kw = dict(mu=1., rho=rho, extra=0., fields='ap', ntet=nq if ball else 2, n=nq, reach=1.5, off=(0., 0., 0.), gs=2, tensor=2, inward=True, rise=4, ends=True, nang=60, layers=lean.lengths(1., rho/g, 1., 4., lean.least(run.solid(s, 0.), 1.)), sub=1, workers=4)
    say = lambda *q: print(*q, round(time.time()-tic), 's mem %.2f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True); res = dict(args=a, opt=opt, scene=name, rows=[]); told = lambda t0: (lambda u: (run.solid(s, t0+u), run.rate(s, t0+u))); f = lambda t: '%s_full%05d.npz' % (a['o'], round(1e5*t+1e-6)); kept = os.path.exists(f(t))
    def make(form): m = March(room, run.solid(s, t), 1., e=e, follow='pull', order=4, **kw); m.FORM, m.OPT, m.CELL, m.gput = form, opt, float(a['cell']), g; m.last = np.nan; return m
    def note(q, m, tag):
        nonlocal t
        F = [np.array(q[j]['fluid']) for j in ('first', 'last')]; w = (1-e)*F[0]+e*F[1]; t = t+dt_; res['rows'].append(dict(tag=tag, t=t, first=F[0].tolist(), last=F[1].tolist(), force=w.tolist(), part=float(w[comp]), info=[{k: q[j].get(k) for k in ('n', 'pts', 'res', 'gib', 't', 'sec', 'looks', 'idle')} for j in ('first', 'last')])); say('%s STEP to %.4f: first %.3f last %.3f step force %.3f' % (tag, t, F[0][comp], F[1][comp], w[comp]), 'whole', np.round(w, 2).tolist()); json.dump(res, open(out, 'w'), default=float)
    dt_ = dt; m = make(a['form'])
    if a['lean'] != '0':                                 # the lean form from rest, soft start, then both go on from its flow
        t = 0.; l = make('lean'); rule.March.rest(l, run.solid(s, 0.), 0*run.rate(s, 0.)); dt_ = float(a['run'])
        while t < float(a['from'])-1e-9: note(l.go(dt_, told(t)), l, 'lean run-up')
        dt_ = dt; t0 = t; m.space, m.x, m.y, m.old = l.space, l.x, l.y, None; l0 = (l.space, l.x)
        for i in range(n): note(l.go(dt, told(t)), l, 'lean')
        t = t0
        if a['start'] == 'put' and a['put2'] == '1':     # the lean flow put through the form's own functions first
            b = run.solid(s, t); V = run.rate(s, t); mat = link.March.fluid(m, l0[0], l0[1]); m.putting = True; new, x, Y, q = m.stage(b, g/1000, [(1., mat, lambda X: X)], travel.Bits.rigid(V), V); m.putting = False; m.space, m.x, m.y, m.old = new, x, Y, None; say('put through at', t)
    elif a['start'] == 'state':
        z = np.load(a['init']); b = run.solid(s, t); assert abs(float(z['t'])-t) < 1e-9 and np.abs(z['c']-b.c).max() < 1e-12; ans = FORMS[a['form']](Stand(room, b, float(z['al']), 1., None), m.CELL, opt); ans.strip(); [setattr(ans.f, k, z[k] if k == 'num' else int(z[k])) for k in ('num', 'nm', 'ng', 'N') if k in z]; ans.A, ans.B, ans.S6, ans.push, ans.al = z['A'], z['B'].astype(float), z['S6'], z['push'], float(z['al']); m.space, m.x, m.y, m.old = Space(room, b, ans, m.arg), np.r_[z['V']], None, None
    elif a['start'] == 'put':
        R0 = twin3.Ref(f(t)); b = run.solid(s, t); V = run.rate(s, t); assert np.abs(b.c-R0.c).max() < 1e-9; K0 = link.Kept(R0, b, lambda b: b.R); mat = link.March.fluid(m, K0, V); m.putting = True; new, x, Y, q = m.stage(b, 1e-7 if a['form'] == 'lean' else g/1000, [(1., mat, lambda X: X)], travel.Bits.rigid(V), V); m.putting = False; m.space, m.x, m.y, m.last, m.old = new, x, Y, np.nan, None; say('put through at', t)
    if a['form'] != 'lean' and a['lean'] == '0': m.space.save(stem+'_state0.npz', m.x[-6:], t)
    def after(tag):
        if a['map'] == '1' and os.path.exists(f(t)): z = twin3.mapped(m.space, m.x, twin3.Ref(f(t)), room, np.array(s['body']['half']), run.rate(s, t), rho, 1., 1.)[0]; res[tag] = {k: z[k] for k in ('miss_share_K', 'K_outside', 'K_fit_seen', 'map')}; say(tag, 'off the outside flow by %.3f of motion energy %.2f (own %.2f)' % (z['miss_share_K'], z['K_outside'], z['K_fit_seen'])); json.dump(res, open(out, 'w'), default=float)
    after('map0'); m.only = a['only'] == '1'      # only=1: the first of the step's two solves (three quarters of its force)
    for i in range(n):
        note(m.go(dt, told(t)), m, a['form'])
        if a['form'] != 'lean': m.space.save(stem+'_state%d.npz' % (i+1), m.x[-6:], t)
        after('map%d' % (i+1))
if __name__ == '__main__': main()
