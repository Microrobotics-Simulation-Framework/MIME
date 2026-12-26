"""The loop under test on the cases of cs.py: a step whole and as two halves, taken when places and rates (as lengths, wave by wave) agree within acc x size x h / h0 and the symmetric part of the whole derivative factors at all three answers.
python lo.py OUT cases=V0,B1 guard=wave,half,none acc=1e-2,1e-3 budget=60000 fixed=-1"""
import sys, json, time, gzip
from cs import *
def one(r, h, sign, W, load_at=None):
    S = r.S; z = min(1., h/r.h); c = r.copy(); c.P = z*r.P; c.Q = z*r.Q; c.h = h; Q = c.Qt(); ld = S.L(r.t + h/2); W['tries'] += 1
    try: ok, it, x1, e = solve_step(c.x, c.v, Q, c.P, h, S.B, S.il, S.K, S.w, S.m, S.c, ld, S.free, c.scale(), 60, 1e-11, G, S.size)
    except np.linalg.LinAlgError: ok, it = -1, 1
    W['pass'] += max(it, 1); W['most'] = max(W['most'], it)
    if ok != 1: W['uns'] += 1; return None
    F = np.empty(S.X.size); J = np.empty((S.X.size,)*2); asm(c.x, x1, S.B, S.il, S.K, c.P, S.w, G, 1, F, J); M0 = S.m/(h*h*(.5 + G)) + S.c*S.m/h; J[np.diag_indices(len(J))] += M0; f = np.ix_(S.free, S.free); J = J[f]; W['fac'] += 1
    try: c.L = np.linalg.cholesky(J + J.T); c.pd = True
    except np.linalg.LinAlgError:
        c.pd = False
        if sign: W['neg'] += 1; return None
    u = (x1 - c.x).ravel()/h; dv = (u - c.v + G*Q)/(.5 + G); q0 = ((c.x[S.B[:, 1]] - c.x[S.B[:, 0]])**2).sum(1)*S.il; q1 = ((x1[S.B[:, 1]] - x1[S.B[:, 0]])**2).sum(1)*S.il
    c.P = np.sqrt(S.K/2)/q0*(q1 - q0); c.x = x1; c.v = (c.v + dv)*S.free; c.Q = dv*S.free; c.t = r.t + h; return c
def ripple(wh, dv): S = wh.S; f = S.free; z = np.linalg.solve(wh.L, (S.m*dv)[f]); return float(np.sqrt(z @ z/(S.m.sum()/S.dim)))
def run(fam, k, guard, acc, budget=60000, fixed=-1, check=True, top=1., kmax=22, tmax=240.):
    S, x, v, h0, N, info = make(fam, k); S.load = S.load*top; r = St(S, x, v, h0); W = dict.fromkeys(('pass', 'tries', 'uns', 'most', 'neg', 'fac', 'differ', 'plant', 'plantseen', 'inpl', 'inseen'), 0); rng = np.random.default_rng([7, ord(fam), k]); D = 2**44; t = 0; kk = max(fixed, 0); rows = []; stop = 'end'; t0 = time.time(); tc = 0.
    while t < N*D:
        wh = None; k0 = kk; new = None; p0 = W['pass']; sign = guard in ('sign', 'wave', 'full')
        while True:
            h = h0/2**kk; dif = None; al = acc*S.size*h/h0
            if wh is None: wh = one(r, h, sign, W)
            if wh is None: kk += 1
            elif guard == 'none' or fixed >= 0: new = wh; break
            else:
                a = one(r, h/2, sign, W); b = one(a, h/2, sign, W) if a is not None else None
                if b is not None:
                    dif = far(b.x, wh.x); rip = ripple(wh, b.v - wh.v) if guard == 'wave' else h/2*far((b.v*(S.m > 0)).reshape(b.x.shape), (wh.v*(S.m > 0)).reshape(b.x.shape)) if guard == 'full' else 0.; dif = max(dif, rip)
                    if dif <= al: new = b; break
                    W['differ'] += 1
                wh = a; kk += 1
            if kk > kmax or fixed >= 0 or W['pass'] > budget or time.time() - t0 - tc > tmax: break
        if new is None: stop = 'budget' if W['pass'] > budget or time.time() - t0 - tc > tmax else 'floor' if kk > kmax else 'unsettled'; break
        d = dict(t=t/D, k=kk, cut=kk - k0, dif=None if dif is None else dif/al, ps=W['pass'] - p0, pd=bool(new.pd), q=float(low(new.x, S.B, S.il, S.w))); n = len(rows)
        if guard == 'wave' and n < 3:          # a wrong pair of halves, off by three allowances at one node, must be seen by the comparison
            y = b.x.copy(); f = np.flatnonzero(S.free.reshape(y.shape).all(1)); y[rng.choice(f)] += 3*al*np.eye(S.dim)[0]; W['inpl'] += 1; W['inseen'] += far(y, wh.x) > al
        if check and (n < 40 or n % 25 == 0) and tc < 400:
            tb = time.time(); y, vy, own, nt = truth(r, h, al/20); tc += time.time() - tb
            if y is not None:
                e = far(new.x, y)/al; z = float(np.sqrt(((new.v - vy)**2*S.m).sum()/(S.m.sum()/S.dim))); d.update(err=e, move=far(y, r.x)/S.size, verr=z*h/2/al, own=own/al)
                p = new.x.copy(); i = rng.choice(np.flatnonzero(S.free.reshape(p.shape).all(1))); p[i] += 8*al*(lambda u: u/np.linalg.norm(u))(rng.standard_normal(S.dim)); W['plant'] += 1; W['plantseen'] += far(p, y)/al > 3.5
            else: d['err'] = None
        rows.append(d); r = new; r.L = None; t += D//2**kk
        if fixed < 0 and kk and t % (D//2**(kk-1)) == 0: kk -= 1
    return dict(fam=fam, k=k, guard=guard, acc=acc, fixed=fixed, top=top, stop=stop, done=t/D, N=N, W=W, rows=rows, info=info, h0=h0, size=S.size, dof=int(S.free.sum()), end=r.x.tolist(), sec=time.time() - t0 - tc, tc=tc)
def line(o):
    e = [d['err'] for d in o['rows'] if d.get('err') is not None]; un = sum('err' in d and d['err'] is None for d in o['rows']); W = o['W']
    return f"{o['fam']}{o['k']} {o['guard']} {o['acc']} fix {o['fixed']} top {o['top']:.5f} {o['stop']} {o['done']:.4f}/{o['N']} steps {len(o['rows'])} pass {W['pass']} most {W['most']} uns {W['uns']} neg {W['neg']} differ {W['differ']} deep {max([d['k'] for d in o['rows']] or [0])} maxps {max([d['ps'] for d in o['rows']] or [0])} chk {len(e)} unk {un} over1 {sum(x > 1 for x in e)} over3.5 {sum(x > 3.5 for x in e)} worst {max(e or [0]):.3g} verr {max([d.get('verr', 0) for d in o['rows']] or [0]):.3g} plant {W['plantseen']}/{W['plant']} in {W['inseen']}/{W['inpl']} {o['sec']:.0f}s+{o['tc']:.0f} " + ' '.join('%s %.3g' % z for z in o['info'].items())
def whole(fam, k):
    "exact motion over the whole run, cut at the long steps; the size is known to 1e-6 where it settles"
    S, x, v, h0, N, info = make(fam, k); r = St(S, x, v, h0); o = r
    for i in range(N):
        y, vy, own, n = truth(o, h0, 1e-7*S.size)
        if y is None: return None
        o = o.copy(); o.x = y; o.v = vy; o.t += h0
    return o.x
import cs
if __name__ == '__main__':
    np.seterr(all='ignore'); kw = dict(a.split('=') for a in sys.argv[2:]); out = []; T = time.time(); lim = float(kw.get('wall', 2700))
    cs.SEED = 90417 + 1000*int(kw.get('draw', 0))
    for c in kw['cases'].split(','):
        f, k = c[0], int(c[1:]); end = whole(f, k) if int(kw.get('glob', 1)) else None
        for g in kw.get('guard', 'wave,half,none').split(','):
            for a in [float(a) for a in kw.get('acc', '1e-2,1e-3').split(',')]:
                if g == 'none' and a != float(kw.get('acc', '1e-2,1e-3').split(',')[0]): continue
                if time.time() - T > lim: print('LEFT OUT', c, g, a, flush=True); continue
                o = run(f, k, g, a, budget=int(kw.get('budget', 60000)), tmax=float(kw.get('tmax', 240)), kmax=int(kw.get('kmax', 22))); o['gerr'] = None if end is None or o['stop'] != 'end' else far(np.array(o['end']), end)/o['size']; print(line(o), 'GERR', o['gerr'], flush=True); o['rows'] = o['rows'][:400]; out.append(o)
        if int(kw.get('price', 1)) and end is not None:
            for q in range(0, 11):
                o = run(f, k, 'none', 1e-2, fixed=q, check=False, budget=10**6, tmax=60)
                if o['stop'] == 'end': o['gerr'] = far(np.array(o['end']), end)/o['size']; print('PRICE', c, q, o['W']['pass'], '%.3g' % o['gerr'], flush=True); o['rows'] = []; out.append(o)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as z: json.dump(out, z, default=float)
