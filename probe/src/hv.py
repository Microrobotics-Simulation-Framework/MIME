"""One step against two half steps as the only guard. A step h is done once whole and once as two halves from the same state; if no node differs by more than acc x size x h / h0, the halves are taken; else the step is halved and tried again (the first half serves as the new whole step). After a taken step the next try is twice as long where that fits the user's long step h0.
guard: 'half' as above; 'sign' the same, and the symmetric part of the whole derivative must be positive at each answer (a plain factor either exists or not); 'move' as 'half' but the allowance is acc x this step's own largest move; 'rate' as 'half' but h/2 times the rates must agree within the same length too; 'full' = 'rate' and 'sign'; 'wave' = 'sign' and the rates compared as lengths, function ripple; 'none' the whole step is taken whenever its passes settle.
python hv.py OUT cases=A,B guard=half,sign acc=1e-2 [key=value]"""
import sys, json, gzip, time
from cases import *
class R2(Run):
    def scale(s, e=None):
        "size of motion and stored energy without load work and wall, so that a wall or a load cannot loosen the stop"
        S = s.S; a, b = S.load, S.wn; S.load, S.wn = 0*a, 0*b; p = s.parts(); S.load, S.wn = a, b; s.top = max(s.top, p[0] + abs(p[1]) + p[2]); return max(s.top, 1e-300)
    def copy(s): o = object.__new__(R2); o.__dict__.update(s.__dict__); return o
def positive(c, x1):
    R, dv, (J,) = c.sys(x1, c.h, c.S.curv(c.x), c.Qt(), 'full'); f = np.ix_(c.free, c.free); J = J[f]
    try: c.L = np.linalg.cholesky(J + J.T); return True
    except np.linalg.LinAlgError: return False
def ripple(wh, a, dv):
    "rate difference as a length: each wave's rate over the root of (its squared rate + 4 / h^2), rms over the mass; the matrix is the one just factored (whole step's answer)"
    f = wh.free; z = np.linalg.solve(wh.L, (wh.S.M @ dv)[f]); return float(np.sqrt(z @ z / wh.S.mn.sum()))
def one(r, h, cap, sign, W):
    c = r.copy(); c.setstep(h); z = c.passes(5, cap, tol=1e-11); W['pass'] += z[1]; W['tries'] += 1
    if not z[0] and str(z[3]).startswith('count') and float(z[3].split()[1]) < 1e-8: z = (True,) + z[1:]; W['stall'] += 1          # rounding, thin strips
    if not z[0]: W['uns'] += 1; k = str(z[3]).split()[0]; W[k] = W.get(k, 0) + 1; W['lost'] += z[1]; return None
    W['most'] = max(W['most'], z[1]); c.pd = positive(c, z[2]); W['fac'] += 1
    if sign and not c.pd: W['neg'] += 1; return None
    c.accept(z[2]); return c
far = lambda a, b: float(np.sqrt(((a - b).reshape(-1, 2)**2).sum(1)).max())
def truth(r, h, tolr, x, cap=100):
    "motion over h from the same place and rate in n small steps of the same rule without memory; n doubled until every small step has a positive matrix and n/2 agrees within tolr or a quarter of the distance to x"
    old = None; n = 8
    while n <= 512:
        o = r.copy(); o.P = r.S.zero(); o.Q = 0*r.x; o.h = h/n; W = dict.fromkeys(('pass', 'tries', 'uns', 'most', 'neg', 'fac', 'lost', 'stall'), 0); ok = True
        for i in range(n):
            o = one(o, h/n, cap, True, W)
            if o is None: ok = False; break
        if ok:
            if old is not None and far(old, o.x) < max(tolr, far(x, o.x)/4): return o.x, far(old, o.x), n
            old = o.x
        n *= 2
    z = []          # no agreement: the answer from two fine runs without the sign test, only to say how far x is from both
    for n in (256, 512):
        o = r.copy(); o.P = r.S.zero(); o.Q = 0*r.x
        for i in range(n):
            o = one(o, h/n, cap, False, dict.fromkeys(('pass', 'tries', 'uns', 'most', 'neg', 'fac', 'lost', 'stall'), 0))
            if o is None: return None, None, 0
        z.append(far(o.x, x))
    return None, min(z), 0
def run(name, guard, acc, cap=60, top=1., nl=0, lv=26, tmax=400., check=True, hs=1., fixed=-1, nmax=4000, g=1, seed=0):
    import cases; cases.SEED = 4242 + seed
    R2.g = 1/16*g
    S, v, h0, N, ev, size = build(name); h0 *= hs; N = nl or max(min(N, 2), int(round(N/hs))); r = R2(S, h0, v); r.pd = True
    if hasattr(S, 'press'): r.x[0::2] *= 1 - S.press
    if hasattr(S, 'mid'): r.v = r.v*top
    if hasattr(S, 'start'): r.x = S.start(S.X).ravel(); r.x[S.fix] = S.X.ravel()[S.fix]
    if ev: S.load = 0*S.load
    else: S.load = S.load*top
    W = dict.fromkeys(('pass', 'tries', 'uns', 'most', 'neg', 'fac', 'lost', 'stall', 'differ'), 0); rows = []; X = [r.x]; t = 0; k = max(fixed, 0); D = 2**lv; stop = 'end'; t0 = time.time(); p0 = r.parts(); up = 0.; nup = 0; work = 0.; mx = 0; e0 = sum(p0)
    while t < N*D:
        if ev and t == ev[0]*D and not S.load.any(): S.load = ev[1]*top; e0 += -float(S.load @ (r.x - S.X.ravel()))
        if time.time() - t0 > tmax or len(rows) >= nmax: stop = 'time' if len(rows) < nmax else 'steps'; break
        wh = None; k0 = k; sign = guard in ('sign', 'full', 'wave'); st = dict(W)
        while True:
            h = h0/2**k; new = None; dif = None
            if wh is None: wh = one(r, h, cap, sign, W)
            if wh is None: k += 1; 
            elif guard == 'none' or fixed >= 0: new = wh; break
            else:
                a = one(r, h/2, cap, sign, W)
                if a is not None:
                    b = one(a, h/2, cap, sign, W)
                    if b is not None:
                        dif = far(b.x, wh.x) if guard not in ('rate', 'full', 'wave') else max(far(b.x, wh.x), ripple(wh, a, b.v - wh.v) if guard == 'wave' else h/2*far(b.v, wh.v)); allow = acc*size*h/h0 if guard != 'move' else acc*far(b.x, r.x)
                        if dif <= allow: new = b; break
                        W['differ'] += 1
                wh = a; k += 1
            if k > 22 or fixed >= 0 or time.time() - t0 > tmax: break
        if new is None: stop = 'time' if time.time() - t0 > tmax else 'not in %d halvings' % (k - k0) if k > 22 else 'not settled'; break
        mx = max(mx, k - k0); d = dict(t=t/D, k=k, cut=k - k0, dif=dif, pd=[wh.pd, new.pd] + ([a.pd] if new is not wh else []), move=far(new.x, r.x), ps=W['pass'] - st['pass'])
        if check:
            al = acc*size*h/h0; y, own, n = truth(r, h, al/10, new.x); d.update(err=None if y is None else far(new.x, y), ref=own if n else None, lo=None if n else own, nr=n, al=al)
        ub = S.ub.any(); q0 = sum(r.parts()); r = new; q = r.parts(); d['E'] = list(q); g = sum(q) - q0
        if not ub and not (S.C.any() and 0): z = max(r.scale(), 1e-300); up = max(up, g/z if z > 1e-13 else 0.); nup += g > 1e-9*z and z > 1e-13
        d['J'] = S.jmin(r.x); rows.append(d); t += D//2**k
        if t % D == 0: X.append(r.x)
        if d['J'] < 1e-3: stop = 'flat element'; break
        if fixed < 0 and k and t % (D//2**(k-1)) == 0: k -= 1
    o = dict(name=name, guard=guard, acc=acc, cap=cap, top=top, hs=hs, fixed=fixed, h0=h0, N=N, stop=stop, done=t/D, W=W, up=up, nup=nup, maxcut=mx, sec=time.time() - t0, rows=rows, X=[x.tolist() for x in X], info=getattr(S, 'info', {}), dof=int(r.free.sum()), size=size)
    if hasattr(S, 'mid'): o['mid'] = float(r.x[2*S.mid+1])
    return o
def line(o):
    e = [d for d in o['rows'] if d.get('err') is not None]; f = [d for d in e if d['err'] > d['al']]; lo = [d for d in o['rows'] if (d.get('lo') or 0) > d.get('al', 0)]; g = lambda s: float('%.3g' % s)
    return ' '.join(map(str, (o['name'], o['guard'], o['acc'], 'done %.2f/%d' % (o['done'], o['N']), o['stop'], 'steps', len(o['rows']), 'passes', o['W']['pass'], 'most', o['W']['most'], 'uns', o['W']['uns'], 'neg', o['W']['neg'], 'cut', o['maxcut'], 'deep', max([d['k'] for d in o['rows']] or [0]), 'checked', len(e), 'FALSE', len(f), 'over2', sum(d['err'] > 2*d['al'] for d in f), 'over10', sum(d['err'] > 10*d['al'] for d in f), 'lost', len(lo), 'unknown', sum(d.get('err') is None and not d.get('lo') and 'al' in d for d in o['rows']), 'worst', g(max([d['err']/d['al'] for d in e] or [0])), 'notpos', sum(not all(d['pd']) for d in o['rows']), 'up %.0e/%d' % (o['up'], o['nup']), '%.0fs' % o['sec'], o.get('mid', ''), o['info'])))
if __name__ == '__main__':
    np.seterr(all='ignore'); kw = dict(a.split('=') for a in sys.argv[2:]); out = []; cs = kw.pop('cases').split(','); gs = kw.pop('guard', 'half').split(','); ac = [float(a) for a in kw.pop('acc', '1e-2').split(',')]; fx = [int(a) for a in kw.pop('fixed', '-1').split(',')]; tp = kw.pop('top', '1'); tp = np.linspace(*[float(a) for a in tp.split(':')[:2]], int(tp.split(':')[2])) if ':' in tp else [float(tp)]; slim = int(kw.pop('slim', 0)); kw = {a: (float(b) if a in ('hs', 'tmax') else int(b)) for a, b in kw.items()}
    for c in cs:
        for g in gs:
            for a in ac:
                for f in fx:
                    for p in tp:
                        o = run(c, g, a, fixed=f, top=float(p), **kw); print(line(o), 'fixed', f, 'top %.4f' % p, flush=True)
                        if slim: o['rows'] = [[d['t'], d['k']] for d in o['rows']]; o['X'] = o['X'][-1:]
                        out.append(o)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as q: json.dump(out, q)
