"""One step against two half steps round a finished step for bodies in a fluid, driven from outside: the step code is not touched.
A try h passes when no node of a body differs by more than acc x size x h / h0 between one step and two halves; the halves are taken. python fl.py OUT guard=half|none acc= n= check= key=value (cs.py's keys; dt = the long step h0)"""
import sys, json, gzip, time, copy, numpy as np, cs, sf3
def clone(r):
    q = copy.copy(r); q.log = []; q.B = [copy.copy(b) for b in r.B]; q.__dict__.pop('f', None); q.__dict__.pop('last', None); return q
def one(r, h, W, fresh=False):
    q = clone(r); z = 0. if fresh else min(1., h / q.dt)
    for b in q.B: b.P = [z * a for a in b.P]; b.Q = z * b.Q; b.dV = z * b.dV; b.dL = z * b.dL
    q.St = sum(b.store(q.rule, q.rg) for b in q.B); q.dt = h; W['tries'] += 1
    try: l = q.step()
    except (sf3.Stop, AssertionError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as e: W['uns'] += 1; W['why'].append(repr(e)[:70]); return None
    W['pass'] += l['it']; W['most'] = max(W['most'], l['it']); W['q'] = max(W['q'], l['q']); q.l = l; return q
pl = lambda r: np.concatenate([b.x() for b in r.B])
far = lambda a, b: float(np.sqrt(((a - b)**2).sum(1)).max())
def truth(r, h, tol, x):
    old = None; n = 8
    while n <= 64:
        o = r; W = new()
        for i in range(n):
            o = one(o, h / n, W, i == 0)
            if o is None: break
        if o is not None:
            y = pl(o)
            if old is not None and far(old, y) < max(tol, far(x, y) / 4): return y, far(old, y), n
            old = y
        n *= 2
    return None, None, 0
def new(): return dict(tries=0, uns=0, most=0, q=0., why=[], **{'pass': 0})
def run(p, guard, acc, n, check, tmax, fixed=-1, per=1):
    r, T, ang = cs.build(dict(p)); h0 = p['dt']; size = max(float(np.ptp(b.x(), 0).max()) for b in r.B); W = new(); rows = []; t = 0; k = max(fixed, 0); D = 2**20; t0 = time.time(); stop = 'end'; nup = 0; up = 0.; X = [pl(r)]
    while t < n*D:
        wh = None; k0 = k; new_ = None
        while k - k0 < 10 and k < 18 and time.time() - t0 < tmax:
            h = h0 / 2**k; dif = None
            if wh is None: wh = one(r, h, W)
            if wh is None: k += 1
            elif guard == 'none' or fixed >= 0: new_ = wh; break
            else:
                a = one(r, h/2, W); b = one(a, h/2, W) if a is not None else None
                if b is not None:
                    dif = far(pl(b), pl(wh))
                    if dif <= acc*size*(h/h0 if per else 1): new_ = b; break
                wh = a; k += 1
            if fixed >= 0: break
        if new_ is None: stop = 'time' if time.time() - t0 > tmax else 'not in %d halvings' % (k - k0); break
        al = acc*size*(h/h0 if per else 1); d = dict(t=t/D, k=k, cut=k-k0, dif=dif, al=al, move=far(pl(new_), pl(r)), E=float(new_.E), St=float(new_.St), say=new_.l['say'], cells=float(min(new_.l['cells'])))
        if check: y, own, nr = truth(r, h, al/10, pl(new_)); d.update(err=None if y is None else far(pl(new_), y), ref=own, nr=nr)
        for q in ([new_] if new_ is wh else [a, b]): g = q.l['dT']; e = max(r.E0, 1e-300); up = max(up, g/e); nup += g > 1e-9*e
        r = new_; rows.append(d); t += D // 2**k
        if t % D == 0: X.append(pl(r))
        if fixed < 0 and k and t % (D // 2**(k-1)) == 0: k -= 1
    e = [d for d in rows if d.get('err') is not None]; o = dict(p=p, guard=guard, acc=acc, fixed=fixed, stop=stop, done=t/D, n=n, W=W, rows=rows, up=up, nup=nup, X=[x.tolist() for x in X], sec=time.time() - t0, size=size)
    print(guard, acc, 'fixed', fixed, 'done %.2f/%d' % (t/D, n), stop, 'steps', len(rows), 'passes', W['pass'], 'most', W['most'], 'uns', W['uns'], W['why'][:1], 'q %.2f' % W['q'], 'deep', max([d['k'] for d in rows] or [0]), 'move/size %.3f' % (max([d['move'] for d in rows] or [0])/size), 'checked', len(e), 'FALSE', sum(d['err'] > d['al'] for d in e), 'over2', sum(d['err'] > 2*d['al'] for d in e), 'worst %.2f' % max([d['err']/d['al'] for d in e] or [0]), 'up %.0e/%d' % (up, nup), '%.0fs' % (time.time() - t0), {k: v for k, v in p.items() if cs.D[k] != v}, flush=True); return o
if __name__ == '__main__':
    np.seterr(all='ignore'); kw = dict(a.split('=', 1) for a in sys.argv[2:]); gs = kw.pop('guard', 'none,half').split(','); ac = [float(a) for a in kw.pop('acc', '1e-2').split(',')]; fx = [int(a) for a in kw.pop('fixed', '-1').split(',')]; n = int(kw.pop('n', 4)); ck = int(kw.pop('check', 1)); tm = float(kw.pop('tmax', 600)); per = int(kw.pop('per', 1)); p = dict(cs.D)
    for k, v in kw.items(): assert k in cs.D, k; p[k] = v if k in ('case', 'file') else float(v)
    out = []
    for g in gs:
        for a in ac:
            for f in fx: out.append(run(p, g, a, n, ck and f < 0, tm, f, per))
            with gzip.open(sys.argv[1] + '.gz', 'wt') as q: json.dump(out, q, default=float)
