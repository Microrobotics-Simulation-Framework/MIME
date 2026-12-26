"""python blind.py OUT CASE...   every case at four steps; each step: plain and mixed passes, root followed from nothing, eigenvalues, error against 32 small steps from the same state"""
import sys, json, time, numpy as np
from cases import *
def norm(S, a): return float(np.sqrt(max(a @ S.M @ a, 0)))
def vol(S): return np.repeat(S.mnv, 2)
def study(name, lev, meas=True, cap=400, tmax=600):
    S, v, h, T, ev = build(name); h = h/2**lev; r = Run(S, h, v); rows = []; t0 = time.time(); wt = np.bincount(S.T.ravel(), np.repeat(S.area/7, 7), S.N); wt = np.repeat(wt, 2); nr = lambda a: float(np.sqrt(wt @ a**2)); stop = 'end'; E0 = sum(r.parts()); 
    if hasattr(S, 'press'): r.x[0::2] *= 1 - S.press
    work = 0.; n = 0
    while r.t < T*(1 - 1e-9):
        if ev and r.t >= ev[0] - 1e-9 and not S.load.any(): S.load = ev[1]; r.h = h; r.top = 0
        if time.time() - t0 > tmax or n > cap: stop = 'time'; break
        n += 1; lt = max(r.h, 0); r.setstep(r.h); d = dict(t=r.t, h=r.h); p0 = r.parts()
        a = r.passes(0) if meas else None; b = r.passes(5)
        if meas:
            br = r.branch(); d.update(plain=[a[0], a[1], a[3] if not a[0] else ''], mix=[b[0], b[1], b[3] if not b[0] else ''], br=[br[0], br[2]]); base = nr(br[1] - r.x) + 1e-300; d['db'] = nr(b[2] - br[1])/base if b[0] else None; d['da'] = nr(a[2] - br[1])/base if a[0] else None
            y = b[2] if b[0] else br[1]
            q = r.spectrum(y); im = abs(q.imag) > 1e-7; d['q'] = [float(q.real.max()), float(q.real.min()), float(abs(q[im]).max()) if im.any() else 0., float(abs(q).max())]
        if not b[0] and not (meas and br[2] == 'ok'):          # no answer: half the step, once more
            rows.append(d); r.setstep(r.h/2)
            if r.h < h/64: stop = 'halved six times'; break
            continue
        x1 = b[2] if b[0] else br[1]; o = r.copy(); r.accept(x1); p1 = r.parts(); d['E'] = [p1[0], p1[1], p1[2], sum(p1) - sum(p0)]; d['J'] = S.jmin(x1)
        if meas:
            e = exact(o, o.h, 32); e2 = exact(o, o.h, 16)
            if e is None or e2 is None: d['err'] = None
            else: m = nr(e.x - o.x) + 1e-300; d['err'] = [nr(x1 - e.x)/m, nr(e2.x - e.x)/m, .5*norm(S, r.v - e.v)**2/r.top, .5*norm(S, e2.v - e.v)**2/r.top, m]
        rows.append(d)
        if r.h < h and abs((r.t/h) % 1 - round((r.t/h) % 1)) < 1e-6: r.setstep(h)
    return dict(name=name, lev=lev, h=h, T=T, dof=int(r.free.sum()), stop=stop, rows=rows, x=r.x.tolist(), t=r.t, sec=time.time() - t0, R=getattr(S, 'R', None), n=n)
if __name__ == '__main__':
    np.seterr(all='ignore'); out = []
    for nm in sys.argv[2:]:
        for lev in (0, 1, 2, 3): out.append(study(nm, lev, cap=150, tmax=200)); o = out[-1]; R = o['rows']; print(nm, lev, 'h %.3g' % o['h'], 'dof', o['dof'], 'steps', len(R), o['stop'], 'plain max', max(z['plain'][1] for z in R), 'mix', max(z['mix'][1] for z in R), 'unsettled p/m', sum(not z['plain'][0] for z in R), sum(not z['mix'][0] for z in R), 'q %.2f..%.2f' % (min(z['q'][1] for z in R), max(z['q'][0] for z in R)), 'err max %.2g' % max([z['err'][0] for z in R if z.get('err')] or [0]), 'pole', sum(z['br'][1] != 'ok' for z in R), '%.0fs' % o['sec'], flush=True); json.dump(out, open(sys.argv[1], 'w'))
