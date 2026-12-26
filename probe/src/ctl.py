"""python ctl.py OUT CAP CASE...   the step halved before it is taken while the old-shape number is over CAP (0: never cut); 'size' largest size, 'apart' squeeze end only"""
import sys, json, time
from blind import *
TM = 240
def ctl(name, mode, cap, hm=1., nmax=120, tmax=TM):
    S, v, h, T, ev = build(name); h *= hm; T = max(T, 2*h); r = Run(S, h, v); rows = []; t0 = time.time(); wt = np.repeat(np.bincount(S.T.ravel(), np.repeat(S.area/7, 7), S.N), 2); nr = lambda a: float(np.sqrt(wt @ a**2)); stop = 'end'
    if hasattr(S, 'press'): r.x[0::2] *= 1 - S.press
    num = lambda hh: (lambda o: max(o) if mode == 'size' else o[0])(r.old(hh))
    extra = 0
    while r.t < T*(1 - 1e-9):
        if ev and r.t >= ev[0] - 1e-9 and not S.load.any(): S.load = ev[1]; new = True
        else: new = False
        if time.time() - t0 > tmax or len(rows) >= nmax: stop = 'time' if len(rows) < nmax else 'steps'; break
        a = r.t/h; left = h*(np.floor(a + 1e-9) + 1) - r.t if ev is None or not new else h; hh = min(h, left); cut = 0
        while cap and num(hh) > cap and cut < 24: hh /= 2; cut += 1
        hh /= 2**extra
        r.setstep(hh); o = r.old(); d = dict(t=r.t, h=hh, cut=cut, new=new, old=o, J0=S.jmin(r.x)); pl = r.passes(0, 200); mx = r.passes(5, 200); f1 = pl[3][0] if pl[0] else None
        d.update(plain=[pl[0], pl[1], '' if pl[0] else pl[3]], mix=[mx[0], mx[1], '' if mx[0] else mx[3]], first=f1); br = None
        if not cap or not (pl[0] and mx[0]):
            br = r.branch(16, depth=9); lq = None
            if br[2] == 'ok': lq = float(r.spectrum(br[1]).real.max())
            elif br[0] > 0:          # where the followed answer was lost: squeeze number and least area there
                z = r.copy(); z.h = br[0]*hh; lq = float(z.spectrum(br[1]).real.max()); d['lostJ'] = S.jmin(br[1])
            d['br'] = [br[0], br[2], lq]
            if br[2] == 'ok' and mx[0]: d['same'] = nr(mx[2] - br[1])/(nr(br[1] - r.x) + 1e-300)
        if not mx[0] and not pl[0] and br[2] != 'ok': 
            extra += 1; d['extra'] = extra; rows.append(d)
            if extra > 14: stop = 'not settled in 14 more halvings'; break
            continue
        x1 = mx[2] if mx[0] else pl[2] if pl[0] else br[1]; q = r.spectrum(x1); im = abs(q.imag) > 1e-7; d['q'] = [float(q.real.max()), float(q.real.min()), float(abs(q[im]).max()) if im.any() else 0., float(abs(q).max())]
        if pl[0] and mx[0]: d['two'] = nr(pl[2] - mx[2])/(nr(x1 - r.x) + 1e-300)
        e, e2 = exact(r, hh, 32), exact(r, hh, 16); err = lambda x: nr(x - e.x)/(nr(e.x - r.x) + 1e-300)
        if e is not None and e2 is not None:
            d['err'], d['ref'] = err(x1), err(e2.x)
            if not cap or .12 < num(hh) < .4 or cut:          # one step against two halves, from the same state
                z = r.copy(); z.setstep(hh/2); ok = True
                for i in (0, 1):
                    p = z.passes(); ok = ok and p[0]
                    if ok: z.accept(p[2])
                if ok: d['jump'] = nr(z.x - x1)/(nr(e.x - r.x) + 1e-300); d['errhalf'] = err(z.x)
        ok2, y2, sg = r.newton(hh, x1, S.curv(r.x), r.Qt()); d['root'] = [bool(ok2), nr(y2 - x1)/(nr(x1 - r.x) + 1e-300), sg]; p0 = r.parts(); r.accept(x1); p1 = r.parts(); d['E'] = [*p1, sum(p1) - sum(p0)]; d['J'] = S.jmin(x1); d['extra'] = extra; extra = 0; rows.append(d)
        if d['J'] < 1e-3: stop = 'flat element'; break
    return dict(name=name, mode=mode, cap=cap, hm=hm, h=h, T=T, dof=int(r.free.sum()), stop=stop, rows=rows, t=r.t, sec=time.time() - t0, R=getattr(S, 'R', None), wave=getattr(S, 'wave', None))
if __name__ == '__main__':
    np.seterr(all='ignore'); out = []; cap = float(sys.argv[2])
    for a in sys.argv[3:]:
        nm, *hm = a.split(':')
        for mode in ('size', 'apart') if cap else ('none',):
            o = ctl(nm, mode, cap, float(hm[0]) if hm else 1.); out.append(o); R = o['rows']; g = lambda k, i: max([z[k][i] for z in R if k in z] or [-1])
            print(nm, mode, cap, 'hm %g h %.3g' % (o['hm'], o['h']), 't/T %.2f' % (o['t']/o['T']), 'steps', len(R), o['stop'], 'cuts max', max([z['cut'] for z in R] or [0]), 'plain', max([z['plain'][1] for z in R if z['plain'][0]] or [0]), 'mix', max([z['mix'][1] for z in R if z['mix'][0]] or [0]), 'unsettled', sum(not z['plain'][0] for z in R), sum(not z['mix'][0] for z in R), 'old %.2f q %.2f..%.2f' % (max(max(z['old']) for z in R), g('q', 0), -min([z['q'][1] for z in R if 'q' in z] or [0])), 'err %.2g' % max([z['err'] for z in R if 'err' in z] or [0]), '%.0fs' % o['sec'], flush=True); json.dump(out, open(sys.argv[1], 'w'))
