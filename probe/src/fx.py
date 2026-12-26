"""Places and rates after one step, after two halves, and after 16, 32, 64 small steps, from the same state of a body in fluid; own scenes (mine.json).
python fx.py OUT case=.. at=0,8,24 k=0,1,2,3,4 acc=1e-2 key=value"""
from fl import *
def vel(r): return np.concatenate([b.vel() for b in r.B])
if __name__ == '__main__':
    np.seterr(all='ignore'); kw = dict(a.split('=', 1) for a in sys.argv[2:]); at = [int(z) for z in kw.pop('at', '0,8,24').split(',')]; ks = [int(z) for z in kw.pop('k', '0,1,2,3,4').split(',')]; lim = float(kw.pop('wall', 2600)); fine = int(kw.pop('fine', 32)); p = dict(cs.D, file='mine.json')
    for k, v in kw.items(): assert k in cs.D, k; p[k] = v if k in ('case', 'file') else float(v)
    r, T, ang = cs.build(dict(p)); h0 = p['dt']; size = max(float(np.ptp(b.x(), 0).max()) for b in r.B); W = new(); t0 = time.time(); out = []; n = 0
    for a in at:
        while n < a and r is not None: r = one(r, h0/16, W, n == 0); n += 1
        if r is None: print('state lost', a); break
        for k in ks:
            if time.time() - t0 > lim: print('LEFT OUT', a, k); continue
            h = h0/2**k; F = n == 0; w0 = W['pass']; wh = one(r, h, W, F); x = one(r, h/2, W, F); y = one(x, h/2, W) if x else None; ref = []; m = 8
            while m <= fine:
                o = r
                for i in range(m):
                    o = one(o, h/m, W, F and i == 0)
                    if o is None: break
                if o is not None: ref.append(o)
                m *= 2
            d = dict(case=p['case'], at=a, k=k, whole=wh is not None, halves=y is not None, size=size, h=h, h0=h0, speed=float(np.sqrt((vel(r)**2).sum(1)).max()))
            if len(ref) > 1:
                z, zz = ref[-1], ref[-2]; d.update(own=far(pl(z), pl(zz)), ownv=far(vel(z), vel(zz)), move=far(pl(z), pl(r)), dv=far(vel(z), vel(r)))
                if wh: d.update(ew=far(pl(wh), pl(z)), ewv=far(vel(wh), vel(z)))
                if y: d.update(eh=far(pl(y), pl(z)), ehv=far(vel(y), vel(z)))
            if wh and y: d.update(dx=far(pl(wh), pl(y)), dr=far(vel(wh), vel(y)))
            out.append(d); al = .01*size*h/h0; g = lambda q, s=1.: '%.3g' % (d[q]*s/al) if q in d else '-'
            print(p['case'], 'at', a, 'k', k, '| in allowances 1e-2: dif places', g('dx'), 'rates', g('dr', h/2), '| err halves', g('eh'), 'whole', g('ew'), 'rates', g('ehv', h/2), '| ref own', g('own'), 'move', g('move'), '%.0fs' % (time.time() - t0), W['why'][-1:], flush=True); json.dump(out, open(sys.argv[1] + '.json', 'w'), default=float)
