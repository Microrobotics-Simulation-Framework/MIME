"""python go.py out.jsonl "form case h [shift] [fault]" .. : tests with a known answer, one driver for both forms"""
import sys, json, time, traceback, numpy as np, mf
import fz, fp
F = {'P': fp.P, 'Z': fz.Z}
def carreau(n, g0=.1): return lambda X, r2: (1+r2/g0**2)**((n-1)/2)
FAR = list(mf.DD); d_ = np.array(mf.back(4.9, 2.7))-mf.back(2.1, 2.2); near = lambda g: [FAR[0], (np.array(FAR[0][0])+d_/np.hypot(*d_)*(1.8+g), .8)]
wall = lambda g: [(mf.back(2.1, 1.+g), 1.), (mf.back(4.9, 1.6), .8)]                # one disc close to the floor
def case(f, n, h, o, q=1.):
    mf.WARP = .35 if n[-1] == 'w' else 0.; n = n.rstrip('w')
    mf.DD[:] = near(float(n.split('_')[1])) if n[0] == 'E' else wall(float(n.split('_')[1])) if n[0] == 'F' else FAR
    K = F[f]; z = f == 'Z'; S = mf.Slab(); cu = dict(cut=S.line()); lk = dict(link='cut') if n[:2] == 'Fc' else {}; a = n.replace('Fc', 'F').split('_'); k = float(a[1]) if len(a) > 1 else None; kd = a[0].endswith('k'); a = a[0].rstrip('k'); B = mf.body_field; one = [mf.D1]; kw = dict(fault=q); info = {}
    if a == 'A0': return K(h, o, S.field, **cu, **kw), None, info
    if a == 'A1': S = mf.Slab(k); return K(h, o, S.field, mu=lambda X, r: np.where(S.low(X), k, 1.), kink=np.inf if kd else None, **cu, **kw), None, info
    if a == 'A2': S = mf.Slab(1., k); return K(h, o, S.field, drag=lambda X: S.low(X)/k, kink=k**.5 if kd else None, **cu, **kw), None, info
    if a == 'B0': return K(h, o, B, discs=one, **kw), [mf.U1], info
    if a == 'B':                                                    # viscosity from the last pass until the answer stands still
        r = K(h, o, B, discs=one, **kw); m = carreau(k); st = []; x = None; y0 = None
        for it in range(1, 80):
            n_ = K(h, o, B, discs=one, mu=m, prev=r.rates(x) if z else r.E, **(dict(space=r.S) if not z else {}), **kw)
            if z: d = float(np.sqrt(n_.chg[0]/n_.chg[1]))                    # change of the strain between the two passes before this one
            else: g = lambda e: n_.S.W@(2*e[0]**2+2*e[1]**2+e[2]**2); d = float(np.sqrt(g(n_.E-r.E)/g(n_.E)))
            st.append(d); x, r = r, n_
            if d < 1e-7: break
        return r, [mf.U1], dict(passes=it-(1 if z else 0), last=st[-3:])
    if a == 'C': return K(h, o, lambda X: B(X, k), discs=one, lam=k, **(dict(vol=True) if z else {}), **kw), [mf.U1], info
    if a == 'Cn': return K(h, o, lambda X: B(X, k), discs=one, lam=k, **kw), [mf.U1], info
    if a == 'D': return K(h, o, mf.pair_field, discs=mf.DD, soft=(k, k), **kw), mf.MOD, info
    if a in 'EF': return K(h, o, mf.pair_field, discs=mf.DD, soft=(1., 1.), **lk, **kw), mf.MOD, info
    if a == 'Dr': return K(h, o, mf.pair_field, discs=mf.DD, soft=(k, k), keep=False, **kw), mf.MOD, info
    if a == 'Dn': return K(h, o, mf.pair_field, discs=mf.DD, soft=(k, k), link=False, **kw), mf.MOD, info
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for l in ' '.join(sys.argv[2:]).split('/'):
        a = l.split(); d = float(a[3]) if len(a) > 3 else 0.; q = float(a[4]) if len(a) > 4 else 1.; o = (.13+d, .27+.61*d); t = time.time(); r = dict(form=a[0], case=a[1], h=float(a[2]), shift=d, fault=q)
        try: z, tr, i = case(a[0], a[1], r['h'], o, q); r.update(z.errs, body=z.bodies(tr) if tr is not None else None, n=int(z.nun), points=int(z.np), setup=float(z.work), stored=float(z.held), res=float(z.res), warn=bool(getattr(z, 'warn', False)), mark=float(getattr(z, 'speed', 0)), **i)
        except Exception: r['bad'] = traceback.format_exc()[-700:]
        r['sec'] = round(time.time()-t); print(json.dumps(r), flush=True); fo.write(json.dumps(r)+'\n'); fo.flush()
