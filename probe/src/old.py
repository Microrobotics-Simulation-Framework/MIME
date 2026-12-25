"""arms: python run.py OUT key=val,key=val ... ; one JSON line per configuration"""
import sys, json, time
from tri import *
from lev import Lev as Rig
SH = {'disc': (.15, .15), 'ell': (.2, .12), 'thin': (.22, .05), 'dsm': (.08, .08)}
def one(cfg):
    c = dict(shape='ell', n=24, spt=60, turns=2., V=0., mode='G', rule='FP', share=.1, close='none', nu=4.5e-4, rho=10., m=2, NS=128, W=1., x0=.5, y0=.5, th=0., amp=0, D=0., hw=1., cons=0)
    c.update(cfg); A, B = SH[c['shape']]; D = c['D'] or min(.2, .98*(.5-A)); dt = 2*np.pi/c['spt']; md = c['mode']
    per = {'G': (True, True), 'P': (True, True), 'held': (False, False), 'free': (False, False), 'drv': (True, False)}[md]
    hold = {'G': None, 'P': None, 'held': [[0., 0., None]], 'free': None, 'drv': [[c['V'], 0., None]]}[md]
    r = Rig(c['n'], c['nu'], [[c['x0'], c['y0'], c['th'], A, B, D]], c['rho'], dt, per, m=c['m'], NS=c['NS'], share=c['share'], close=c['close'], hold=hold, hwf=c['hw'])
    r.start([[c['V'], 0., c['W']]], (c['V'], 0.) if md == 'G' else (0., 0.))
    if c['cons']: r.cons = (c['V'], 0.)
    ns = int(round(c['turns']*c['spt'])); sp_ = []; t0 = time.time(); ex = r.unit(0, r.b); mx = []; err = ''; lam = []
    for k in range(ns):
        try:
            r.step(c['rule'])
        except Exception as e: err = repr(e); break
        if not np.isfinite(r.u).all() or abs(r.V).max() > 1e3: err = 'blow'; break
        if per[1]:
            U, V = r.UV(r.u); cc, x, y, w = r.pts(r.b); Mm = forms(cc, x, y, w, r.nx, r.ny, r.h, r.b, r.hw, *r.par(), U, V, False)[0]
            Mm = r.spm(Mm); mx.append(float(ex@(Mm@r.u)+r.Mb[0, 0]*V[0, 0]))
        if c['amp'] and (k+1) % c['amp'] == 0: lam.append(r.worst())
        if (k+1) % max(1, c['spt']//4) == 0 or k == ns-1: sp_.append(float(r.V[0, 2]))
    if not r.log: return dict(cfg=c, err=err)
    L = np.array(r.log); g = lambda q: L[:, COL.index(q)]
    o = dict(cfg=c, spin=float(r.V[0, 2]), trace=sp_, V=r.V[0].tolist(), pos=r.b[0, :3].tolist(), steps=len(L), err=err, rawmax=float(g('raw').max()), plainmax=float(g('rawplain').max()), nplain=int((g('rawplain') > 1e-10).sum()), nraw=int((g('raw') > 1e-10).sum()),
             rise=float(((g('E1c')[1:]-g('E1c')[:-1])/g('E1c')[:-1]).max()) if len(L) > 1 else 0., scalemin=float(np.nanmin(g('scale'))), scalemax=float(np.nanmax(g('scale'))), scaleprod=float(np.nanprod(g('scale'))), detmin=float(g('detmin').min()), ninv=int(g('ninv').sum()),
             lost=float(g('lost2').max()), res=float(g('res').max()), minfrac=float(g('minfrac').min()), E=[float(g('E1c')[0]), float(g('E1c')[-1])], Ereset=float((g('E1')+g('Dr')-g('Ep1')).sum()), Dk=float(g('Dk').sum()), Dr=float(g('Dr').sum()),
             dmom=(float(np.abs(np.diff(mx)).max()/abs(mx[0])) if len(mx) > 1 and abs(mx[0]) > 1e-9 else (float(np.abs(np.diff(mx)).max()) if len(mx) > 1 else None)), lam=lam, lv=np.array(getattr(r,'lv',[[0.]*4])).max(0).tolist(), sec=time.time()-t0)
    return o
if __name__ == '__main__':
    for a in sys.argv[2:]:
        cfg = {}
        for kv in a.split(','):
            k, v = kv.split('=')
            try: v = int(v)
            except ValueError:
                try: v = float(v)
                except ValueError: pass
            cfg[k] = v
        o = one(cfg); s = json.dumps(o); open(sys.argv[1], 'a').write(s+'\n'); print(s[:900], flush=True)
