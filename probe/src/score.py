"""python score.py OUT SEED NAMES(a/b/c) key=val,...   one line a form and cell. Keys: f=1/.5  rf=5 (reach)  marks=2 (both variants from one table: M1 = all numbers, M0 = without the marks' columns)  ccut=1  fine=4  ng=5  lift=1e-12  old=1 (also the older judge)  jf=1 (judge's size)
Every error in % of the judge. base: the generator's own loads (single worst / mixtures least, most); pry: the slot opened, and mixtures with it."""
import sys, json, time, resource
from scenes7 import *
from judge import judge
from core import pct
def sc_(P, Q, nb):
    P, Q = (P+P.T)/2, (Q+Q.T)/2; e, a, z = pct(P[:nb, :nb], Q[:nb, :nb]); r = dict(err=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)])
    if len(P) > nb: e, a, z = pct(P, Q); r.update(pry=round(float(e[-1]), 2), pmix=[round(float(a), 2), round(float(z), 2)])
    return r
def main(out, seed, names, o):
    for name in names:
        ref = None
        for f in [float(v) for v in o.get('f', '1').split('/')]:
            try:
                t = time.time(); mk = int(o.get('marks', 2)); sc, d, pry = get(seed, name, f, rf=float(o.get('rf', 5)), marks=mk, ccut=int(o.get('ccut', 1)), fine=int(o.get('fine', 4))); W = [b.world() for b in sc.b]; L = ld(sc); nb = len(L)
                if pry: L = L+[(0, pry(sc.b[0]))]
                if ref is None:
                    ref, co, nt = judge(W, [b.mu for b in sc.b], L, sc.room, sc.rho, float(o.get('jf', 1))); own = sc_(co, ref, nb); tj = time.time()-t; old = sc_(truths('', sc, W, L)[0].P, ref, nb) if int(o.get('old', 1)) else None
                t = time.time(); x, w, lab = pts(sc, W, int(o.get('ng', 5)), f); sc.assemble(x, w, lab, L); ta = time.time()-t; dead = sc.dead_.copy(); nf = sc.nf
                for form in (('M1', 'M0') if mk else ('M0',)):
                    sc.dead_ = dead.copy()
                    if mk and form == 'M0':
                        for b, q in zip(sc.b, sc.oM): sc.dead_[q:q+b.nm] = True
                    sc.solve(reg=1e-10); t = time.time(); P10 = sc.P; sc.solve(reg=float(o.get('lift', 1e-12))); r = dict(name=name, form=form, cell=f, **d, set=','.join(k+'='+v for k, v in o.items() if k not in ('f', 'old')), **sc_(sc.P, ref, nb), lift10=round(float(100*abs(np.diag(P10)/np.diag(sc.P)-1).max()), 3), res=float('%.1g' % sc.res), n=sc.nlive, own=own, old=old, nf=nf, pts=len(x), tri=nt, sec=[round(tj), round(ta), round(time.time()-t)], gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(r), flush=True); open(out, 'a').write(json.dumps(r)+'\n')
            except Exception as ex: r = dict(name=name, cell=f, set=str(o), failed=repr(ex)[:200]); print(json.dumps(r), flush=True); open(out, 'a').write(json.dumps(r)+'\n')
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split('/'), dict(v.split('=') for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else {})
