"""python same.py out.jsonl SCENE ..: split program against the old one; floor: old one solved in another order; control: first material's mu x (1 + 1e-7). march:NAME:n = first n steps
asis: against the old program unchanged; it gives the first family of functions in its list another ridge than the rest, by order of the list alone. new, floor, control: against the old program with that one word mended (mform_order.py)"""
import sys, os, json, time, copy, numpy as np, scipy.linalg as sl, mscene as ms, oldscene
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'oldp')); import mform_order as mf, mform_r6uni as m0
cf, cs = sl.cho_factor, sl.cho_solve
def flip(on):
    if on: mf.sl.cho_factor = lambda A, **k: cf(A[::-1, ::-1], **k); mf.sl.cho_solve = lambda c, b, **k: cs(c, b[::-1], **k)[::-1]
    else: mf.sl.cho_factor = cf; mf.sl.cho_solve = cs
def gap(sc, a, b):
    X = ms.points(sc)[0]; o = {}; m = len(sc['loads'])
    if m: d = np.sqrt(abs(np.diag(b.P))); o['P'] = float(abs((a.P-b.P)/d/d[:, None]).max())
    if abs(b.W) > 1e-12: o['W'] = abs(a.W/b.W-1)
    if b.F.size and abs(b.F).max() > 0: o['F'] = float(abs(a.F-b.F).max()/abs(b.F).max())
    A, B = a.flow(X), b.flow(X); r = np.sqrt((B**2).mean((1, 2))); d = np.sqrt(((A-B)**2).mean((1, 2))); o['flow'] = float((d/np.where(r > 1e-12, r, 1)).max()); return {k: float('%.2g' % v) for k, v in o.items()}
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for n in sys.argv[2:]:
        S = ms.marches()[n.split(':')[1]][:int(n.split(':')[2])] if n[:6] == 'march:' else [ms.openset()[n]]; A = B = C = D = E = None
        for i, sc in enumerate(S):
            E = m0.solve(sc, old=E); t = time.time(); B = mf.solve(sc, old=B); t1 = time.time(); A = oldscene.solve(sc, old=A); t2 = time.time(); flip(1); C = mf.solve(sc, old=C); flip(0); sd = copy.deepcopy(sc); sd['fluid']['mu'] *= 1+1e-7; D = oldscene.solve(sd, old=D)
            d = dict(scene=n, step=i, new=gap(sc, A, B), floor=gap(sc, C, B), control=gap(sc, D, B), asis=gap(sc, A, E), sec=[round(t1-t, 1), round(t2-t1, 1)], N=[B.info['unknowns'], A.info['unknowns']], pts=[B.info['points'], A.info['points']]); print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
