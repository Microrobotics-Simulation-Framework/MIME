"""go.py CASE [options of join.py]: join.py unchanged, with the cases of own.py beside its own and a second direct solve recorded beside its reference."""
import re, sys, time, numpy as np
import scenes, own, fref
old, ans = scenes.case, fref.answer
scenes.case = lambda k: own.case(k) if re.fullmatch(r'[QCP]\d+', k) else old(k)
def answer(sy, K, F, psi, gm, D0, *a, **q):
    t = time.time()
    try:
        V2, u2, E2, i2 = own.solve(sy, K, F, psi, gm, D0)
    except Exception as e: V2, i2 = None, dict(fail=str(e)[:200])
    i2['t'] = time.time() - t; U, V, E, i, C = ans(sy, K, F, psi, gm, D0, *a, **q)
    if V2 is not None: e = np.sqrt((V.astype(np.longdouble)**2).sum(0)); i2['field'] = float((np.sqrt(((V2 - V)**2).sum(0)) / e).max()); s = np.sqrt(np.outer(abs(np.diag(E)), abs(np.diag(E)))); i2['E'] = float((abs(E2 - E) / s).max())
    i['own'] = i2; print('second solve', {k: v for k, v in i2.items() if k != 'hist'}, i2.get('hist'), flush=True); return U, V, E, i, C
fref.answer = answer
import os, mg
if os.environ.get('LEAVE'):                                                    # control: the cycle never visits the levels from this one on (it stays symmetric)
    cc, lim = mg._cc, int(os.environ['LEAVE']); mg._cc = lambda M, b, i: np.zeros_like(b) if i >= (lim if lim > 0 else len(M.lev) + lim) else cc(M, b, i)
import join
