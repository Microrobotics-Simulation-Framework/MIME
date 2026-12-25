"rcase.py with the body's stretch as a seventh number. Same arguments, after the name of the case file"
import sys, runpy, shutil, numpy as np, ref, rcase, shapes
R0 = ref.Ref.read
def read(s):
    o = R0(s)
    for q, b in zip(o, s.B):
        if b.get('TS') is None: q.append(0.); continue
        w = b['rho'] * b['w0']; x = np.einsum('qa,tac->tqc', ref.N2, s.X[b['TS']]); m = np.einsum('tq,tqc->c', w, x) / w.sum(); x = x - m; l = np.linalg.eigvalsh(np.einsum('tq,tqc,tqd->cd', w, x, x)); q.append(float(np.sqrt(l[1] / l[0])))
    return o
ref.Ref.read = read; f = sys.argv.pop(1)
if f != 'cases.json': shutil.copy(f, 'cases.json')
runpy.run_module('rcase', run_name='__main__')
