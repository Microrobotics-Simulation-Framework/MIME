"""dia.py CASE: diagnosis only. Where the set-up stops: spectrum of the region's scaled flux matrix, and the wet faces in its least direction"""
import sys, traceback, numpy as np
case = sys.argv[1]
import scenes4; scenes4.setup(case); sys.argv = ['core.py', 'out', case]
import core, lean, lsoft
Y = lean.LDisc(scenes4.make(case)); Y.assemble(); P = lean.face_map(Y, core.FaceMap); E = []
vol = [l.vol / l.h**3 for l in Y.leaves]; kk = [l.k for l in Y.leaves]
for q in Y.plan: E.append(q[2] if not E else (E[-1] @ q[2]).tocsr())
try:
    lsoft.Soft(Y, P, E); print(case, 'set up')
except np.linalg.LinAlgError:
    t = sys.exc_info()[2]
    while t.tb_next and t.tb_frame.f_code.co_name != '__init__': t = t.tb_next
    v = t.tb_frame.f_locals; G, ps = v['G'], v['ps']; c = 1 / np.sqrt(np.diag(G)); e, V = np.linalg.eigh(G * c * c[:, None])
    print(case, 'region', len(v['s'].b), 'parts', len(ps), 'eigenvalues', e[:6], 'diag range', np.diag(G).min(), np.diag(G).max())
    for m in range(3):
        o = np.argsort(-abs(V[:, m]))[:5]
        print('  direction', m, [(round(float(V[j, m]), 2), int(ps[j]), [(int(i), kk[i], float('%.1e' % vol[i])) for i in Y.pi[ps[j]]]) for j in o])
