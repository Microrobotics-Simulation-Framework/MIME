"""python atsq.py h scene .. : volume change inside squeezed bodies when only the outline's speed is tied (ceiling), against the truth; and mesh check"""
import sys, numpy as np, mscene as ms, atfem as af, atscene
from atcore import runs
def sq(f, g, P): a, b = f, g; q = np.sqrt((b**2).mean(1)); return (100*np.sqrt(((a-b)**2).mean(1))/np.maximum(q, .1*q.max())).round(2)
for n in sys.argv[2:]:
    sc, fine = atscene.get(n); fine = fine+[p for b in sc['bodies'] for p in atscene.line(np.array(b['poly']), .05)]; P = np.array(sc['bodies'][0]['poly']); f = af.Fem(sc, .7, fine, corner=.005).solve(); D = ms.divergence(f.flow, P); T = np.diag(f.Pm).copy()
    c = af.Fem(sc, 1., fine, corner=.01).solve(); print(n, 'mesh check, inside', sq(ms.divergence(c.flow, P), D, P))
    f.solve(tie=af.trace(f, runs(sc), float(sys.argv[1]))); print('   ceiling: work', (100*(np.diag(f.Pm)/T-1)).round(2), 'inside', sq(ms.divergence(f.flow, P), D, P), flush=True)
