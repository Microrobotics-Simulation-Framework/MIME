"""worst mixture error against the references: chk.py FILE..."""
import sys, json, glob, numpy as np
from scipy.linalg import eigh
import os
d = os.path.dirname(os.path.abspath(__file__)); REF = {}
for s in ('level', 'tilt'): REF.update({(s, float(g)): np.array(v['R']) for g, v in json.load(open(d+'/../../r5test/pub/ref_%s.json' % s)).items()})
for f in glob.glob(d+'/../runner_out/r5w2-ref/*/files/out/*.json'):
    j = json.load(open(f))
    if j['h'] == .25: continue
    for r in j['rows']:
        if 'R' in r: REF.setdefault((j['scene'], r['gap']), np.array(r['R']))
if __name__ == '__main__':
    for f in sys.argv[1:]:
        for r in json.load(open(f)):
            k = (r['scene'], r['gap'])
            if k not in REF: print(r['a'], r['gap'], 'no ref'); continue
            A, B = np.array(r['R']), REF[k]; w = eigh((A+A.T)/2, (B+B.T)/2, eigvals_only=True)-1; print('%-5s %s %g-%g h %g gap %-5g  worst %+7.2f %%  low %+.2f high %+.2f | push %+.2f slide %+.2f spin %+.2f  res %.0e' % (r['scene'], r['kind'], r['lo'], r['hi'], r['h'], r['gap'], 100*w[np.argmax(abs(w))], 100*w[0], 100*w[-1], *[100*(A[i, i]/B[i, i]-1) for i in (1, 0, 2)], r['res']))
