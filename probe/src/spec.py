"""near-dependent numbers: eigenvalues of the scaled matrix. python spec.py h SCENE .."""
import sys,numpy as np,scipy.linalg as sl,mscene as ms,mform_r6mt3 as F
h=float(sys.argv[1]); keep=sl.cho_factor
def cf(k,**a):
    e=np.linalg.eigvalsh(k); print('   n',len(k),{t:int((e<float(t)*e[-1]).sum()) for t in('1e-12','1e-10','1e-8','1e-6','1e-4','1e-2')},'largest %.1f'%e[-1],flush=True); return keep(k,**a)
F.sl.cho_factor=cf
for n in sys.argv[2:]: print(n); F.solve(ms.openset()[n],h=h)
