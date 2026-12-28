"""the reference with rigid bodies that touch: own error on two meshes, and the limit from small gaps"""
import sys, numpy as np, sfsc, mref
from t_conv import worst
for n in sys.argv[1:]:
    sc = sfsc.get(n); r = [mref.Ref(sc, q) for q in (.7, .35)]; print(n, 'P diag', np.diag(r[1].Pm).round(6), 'mesh change %', (100*(np.diag(r[0].Pm)/np.maximum(np.diag(r[1].Pm), 1e-30)-1)).round(3), 'tris', len(r[1].T), flush=True)
