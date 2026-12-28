"""python tr.py OUT scene q,q,..  the truth alone on several meshes"""
from con import *
import os; GD = os.environ.get('GD', '100')
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); qs = [float(z) for z in sys.argv[2].split(',')]
    for t in sys.argv[3:]:
        r = build(t, 1., dict(gd=GD)); L = lds(r); F = [truth(r, L, q, 3) for q in qs]
        for q, f in zip(qs, F): d = dict(task=t, q=q, tri=f.nt, err=dp(f.P, F[-1].P).round(3).tolist(), mix=mixt(f.P, F[-1].P, r.ns), names=r.names, T=np.diag(F[-1].P).tolist()); print(t, q, f.nt, dict(zip(r.names, d['err'])), d['mix'], flush=True); out.write(json.dumps(d)+'\n')
