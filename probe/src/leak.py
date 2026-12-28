"""python leak.py OUT scene ...: the water that passes through the closing gap itself = flow less what the two faces carry along = 2/3 g (speed at mid gap - mean of the faces); form and judge, loads as named"""
from con import *
import truth as tr_
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(marks='.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6', pose='', gd='1000')
    for t in sys.argv[2:]:
        r = build(t, 1., o); L = lds(r); ref = truth(r, L, .48, 4); x, w, lab = mpts(msh(r, 1.4, 1), 4); u = solve(r, x, w, lab, L, chol=False); A, B = r.films[0](1.); k = len(A)//2; A, B = A[k], B[k]; g = np.hypot(*(B-A)); e = np.array([-(B-A)[1], (B-A)[0]])/g; X = A+np.array([.02, .5, .98])[:, None]*(B-A); R = r.sc.rows(X, np.zeros(3, int)); v = (R[1]@u.c)*e[0]-(R[0]@u.c)*e[1]; vt = np.einsum('qdl,d->ql', tr_.at(ref, X), e); f = lambda v: 2/3*g*(v[1]-(v[0]+v[2])/2)/(1-.04**0*(1-.9216)); a, b = f(v), f(vt); d = dict(task=t, names=r.names, leak=a.tolist(), judge=b.tolist()); print(t, ' '.join('%s %.2e/%.2e' % z for z in zip(r.names, a, b)), flush=True); out.write(json.dumps(d)+'\n')
