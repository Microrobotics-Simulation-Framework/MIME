"""python scan.py out.jsonl "form gap param h lo hi n" / ..   drag along a line of shapes (form FE: fitted mesh)"""
import sys, json, numpy as np, slope
fo = open(sys.argv[1], 'a')
for l in ' '.join(sys.argv[2:]).split('/'):
    f, gap, par, h, lo, hi, n = l.split(); gap, h = float(gap), float(h); X = np.linspace(float(lo), float(hi), int(n)); o = []
    for s in X:
        V = slope.body(gap, par, s)
        if f == 'FE':
            import fe; D = fe.FE(dict(kind='rig', V=V, gap=gap), .2*h, h).solve().J
        else: D = slope.F[f](V, h, (.13, .27)).solve().D
        o.append(float(D))
    r = dict(form=f, gap=gap, par=par, h=h, x=X.tolist(), D=o); print(json.dumps(r), flush=True); fo.write(json.dumps(r)+'\n'); fo.flush()
