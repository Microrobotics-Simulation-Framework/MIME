"""Jumps against the truth: python kick.py OUT kind:n ...  Error in % of the power at each pose; kick = |second difference| of that error"""
import sys, json, time
import calm
from look import *
def path(k, z):
    if k == 'fold': c = 1.2+.365*(z+1)/2; sc = FScene([Foot(boxshape(4., .5), Bend((4.2, 3.05), .2+.5*z, c), 100., seg=.08)]); sc.ends = 1; return sc
    if k == 'rfloor': return FScene([Foot(sh_.rotor(), Rigid((4.2, 1.36), .6*z), 100.)])
    return calm.path(k, z)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        k, n = t.split(':'); E = []; s0 = time.time()
        for z in np.linspace(-1, 1, int(n)): sc = path(k, z); W = [b.world() for b in sc.b]; L = ld(sc); ref, own = truths('', sc, W, L); sc.assemble(*pts(sc, W, 5), L).solve(); e, a, b = pct(sc.P, ref.P); E.append(np.r_[e, a, b])
        E = np.array(E); r = dict(task=t, worst=np.abs(E).max(0).round(2).tolist(), kick=np.abs(np.diff(E, 2, axis=0)).max(0).round(3).tolist(), E=E.round(4).tolist(), sec=round(time.time()-s0)); print(json.dumps({a: b for a, b in r.items() if a != 'E'}), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
