"""slow.py: pushes for unit speeds in slow flow near the floor.  python slow.py OUT.json H corner:45 corner:30 disc ... [mu=1]: gaps .1 .01 .003 .001 .0001"""
import sys, json, numpy as np
import form as fo, step as st
GAPS = (.1, .03, .01, .003, .001, .0001)
def main(a):
    out, H = a[0], float(a[1]); mu = 1.; R = {}
    for w in a[2:]:
        if w.startswith('mu='): mu = float(w[3:]); continue
        k, _, z = w.partition(':'); ang = np.radians(float(z)) if z else .3; F = fo.Form((8, 6), [dict(R=.8) if k == 'disc' else dict(box=[1.2, 1.2])], 1., mu, level=H/.25); R[w] = []
        for g in GAPS:
            P = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*.6; low = .8 if k == 'disc' else -(np.sin(ang)*P[:, 0]+np.cos(ang)*P[:, 1]).min(); c = F.place([4.03, low+g, ang]); pc = F.pieces(c); K = (F.sums(c, pc, 3)[1]+F.eps*F.weakm(c)[1]).tocsr(); x, r = st.told_solve(K, np.zeros((F.n, 3)), F.told, np.eye(3), True); R[w].append([g]+r.ravel().tolist()); print(w, g, np.diag(r), len(pc[1]), flush=True)
            json.dump(dict(args=a, n=F.n, R=R), open(out, 'w'))
main(sys.argv[1:])
