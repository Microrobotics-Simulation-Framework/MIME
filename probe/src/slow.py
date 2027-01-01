"""slow.py: pushes for unit speeds in slow flow near the floor.  python slow.py OUT.json H corner:45 corner:30 disc ... [mu=1]: gaps .1 .01 .003 .001 .0001"""
import sys, json, numpy as np
import form as fm, step as st
GAPS = (.1, .03, .01, .003, .001, .0001)
def main(a):
    out, H = a[0], float(a[1]); mu = 1.; R = {}
    for w in a[2:]:
        if w.startswith('mu='): mu = float(w[3:]); continue
        k, _, z = w.partition(':'); W = (8, 6); b = fm.disc(.8, H) if k == 'disc' else fm.straight(fm.box(1.2, 1.2), H); ang = np.radians(float(z)) if z else .3; F = fm.Form([fm.room(*W, H/2, .6, H, 1., .5), b], mu, 1., 2.5e-6*(H/.25)); R[w] = []
        for g in GAPS:
            P = fm.box(1.2, 1.2); low = .8 if k == 'disc' else -(np.sin(ang)*P[:, 0]+np.cos(ang)*P[:, 1]).min(); v = np.array([4.03, low+g, ang]); p = F.pieces(v); K = (F.mats(p)[1]+F.weak(v)[1]).tocsr(); t = F.zd[1, 1:]; fr = np.setdiff1d(np.arange(F.n), t); Y = np.zeros((F.n, 3)); Y[t] = np.eye(3); D = st.Direct(K[fr][:, fr].tocsr(), True); Y[fr] = D(-K[fr][:, t].toarray()); D.free(); r = (K@Y)[t]; R[w].append([g]+r.ravel().tolist()); print(w, g, np.diag(r), len(p['X']), flush=True)
            json.dump(dict(args=a, n=F.n, R=R), open(out, 'w'))
main(sys.argv[1:])
