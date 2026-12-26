"""Sealed thin wall (E1) and a fin's tip crossing a lattice line (E4): row kinds side by side. Usage: python e.py e1|e4 OUT [NCELL] [CENTER]"""
import json, sys, numpy as np, za
NC = int(sys.argv[3]) if len(sys.argv) > 3 else 16; CEN = int(sys.argv[4]) if len(sys.argv) > 4 else 0
H = 1. / NC
def run(c, kinds):
    r = {}
    for k in kinds:
        cc = dict(c, kinds=[k]);
        if k != 'VS': cc.pop('thin', None)
        r[k] = za.run(cc)[k]
    return r
def e1(K=('PB', 'V', 'VC', 'VS')):
    out = []
    for t in (0.1, 0.5):
        for off in (0.0, 0.3, 0.5):
            xc = (NC // 2 + off) * H
            c = dict(nx=NC, ny=NC, h=H, center=CEN, bodies=[[xc - t * H / 2, xc + t * H / 2, -1, 2], [0.2, xc - (t / 2 + 1) * H, 0.3, 0.6], [xc + (t / 2 + 1) * H, 0.8, 0.3, 0.6]], U=[[0, 0, 1, 0, 0, 0]], q=6, sub=2, thin=[0])
            r = run(c, K); rec = dict(t=t, off=off); s = 't %.1f off %.1f |' % (t, off)
            for k in K:
                R = np.array(r[k]['R']); rec[k] = dict(cross=R[4, 2] / R[2, 2], self=R[2, 2], rows=r[k]['m'], nu=r[k]['nu'], leak=r[k]['diag'][0]['net'][1] / 0.3)
                s += ' %s cross %9.2e self %.5g leak %8.1e rows %d nu %d |' % (k, rec[k]['cross'], R[2, 2], rec[k]['leak'], r[k]['m'], r[k]['nu'])
            out.append(rec); print(s, flush=True)
    return out
def e4(K=('PB', 'V', 'VC', 'VS')):
    out = []
    for d in (1e-2, 1e-4, 1e-6, 1e-8):
        vals = {}
        for sg in (+1, -1):
            c = dict(nx=NC, ny=NC, h=H, center=CEN, bodies=[[(NC // 2 + .2) * H, (NC // 2 + .7) * H, -1, (3 * NC // 8 + sg * d) * H], [0.2, 0.44, 0.2, 0.5]], U=[[0, 0, 1, 0]], q=6, sub=2, thin=[0])
            r = run(c, K); vals[sg] = {k: (r[k]['R'][2][2], r[k]['m']) for k in K}
        rec = dict(d=d); s = 'd %.0e |' % d
        for k in K:
            j = (vals[1][k][0] - vals[-1][k][0]) / vals[1][k][0]; rec[k] = dict(jump=j, rows=(vals[-1][k][1], vals[1][k][1]), val=vals[1][k][0])
            s += ' %s jump %10.3e rows %d>%d val %.6g |' % (k, j, vals[-1][k][1], vals[1][k][1], vals[1][k][0])
        out.append(rec); print(s, flush=True)
    return out
if __name__ == '__main__':
    json.dump(dict(e1=e1, e4=e4)[sys.argv[1]](), open(sys.argv[2], 'w'))
