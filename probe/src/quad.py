"""how few integration points: change of the resistance (worst motion) against a fine rule. zl = shapes V13, version N; P = velocity form of rim.py"""
import sys, json, math, itertools, time
import numpy as np
import zl, rim
from err0 import err
def main(form, kind, g, h, th, sh, out, rules):
    th = math.radians(th); gap = min(g, h) if kind != 'far' else .3
    def one(nq, cq, small, beta, maxw):
        if form == 'P':
            rim.GX, rim.GW = zl.gl(nq); rim.NQ = nq; box = [0]
            rim.points = lambda A: zl.points(A, nq, beta, gap)
            r = rim.run(kind, g, h, th, sh, ['Pb'], cq, small); q = r['res']['Pb']; return np.array(q['R']) if 'R' in q else None, r['pts']
        zl.BETA = beta; zl.MAXW = maxw; Z = zl.assemble(kind, g, h, th, sh, 'N', nq, cq, small); return {f'{L} {t:g}': zl.solve(Z, zl.LISTS[L], t)[0] for L in ('V10', 'V13') for t in (1e-12, 1e-10, 1e-8)}, Z['pts'], Z['cells']
    f = one(10, 1., 1e-2, 0., .5); ce = f[2] if len(f) > 2 else 0
    for r in rules:
        try:
            R, p = one(*r)[:2]; e = {'P': err(R, f[0])} if form == 'P' else {k: err(v, f[0][k[:3] + ' 1e-12']) for k, v in R.items()}
        except Exception as ex: e = repr(ex)[:80]; p = 0
        o = dict(form=form, kind=kind, g=g, h=h, rule=r, pts=p, cells=ce, e=e, fine=f[1]); out.write(json.dumps(o) + '\n'); out.flush()
RULES = [(q, c, s, b, m) for q in (4, 5, 6, 7, 8) for c in (1., 2., 3.) for s in (.1, .3) for b in (0., 1., 2.) for m in (.5, 1.)]
if __name__ == '__main__':
    out = open('quad.jsonl', 'a') if len(sys.argv) < 4 else sys.stdout
    for c in sys.argv[1].split(','):
        kind, g, h = c.split(':')
        for f in sys.argv[2].split(','): main(f, kind, float(g), float(h), 25, (.37, .21), out, RULES if len(sys.argv) < 4 else [(6, 1., .01, 0., .5), (4, 1., .1, 0., .5), (4, 2., .1, 1., 1.)])
