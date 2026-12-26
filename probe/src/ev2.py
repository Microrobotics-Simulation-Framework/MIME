"""As ev.py with a tighter cut of dependent rows and three windows: is a step a jump or a narrow ramp?
Usage: python ev2.py ARM NCELL SIGMA OUT RCUT NX NY"""
import sys, json, math
import numpy as np
import kx, ev


def main():
    arm, n, sig, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; kx.RCUT = float(sys.argv[5]); nx, ny = int(sys.argv[6]), int(sys.argv[7]); th = 0.3; res = []
    for q, i, j, way in ev.crossings(n, th):
        o = dict(q=q, node=[i, j], way=way)
        for e in (1e-5, 1e-6, 1e-7):
            R = {x: kx.solve(arm, n, sig, q + x, nx, ny, th) for x in (-3 * e, -e, e, 3 * e)}; sl = ((R[-e]['S'] - R[-3 * e]['S']) + (R[3 * e]['S'] - R[e]['S'])) / (4 * e)
            o['%g' % e] = dict(step=(R[e]['S'] - R[-e]['S'] - sl * 2 * e) / abs(R[-e]['S']), rows=[R[-e]['rows'], R[e]['rows']], rank=[R[-e]['rank'], R[e]['rank']], s_last=min(r['s_last'] for r in R.values()), s_next=max(r['s_next'] for r in R.values()), dropped=max(r['dropped'] for r in R.values()))
        res.append(o); print(arm, n, 'q %.6f %s' % (q, way), ' | '.join('%s: step %.3e rank %d -> %d (rows %d -> %d) s_last %.1e s_next %.1e' % (k, v['step'], *v['rank'], *v['rows'], v['s_last'], v['s_next']) for k, v in o.items() if k[0] == '1'), flush=True)
    json.dump(dict(arm=arm, n=n, sig=sig, rcut=kx.RCUT, nx=nx, ny=ny, ev=res), open(out, 'w'))


if __name__ == '__main__':
    main()
