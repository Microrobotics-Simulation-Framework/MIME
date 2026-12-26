"""Steps of the discrete energy exactly where a lattice node crosses the circle.
Usage: python ev.py ARM NCELL SIGMA OUT [THETA [RADIUS]]
For every crossing at pose q* in (0, 1): solves at q* + e * (-3, -1, 1, 3) with e = 1e-5 and at q* -+ 1e-7; step = change across the crossing less the mean change of the two neighbouring intervals."""
import sys, json, math
import numpy as np
import kx


def crossings(n, th):
    h = kx.LBOX / n; d = np.array([math.cos(th), math.sin(th)]); out = []
    for i in range(n + 1):
        for j in range(n + 1):
            r = np.array([i * h, j * h]) - kx.C0; b = r @ d; disc = b * b - (r @ r - kx.RAD ** 2)
            if disc <= 0: continue
            for sgn in (-1, 1):
                q = b + sgn * math.sqrt(disc)
                if 0 < q < 1: out.append((q, i, j, 'leaves' if sgn > 0 else 'enters'))
    return sorted(out)


def main():
    arm, n, sig, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; th = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
    if len(sys.argv) > 6: kx.RAD = float(sys.argv[6])
    if len(sys.argv) > 7: kx.GAM = float(sys.argv[7])
    if len(sys.argv) > 8: kx.WPLAIN = sys.argv[8] == 'plain'
    e = 1e-5; f = 1e-7; res = []
    ev = crossings(n, th); gaps = np.diff([q for q, *_ in ev]) if len(ev) > 1 else np.array([1.])
    for q, i, j, way in ev:
        R = {x: kx.solve(arm, n, sig, q + x, 16, 8, th) for x in (-3 * e, -e, -f, f, e, 3 * e)}; o = dict(q=q, node=[i, j], way=way, rows=[R[-e].get('rows', 0), R[e].get('rows', 0)], alive=[R[-e]['alive'], R[e]['alive']], s_last=min(r.get('s_last', 1) for r in R.values()), dropped=max(r['dropped'] for r in R.values()))
        for k in 'KSm':
            sl = ((R[-e][k] - R[-3 * e][k]) + (R[3 * e][k] - R[e][k])) / (4 * e); o[k] = R[-e][k]; o['step_' + k] = (R[e][k] - R[-e][k] - sl * 2 * e) / abs(R[-e][k]); o['step7_' + k] = (R[f][k] - R[-f][k] - sl * 2 * f) / abs(R[-e][k])
        o['kink_S'] = ((R[3 * e]['S'] - R[e]['S']) - (R[-e]['S'] - R[-3 * e]['S'])) / (2 * e) / abs(R[-e]['S']); o['slope_S'] = ((R[-e]['S'] - R[-3 * e]['S']) + (R[3 * e]['S'] - R[e]['S'])) / (4 * e) / abs(R[-e]['S'])
        res.append(o); print(arm, n, sig, 'q %.6f node %d %d %s rows %d -> %d alive %d -> %d  step S %.3e (%.3e)  K %.3e  m %.3e  s_last %.1e kink %.3e slope %.3e' % (q, i, j, way, *o['rows'], *o['alive'], o['step_S'], o['step7_S'], o['step_K'], o['step_m'], o['s_last'], o['kink_S'], o['slope_S']), flush=True)
    json.dump(dict(arm=arm, n=n, sig=sig, th=th, closest=float(gaps.min()), ev=res), open(out, 'w'))


if __name__ == '__main__':
    main()
