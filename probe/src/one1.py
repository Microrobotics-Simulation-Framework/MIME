"""one1.py SCENE a q1,q2,.. key=value: one step from rest, all forces for unit motions (J), at places along the scene's path; json to out/"""
import sys, json, os, numpy as np, multi as m, go
from multi import held
def main(name, a, Q, o):
    m.HDEG = int(o.pop('deg', 3)); m.KF = int(o.pop('KF', 11)); m.SLOPE = int(o.pop('slope', 1)); m.FAN = int(o.pop('FAN', 11)); tag = o.pop('out', 'one'); r = []
    for q in Q: s, pose, _, _ = go.scene(name, dict(o, q=q)); J = held(s, pose(0.), a); r.append(dict(q=q, J=J.tolist(), n=s.nun, pts=sum(s.npt), per=s.per_point)); os.makedirs('out', exist_ok=True); json.dump(r, open('out/%s.json' % tag, 'w'))
    return r
if __name__ == '__main__':
    for r in main(sys.argv[1], float(sys.argv[2]), [float(v) for v in sys.argv[3].split(',')], dict(v.split('=') for v in sys.argv[4:])): print(r['q'], r['n'], r['pts'], np.diag(r['J']).round(4).tolist())
