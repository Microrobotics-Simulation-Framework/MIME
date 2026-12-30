"""pair.py NRING LEV PRESS FORM CS [places]: the sheet's PAIR (radius .8, gap .0008, room 8 x 6), 13 places, REST and FLAGSHIP, one step from rest"""
import sys, json, os
from gv import *
n, lev, pr = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; fo, cs = sys.argv[4], [float(z) for z in sys.argv[5].split(',')]; ref = json.load(open('pairref.json')); R0, G = .8, .0008; N = np.array([-1., 1])/2**.5; Tn = np.array([1., 1])/2**.5; a = np.array(ref['C0'])-N*(R0+G/2)*.75; sel = [int(z) for z in sys.argv[6].split(',')] if len(sys.argv) > 6 else range(13)
ax = lambda L: bis(np.sort(np.r_[np.linspace(0, L, int(round(L/.2))+1), .025, .08, L-.08, L-.025]), lev); os.makedirs('out', exist_ok=True)
for i in sel:
  q = ref['q'][i]; g = np.random.default_rng(5)
  for k in range(int(os.environ.get('TURNS', 1))):
    u = g.uniform(size=2)*2*PI/n*(k > 0); A = Disc(a, R0, n, R0*bis(KN, lev), .1+u[0], start=.08); B = Disc(a+N*(2*R0+G)+Tn*q, R0, n, R0*bis(KN, lev), .2+u[1], start=.08); F = Flow(A, B, Room(ax(8.), ax(6.)), fo, 'cubic', press=pr)
    for c in cs:
      d = dict(form=fo, c=c, n=n, lev=lev, press=pr, q=q, k=k)
      for p, s in (('REST', 0.), ('FLAGSHIP', 2000.)):
          X = F.solve(s, c)['R']; f = dict(slide=X[3:5, 3:5]@Tn, press=X[3:5, 3:5]@N, turn=X[5:6, 5]); d[p] = {k: round(100*float(np.linalg.norm(v-ref[p+' '+k][i])/np.linalg.norm(ref[p+' '+k][i])), 4) for k, v in f.items()}; d[p]['sign'] = float(np.sign(f['press']@N-np.array(ref[p+' press'][i])@N))
      print(json.dumps(d), flush=True); open('out/pair.jsonl', 'a').write(json.dumps(d)+'\n')
