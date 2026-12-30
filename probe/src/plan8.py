"""plan8.py ARMFILE N SCENE.json ...: shares scenes out over N arms for ref8.py, dense ones first and apart (for a scorer's draw: launch with go.sh)"""
import sys, json
f = sys.argv[3:]; w = lambda p: {'dense': 30., 'film': 3.}.get(json.load(open(p))['kind'], 2.)
A = [[0., []] for _ in range(int(sys.argv[2]))]
for p in sorted(f, key=lambda p: -w(p)): a = min(A, key=lambda a: a[0]); a[0] += w(p); a[1].append(p)
open(sys.argv[1], 'w').write('\n'.join('p%d: python -W ignore ref8.py %s' % (i, ' '.join('scenes/'+p.split('/')[-1] for p in a[1])) for i, a in enumerate(A) if a[1])+'\n')
