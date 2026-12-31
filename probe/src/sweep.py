"""run a list of cases: python sweep.py OUT '{"common":...}' '{"case1":...}' ... ; writes a json list"""
import sys, json, sph3
out, common = sys.argv[1], json.loads(sys.argv[2])
res = []
for s in sys.argv[3:]:
    kw = dict(common); kw.update(json.loads(s))
    r = sph3.run(**kw)
    if not kw.get('keepspec'):
        r.pop('eig_small', None)
    res.append(r)
    print(s, [r['resist_energy'][i][i] for i in range(3)], r['resist_energy'][1][2], r['cg_steps'], r['jump'], r['time_assemble'], r['time_solve'], flush=True)
    json.dump(res, open(out, 'w'))
