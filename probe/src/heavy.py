"""the free disc at ratio 0.4999, each element its own volume, with a solid density other than the fluid's: python heavy.py OUT.json RHO_S CTL [STEPS]"""
import sys, json, cases, carry, cases25 as C
out, rho_s, ctl = sys.argv[1], float(sys.argv[2]), sys.argv[3]; c = cases.get('S6d.soft0.4999'); c['bodies'][0]['rho_s'] = rho_s
kw = dict(dt=.04, H=.5, group=0, log=10, threads=4, budget=3000)
if ctl != '0': kw['ctl'] = ctl
if len(sys.argv) > 4: kw['steps'] = int(sys.argv[4]); kw['threads'] = 1
r = carry.run(c, C.poses('S6d.soft0.4999')[0], **kw); r['case'] = 'S6d.soft0.4999 rho_s %g' % rho_s; json.dump(r, open(out, 'w')); print(r['stop'], r['steps'], r['seconds'], 's')
