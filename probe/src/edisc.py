"""disc over the floor against its reference: python edisc.py H [key=val]"""
import sys, json, numpy as np, near, scenes, vform
from hard import work
for z in sys.argv[2:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
REF = json.load(open('ref_disc.json')); F = near.FORMS['V']()
for g in (.3, .1, .03, .01, .003, .001):
    sc, P, off = scenes.FILM['disc'](g); Q = np.array(REF['%g' % g]['R']); R = work(F, sc, 1, float(sys.argv[1])); w = 100*(np.sort(np.linalg.eigvals(np.linalg.solve(Q, R)).real)[[0, -1]]-1); print('disc   h %s gap %-5g low %7.2f high %7.2f' % (sys.argv[1], g, *w), np.round(100*(np.diag(R)/np.diag(Q)-1), 2), F.info['points'], 'res %.0e' % F.info['res'], flush=True)
