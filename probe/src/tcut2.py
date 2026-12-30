"""which points matter? box in line, .5, impulsive start: sums = moved field's energy at the new points less the old energy, by points a piece (gp), points outside (gt), cuts at old lines"""
import numpy as np, rule, sys; from run9 import form
for gp, gt, old in ((5, 4, 'no'), (5, 8, 'no'), (8, 4, 'no'), (8, 8, 'no'), (12, 8, 'no'), (8, 8, 'all')):
    s = form('box', .5, L=(12, 12), rho=100., rb=0., tip=0., gp=gp, gt=gt); O = rule.march(s, .05, .15, lambda t: np.array([4.45 + t, 5.05, 0.]), lambda t: np.array([1., 0, 0]), old=old); print(gp, gt, old, ' | '.join('F %.5f sums %.2e' % (r['F'][0], r['sums']) for r in O), flush=True)
