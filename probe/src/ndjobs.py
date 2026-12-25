"""jobs of the lift check: the squeezed film with the rule's levels and with capped levels, two shares side by side."""
import jobs as J0
G = (.1, .01, 1e-3, 1e-4, 1e-6); POSES = (J0.GEN[0], J0.GEN[1], J0.OLD[0])
def J(tag, g, p, lift, **kw): return dict(J0.J(tag, 'cyl', g, p, 'W', **kw), lift=lift)
def rule(): return [J('rule', g, p, l) for g in G for p in POSES for l in (0., 1.)]
def cap(): return [J('cap', 1e-3, p, l, K_max=k) for p in POSES[:2] for k in (5, 3) for l in (0., 1.)]
def plant(): return [dict(J('plant', g, POSES[0], 1.), plant=.99) for g in (.01, 1e-3, 1e-4)]
def smoke(): return [J('smoke', .01, POSES[0], l) for l in (0., 1.)]
SETS = dict(rule=rule, cap=cap, plant=plant, smoke=smoke)
