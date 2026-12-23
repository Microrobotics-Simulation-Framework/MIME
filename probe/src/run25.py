"""BUILD25's one entry point.
python run25.py --cases FILE --case ID --pose OX OY ANGLE [--set name=value ...] --out FILE
FILE: a cases file written like ref25/cases25.py.  ANGLE in radians.  OUT gets {"case", "pose", "runs": [one record a motion]}.  Names for --set: h, scale (of every wanted size), K_max, rho, gamma, kappa, beta, qtol, ng, r, stop, dt, ... (model.OPT, soft.OPT, motion.OPT)."""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def load(path):
    import importlib.util as il; s = il.spec_from_file_location('cases_file', path); m = il.module_from_spec(s); s.loader.exec_module(m); return m
def run(mod, cid, pose, **kw):
    """-> list of records; which solver runs follows from the case's equations and its bodies' laws, never from its name"""
    import model; case = mod.CASES[cid]
    if case['eq'] == 'stokes' and all(b.get('kind', 'rigid') == 'rigid' for b in case['bodies']): R, _ = model.static(case, pose, **kw)
    elif case['eq'] == 'linear': import soft; R = soft.run(case, pose, mod, **kw)
    else: import motion; R = motion.run(case, pose, **kw)
    out = []
    for r in R:
        u = r.pop('_u', None); [r.pop(z) for z in [z for z in r if z[:2] == '_u']]
        if u is not None and 'slots' in case: r.update(mod.slot_flux(case, u))
        if u is not None and 'segments' in case: r['jump'] = mod.find_jump(case, u)
        out.append({'case': cid, **r})
    return out
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--cases', required=True); a.add_argument('--case', required=True); a.add_argument('--pose', nargs=3, type=float, required=True); a.add_argument('--set', nargs='*', default=[], action='extend'); a.add_argument('--out', required=True); a = a.parse_args(); kw = {}
    for z in a.set:
        k, v = z.split('=')
        try: v = float(v)
        except ValueError: pass
        kw[k] = v
    R = run(load(a.cases), a.case, tuple(a.pose), **kw); json.dump(dict(case=a.case, pose=a.pose, set=kw, runs=R), open(a.out, 'w'))
    for r in R: print(a.case, r.get('motion', ''), {k: v for k, v in r.items() if k in ('F', 'T', 'F1', 'T1', 'gap', 'levels', 'unknowns', 'iters', 'stop_reached', 'capped', 'seconds', 'jump') or k.startswith('Q_') or k == 'q_total'})
