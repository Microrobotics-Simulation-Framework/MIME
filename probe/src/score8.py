"""score8.py: judge a form in the plane.
python score8.py FORM.py scenes/slot-1.json [more scenes ...] [cell=1/.5] [own=1/.67/.5] [lift=1/10/.1] [out=res.jsonl] [any=key passed on to the form]
FORM.py has solve(scene, cell, **options) -> dict (IFACE.md). The reference is refs/<scene>.npz, else it stops."""
import sys, os, json, time, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scene8 import Scene
LINES = {1.: (5., 10.), .5: (2.5, 5.)}             # worst single load, worst mixture, in %
def sym(P): P = np.asarray(P, float); return (P+P.T)/2
def mixtures(P, Q):                                # least and most of P over Q over all mixtures of the loads, %; mixtures weaker than 1e-7 of the strongest left out
    d = 1/np.sqrt(np.diag(Q)); w, V = np.linalg.eigh(sym(Q)*d*d[:, None]); k = w > 1e-7*w.max(); V = V[:, k]/np.sqrt(w[k]); e = 100*np.linalg.eigvalsh(V.T@(sym(P)*d*d[:, None])@V)-100; return float(e[0]), float(e[-1])
def held(S, P):                                    # force and torque that hold body 0 at its given speed V = (x, y, turn), with the old flow
    h = S.hold; b = S.bodies[h['body']]; i = [S.names.index(n) for n in h['loads']]; o = S.names.index('old'); k = b.J/b.area; v = np.array(h['V'], float)*[1, 1, k]; f = np.linalg.solve(sym(P)[np.ix_(i, i)], v-sym(P)[i, o]); return np.array([f[0], f[1], f[2]*k])
def compare(S, P, Q):
    """-> single loads %, mixtures (least, most) %, worst of each; for scenes with an old flow the error of the holding force or torque counts as the single load"""
    m = [j for j, l in enumerate(S.loads) if l.get('main', True) and l['name'] != 'old']; t = [j for j, l in enumerate(S.loads) if not l.get('main', True)]; q = [j for j in m if S.loads[j].get('mix', True)]; e = 100*np.diag(P)/np.diag(Q)-100; r = dict(single={S.names[j]: round(float(e[j]), 2) for j in m}, mix=[round(z, 2) for z in mixtures(sym(P)[np.ix_(q, q)], sym(Q)[np.ix_(q, q)])])
    if t: r['told'] = {S.names[j]: round(float(e[j]), 2) for j in t}
    r['worst'] = max((abs(v) for v in r['single'].values()), default=0.); r['worst_mix'] = max(abs(v) for v in r['mix'])
    if S.hold: a, b = held(S, P), held(S, Q); j = [2] if S.hold['read'] == 'torque' else [0, 1]; V = np.array(S.hold['V'], float); s = np.linalg.norm(b[j]); r['hold'] = round(float(100*((a-b)@V)/(b@V)), 2); r['hold_vector'] = round(float(100*np.linalg.norm((a-b)[j])/s), 2); r['worst'] = max(r['worst'], r['hold_vector'])
    return r
def refer(S, d=None):
    f = os.path.join(d or os.path.join(HERE, 'refs'), S.name+'.npz'); z = np.load(f); own = compare(S, z['P0'], z['P']); return z, own
def verdict(r, own, cell):
    a, b = LINES.get(cell, (5., 10.)); ok = own['worst'] <= a/5 and own['worst_mix'] <= b/5; miss = r['worst'] > a or r['worst_mix'] > b; return ('MISS' if miss else 'pass') if ok else 'not judged'
def closing(S, at):                                # told beside, films only: mean closing speed between two lines across the film for each 'press'
    c = S.d.get('cross')
    if not c or at is None: return None
    x, w = np.polynomial.legendre.leggauss(8); o = {}
    for q in c:
        f = []
        for a, b in q['lines']: a, b = np.array(a), np.array(b); g = np.hypot(*(b-a)); n = (b-a)/g; u = np.asarray(at(a+(b-a)*(x[:, None]+1)/2)); f.append(g*(w/2)@np.einsum('qdl,d->ql', u, [n[1], -n[0]]))
        j = S.names.index(q['load']); o[q['load']] = float('%.4g' % ((f[1]-f[0])[j]/q['way']))
    return o
def ratio(c, z): return None if c is None or 'close' not in z else {k: round(v/t, 3) for (k, v), t in zip(c.items(), z['close'])}
def main(form, files, o):
    s = importlib.util.spec_from_file_location('form', form); F = importlib.util.module_from_spec(s); sys.path.insert(0, os.path.dirname(os.path.abspath(form))); s.loader.exec_module(F); out = o.pop('out', None); cells = [float(v) for v in o.pop('cell', '1').split('/')]; lifts = [float(v) for v in o.pop('lift', '1').split('/')]; owns = [float(v) for v in o.pop('own', '1').split('/')]; opt0 = {k: float(v) for k, v in o.items()}
    for f in files:
        S = Scene(f); z, own = refer(S); first = {}
        for h, g, l in [(h, g, l) for h in cells for g in owns for l in lifts]:
            opt = dict(opt0, own=g, lift=l)
            t = time.time()
            try: r = F.solve(S, h, **opt); c = compare(S, r['P'], z['P']); d = dict(scene=S.name, cell=h, opt_own=opt.get('own', 1.), lift=opt.get('lift', 1.), opt=opt, verdict=verdict(c, own, h), **c, own=[own['worst'], own['worst_mix']], **{k: r.get(k) for k in ('n', 'pts', 'steps', 'stored', 't_setup', 't_solve', 'warn')}, closing_over_true=ratio(closing(S, r.get('at')), z), sec=round(time.time()-t, 1)); first.setdefault((h, g), np.diag(np.asarray(r['P'], float))); d['moved_by_lift'] = None if l == lifts[0] else round(float(np.nanmax(abs(100*np.diag(np.asarray(r['P'], float))/first[h, g]-100))), 3)
            except Exception as ex: import traceback; traceback.print_exc(); d = dict(scene=S.name, cell=h, opt_own=opt.get('own', 1.), lift=opt.get('lift', 1.), opt=opt, verdict='MISS', failed=repr(ex)[:300])
            print(json.dumps(d), flush=True)
            if out: open(out, 'a').write(json.dumps(d)+'\n')
if __name__ == '__main__': a = sys.argv[1:]; main(a[0], [v for v in a[1:] if v.endswith('.json')], dict(v.split('=', 1) for v in a[1:] if '=' in v))
