"""jnw.py: the two frozen builds of the round, through their own doors, on this judge's scenes. F = N (FADEcut, two.py) or W (FADE-W1, fade9.py).
python jnw.py march F NAME OUT cell=1 dt=.05 [hard=1] [T=] [fault=1] | slide F NAME OUT cell=1 dense=1 [n=16] | zoom F NAME OUT a= b= | grad F NAME OUT q=.31"""
import sys, json, math, time, resource, numpy as np
import scene8, jscn, jsw
def make(F, d, cell, dt, room):
    if F == 'N':
        from run9 import form; k = dict(rho=d['rho'], rb=0.) if dt else {}; return form('disc', cell, L=room, R=d['R'], **k) if 'R' in d else form('box', cell, L=room, box=(d['A'], d['H']), **k)
    import fade9; return fade9.Form(dict(R=d['R']) if 'R' in d else dict(box=(d['A'], d['H'])), room, d['rho']/(dt or .05), c=cell)
RES = []
def watched(fix=0):
    """FADEcut's direct solves, each with its residual written down; fix=1: repeated correction, and row exchange where that doesn't bring it under 1e-9"""
    import two, scipy.sparse as sp, scipy.sparse.linalg as sla; plain = two.factor
    def factor(A, sym=True):
        go = plain(A, sym); g = np.real(A.diagonal()); k = np.flatnonzero(g > 0); B = A[k][:, k].tocsr(); d = g[k]**-.5; S = (sp.diags(d)@B@sp.diags(d)).tocsr()
        def f(b):
            x = go(b); r = lambda x: d*b[k]-S@(x[k]/d); n = max(np.linalg.norm(d*b[k]), 1e-300); e = np.linalg.norm(r(x))/n
            if fix:
                for _ in range(4):
                    c = np.zeros_like(x); c[k] = r(x)/d; y = x+go(c); e2 = np.linalg.norm(r(y))/n
                    if e2 < e: x, e = y, e2
                if e > 1e-9: y = np.zeros_like(x); y[k] = d*sla.splu(S.tocsc(), diag_pivot_thresh=1.).solve(d*b[k]); e2 = np.linalg.norm(r(y))/n; x, e = (y, e2) if e2 < e else (x, e)
            RES.append((bool(sym), float(e))); return x
        return f
    two.factor = factor; two.solve = lambda A, b: factor(A)(b)
def march(F, d, out, cell, dt, T=None, fault=0, fix=0, first=None):
    if F == 'N': watched(fix)
    m = jscn.march(d); room = tuple(int(v) for v in m['room']); T = T or m['T']; t0 = time.time(); s = make(F, d, cell, dt, room) if F != 'V' else None
    if F == 'N':
        from two import march; O = march(s, dt, T, m['pose'], m['rate'], fault='skew' if fault else None); R = [dict(t=o['t'], F=np.asarray(o['F']).tolist(), E=o['E'], W=o['W'], D=o['D'], H=o['handed'], own=o['book'], loss1=o['loss1'], loss2=o['loss2'], n=o['n'], ev=o['born']+o['dropped'], pts=o['pts'], pp=36, steps=None, warn=[]) for o in O]
    elif F == 'V':
        import api; bd, rm = api.make('star', cell, L=room, outline=d['P'], first=first) if 'P' in d else api.make('disc', cell, L=room, R=d['R'], first=first) if 'R' in d else api.make('box', cell, L=room, box=(d['A'], d['H']), first=first); O = api.told(bd, rm, d['rho'], dt, T, m['pose'], m['rate']); num = lambda v: float(v) if np.ndim(v) == 0 else np.asarray(v, float).tolist(); keep = {}
        R = [dict(t=float(o['t']), F=np.asarray(o['F'], float).tolist(), E=float(o['E']), W=float(o['W']), D=float(o['D']), H=float(o['handed']), own=None, loss1=0., loss2=0., n=int(o['n']), ev=0, pts=0, pp=None, steps=int(np.sum(o.get('again', 0))), div=num(o.get('div', 0)), warn=[]) for o in O]
    else:
        import fade9; O = fade9.march(s, dict(pose=m['pose'], rate=m['rate']), dt, d['rho'], T, plain=bool(fault)); R = [dict(t=o[0], F=o[4:7].tolist(), E=o[7], W=o[8], D=o[9], H=o[10], own=None, loss1=0., loss2=o[11], n=int(o[13]), ev=0, pts=int(o[14]), pp=36, steps=None, warn=[]) for o in O]
    json.dump(dict(form=F, d=d, dt=dt, cell=cell, fault=fault, rule=0, rows=R, fix=fix, res=[max([e for a, e in RES if a == b], default=None) for b in (True, False)], res_all=[e for _, e in RES][:4000], sec=time.time()-t0), open(out, 'w')); i = [k for k in range(len(R)) if abs(R[k]['t']/.1-round(R[k]['t']/.1)) < 1e-6]; print(F, out, 't F', [(round(R[k]['t'], 3), np.round(R[k]['F'], 3).tolist()) for k in i[::max(1, len(i)//8)]], 'n', R[-1]['n'], 'worst rest of the solves, even %s uneven %s' % tuple(None if not [1 for a, e in RES if a == b] else '%.0e' % max(e for a, e in RES if a == b) for b in (True, False)), 'sec %.0f' % (time.time()-t0), '%.1f GiB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
def main():
    k, F, name, out = sys.argv[1:5]; o = {a: float(b) for a, b in (v.split('=') for v in sys.argv[5:])}; hard = int(o.pop('hard', 0)); cell = o.pop('cell', 1.)
    if k == 'march': return march(F, jscn.load(name, hard), out, cell, o.pop('dt', .05), **o)
    d = jscn.load(name, hard); s = make(F, d, cell, 0, (8, 6)) if F != 'V' else None; e = np.array([math.cos(d['way']), math.sin(d['way'])]); R = []; den = int(o.get('dense', 1)); al = d['rho']/.05 if den else 0.
    def val(q, V=None):                            # one step; q may carry an imaginary part (exact slope)
        c = np.array([d['c'][0]+q*e[0], d['c'][1]+q*e[1], d['th']]); r = np.real(q); old = jsw.scene(name, float(r), 1, hard).old if den else None
        if F == 'V':
            import api; bd, rm = api.make('disc', cell, R=d['R']) if 'R' in d else api.make('box', cell, box=(d['A'], d['H'])); f = lambda v, w: np.asarray(api.held(bd, rm, tuple(c), al, v, w)); v = f([*e, 0.], old) if den else np.stack([f(np.eye(3)[j], None) for j in range(3)], 1); k = api.held.counts; return v, dict(n=int(k['unknowns']), pts=int(k['points']))
        if F == 'N':
            from two import held; f = lambda v, w: held(s, c, al, v, w); v = f([*e, 0.], old) if den else np.stack([f(np.eye(3)[j], None) for j in range(3)], 1); return v, dict(n=s.nun, pts=int(sum(s.npt)))
        import fade9; z = fade9.one(s, np.real(c), al, old=old, V=(*e, 0.), slope=np.iscomplexobj(q)); v = z['old'] if den else z['R']; v = v+1e-30j*sum(z['dR'][i]*e[i] for i in (0, 1)) if np.iscomplexobj(q) and not den else v; return v, dict(n=z['n'], pts=int(z['points']))
    def put(q, mode): v, c = val(q); v = np.asarray(v); R.append(dict(form=F, scene=name, cell=cell, hard=hard, mode='form' if mode == 'slide' else mode, dense=den, q=float(np.real(q)), v=np.real(v).tolist(), im=(np.imag(v)/1e-30).tolist() if np.iscomplexobj(q) else None, warn=[], steps=None, **c)); json.dump(R, open(out, 'w')); return np.real(v) if den else np.diag(np.real(v))
    nn = np.linalg.norm
    if k == 'slide':
        n = int(o.get('n', 16)); Q = np.arange(n)/n; V = [put(q, k)[:2] for q in Q]; j = np.array([nn(V[i+1]-V[i]-(V[i+2]-V[i-1]-V[i+1]+V[i])/2) for i in range(1, n-2)]); i = int(j.argmax())+1; A, B = Q[i], Q[i+1]; FA, FB = put(A, 'zoom'), put(B, 'zoom'); first = nn(FB-FA)
        for _ in range(int(o.get('k', 14))): m = (A+B)/2; f = put(m, 'zoom'); A, B, FA, FB = (A, m, FA, f) if nn(f-FA) > nn(FB-f) else (m, B, f, FB)
        print(F, name, 'cell', cell, 'dense', den, 'largest step out of line %.2e, zoom: first %.2e left %.2e, of force' % (j.max()/nn(V[0]), first/nn(V[0]), nn(FB-FA)/nn(V[0])), 'n', sorted({r['n'] for r in R}), 'pts', min(r['pts'] for r in R), max(r['pts'] for r in R), flush=True)
    if k == 'hop':                                 # a jump J between two places shows as 3 J in the fourth difference; a smooth curve shows h^4
        n = int(o.get('n', 96)); Q = np.arange(n)/n; V = np.array([put(q, k)[:2] for q in Q]); f0 = nn(V[0]); d4 = V[:-4]-4*V[1:-3]+6*V[2:-2]-4*V[3:-1]+V[4:]; m = nn(d4, axis=1)/f0; best = []
        for i in sorted(np.argsort(-m)[:3]):
            for a in (i+1, i+2):
                A, B = Q[a], Q[a+1]; FA, FB = V[a], V[a+1]
                for _ in range(16):
                    h = (A+B)/2; f = put(h, 'zoom')[:2]; A, B, FA, FB = (A, h, FA, f) if nn(f-FA) > nn(FB-f) else (h, B, f, FB)
                best.append((round(float(A), 6), float('%.2e' % (nn(FB-FA)/f0))))
        print(F, name, 'cell', cell, 'dense', den, 'hop: largest fourth difference / 3 %.2e median %.2e, left after 16 halvings' % (m.max()/3, np.median(m)/3), best, 'n', sorted({r['n'] for r in R}), 'pts', min(r['pts'] for r in R), max(r['pts'] for r in R), flush=True)
    if k == 'grad':
        for q in (.03+np.arange(5)*.19 if 'q' not in o else [o['q']]):
            put(q, k); D = [(put(q+h, k)-put(q-h, k))/(2*h) for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)]; put(q+1e-30j if F != 'V' else q, k); im = np.array(R[-1]['im'] if F != 'V' else [0., 0., 0.] if den else np.zeros((3, 3))); im = im if den else np.diag(im); print(F, name, 'cell', cell, 'dense', den, 'q %.3f' % q, 'slopes', [np.round(v, 5).tolist() for v in D], 'own', np.round(im, 5).tolist() if not (den and F == 'W') else None, flush=True)
if __name__ == '__main__': main()
