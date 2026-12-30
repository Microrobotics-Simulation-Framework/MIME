"""jnw.py: the two frozen builds of the round, through their own doors, on this judge's scenes. F = N (FADEcut, two.py) or W (FADE-W1, fade9.py).
python jnw.py march F NAME OUT cell=1 dt=.05 [hard=1] [T=] [fault=1] | slide F NAME OUT cell=1 dense=1 [n=16] | zoom F NAME OUT a= b= | grad F NAME OUT q=.31"""
import sys, json, math, time, resource, numpy as np
import scene8, jscn, jsw
def make(F, d, cell, dt, room):
    if F == 'N':
        from run9 import form; k = dict(rho=d['rho'], rb=0.) if dt else {}; return form('disc', cell, L=room, R=d['R'], **k) if 'R' in d else form('box', cell, L=room, box=(d['A'], d['H']), **k)
    import fade9; return fade9.Form(dict(R=d['R']) if 'R' in d else dict(box=(d['A'], d['H'])), room, d['rho']/(dt or .05), c=cell)
def march(F, d, out, cell, dt, T=None, fault=0):
    m = jscn.march(d); room = tuple(int(v) for v in m['room']); s = make(F, d, cell, dt, room); T = T or m['T']; t0 = time.time()
    if F == 'N':
        from two import march; O = march(s, dt, T, m['pose'], m['rate'], fault='skew' if fault else None); R = [dict(t=o['t'], F=np.asarray(o['F']).tolist(), E=o['E'], W=o['W'], D=o['D'], H=o['handed'], own=o['book'], loss1=o['loss1'], loss2=o['loss2'], n=o['n'], ev=o['born']+o['dropped'], pts=o['pts'], pp=36, steps=None, warn=[]) for o in O]
    else:
        import fade9; O = fade9.march(s, dict(pose=m['pose'], rate=m['rate']), dt, d['rho'], T, plain=bool(fault)); R = [dict(t=o[0], F=o[4:7].tolist(), E=o[7], W=o[8], D=o[9], H=o[10], own=None, loss1=0., loss2=o[11], n=int(o[13]), ev=0, pts=int(o[14]), pp=36, steps=None, warn=[]) for o in O]
    json.dump(dict(form=F, d=d, dt=dt, cell=cell, fault=fault, rule=0, rows=R, sec=time.time()-t0), open(out, 'w')); i = [k for k in range(len(R)) if abs(R[k]['t']/.1-round(R[k]['t']/.1)) < 1e-6]; print(F, out, 't F', [(round(R[k]['t'], 3), np.round(R[k]['F'], 3).tolist()) for k in i[::max(1, len(i)//8)]], 'n', R[-1]['n'], 'sec %.0f' % (time.time()-t0), '%.1f GiB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
def main():
    k, F, name, out = sys.argv[1:5]; o = {a: float(b) for a, b in (v.split('=') for v in sys.argv[5:])}; hard = int(o.pop('hard', 0)); cell = o.pop('cell', 1.)
    if k == 'march': return march(F, jscn.load(name, hard), out, cell, o.pop('dt', .05), **o)
    d = jscn.load(name, hard); s = make(F, d, cell, 0, (8, 6)); e = np.array([math.cos(d['way']), math.sin(d['way'])]); R = []; den = int(o.get('dense', 1)); al = d['rho']/.05 if den else 0.
    def val(q, V=None):                            # one step; q may carry an imaginary part (exact slope)
        c = np.array([d['c'][0]+q*e[0], d['c'][1]+q*e[1], d['th']]); r = np.real(q); old = jsw.scene(name, float(r), 1, hard).old if den else None
        if F == 'N':
            from two import held; f = lambda v, w: held(s, c, al, v, w); v = f([*e, 0.], old) if den else np.stack([f(np.eye(3)[j], None) for j in range(3)], 1); return v, dict(n=s.nun, pts=int(sum(s.npt)))
        import fade9; z = fade9.one(s, np.real(c), al, old=old, V=(*e, 0.), slope=np.iscomplexobj(q)); v = z['old'] if den else z['R']; v = v+1e-30j*sum(z['dR'][i]*e[i] for i in (0, 1)) if np.iscomplexobj(q) and not den else v; return v, dict(n=z['n'], pts=int(z['points']))
    def put(q, mode): v, c = val(q); v = np.asarray(v); R.append(dict(form=F, scene=name, cell=cell, hard=hard, mode='form' if mode == 'slide' else mode, dense=den, q=float(np.real(q)), v=np.real(v).tolist(), im=(np.imag(v)/1e-30).tolist() if np.iscomplexobj(q) else None, warn=[], steps=None, **c)); json.dump(R, open(out, 'w')); return np.real(v) if den else np.diag(np.real(v))
    nn = np.linalg.norm
    if k == 'slide':
        n = int(o.get('n', 16)); Q = np.arange(n)/n; V = [put(q, k)[:2] for q in Q]; j = np.array([nn(V[i+1]-V[i]-(V[i+2]-V[i-1]-V[i+1]+V[i])/2) for i in range(1, n-2)]); i = int(j.argmax())+1; A, B = Q[i], Q[i+1]; FA, FB = put(A, 'zoom'), put(B, 'zoom'); first = nn(FB-FA)
        for _ in range(int(o.get('k', 14))): m = (A+B)/2; f = put(m, 'zoom'); A, B, FA, FB = (A, m, FA, f) if nn(f-FA) > nn(FB-f) else (m, B, f, FB)
        print(F, name, 'cell', cell, 'dense', den, 'largest step out of line %.2e, zoom: first %.2e left %.2e, of force' % (j.max()/nn(V[0]), first/nn(V[0]), nn(FB-FA)/nn(V[0])), 'n', sorted({r['n'] for r in R}), 'pts', min(r['pts'] for r in R), max(r['pts'] for r in R), flush=True)
    if k == 'grad':
        for q in (.03+np.arange(5)*.19 if 'q' not in o else [o['q']]):
            put(q, k); put(q, k); D = [(put(q+h, k)-put(q-h, k))/(2*h) for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)]; put(q+1e-30j, k); im = np.array(R[-1]['im']); im = im if den else np.diag(im); print(F, name, 'cell', cell, 'dense', den, 'q %.3f' % q, 'slopes', [np.round(v, 5).tolist() for v in D], 'own', np.round(im, 5).tolist() if not (den and F == 'W') else None, flush=True)
if __name__ == '__main__': main()
