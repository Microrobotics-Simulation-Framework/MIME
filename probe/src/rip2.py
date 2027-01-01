"""rip2.py: K steps from rest at each place of a slide of the START place (R10JU2's way), the frozen step as it is. Records each step's force, its carried part (stage 1's leftover / dt) and the books.
python rip2.py OUT.json key=value ..."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'b1'))
import form as fm, step as st, table as tb
P = dict(body='box', H=.25, Hroom=0., gap=.056, x0=4.0371, y0=0., by=.0015, n=21, eps=2.5e-6, rho=100., dt=.025, steps=2, passes=2, skew=1, V='1,0,0', size=1., L=1., B=.5, s0=0., fine=0, bodyrho=0., skin=0., Hbody=0., sc=0., wall=0., ring1=0.)
for a in sys.argv[2:]: k, v = a.split('='); P[k] = type(P[k])(v) if not isinstance(P[k], str) else v
H = P['H']; Hr = P['Hroom'] or H; Hb = P['Hbody'] or H; f = Hb/.25; room = fm.room(8, 6, P['wall'] or Hr/2, .6, Hr, 1., .5); o = fm.box(P['size'], P['size']); half = P['size']/2; sc = P['sc'] or .004*f
if P['body'] == 'box' and P['skin']: m = int(np.ceil(P['size']/P['skin'])); sharp = np.concatenate([o[i]+np.linspace(0, 1, m, endpoint=False)[:, None]*(o[(i+1) % 4]-o[i]) for i in range(4)]); body = fm.Body(fm.Straight(o), tb.layout(o, P['L'], min(sc, P['skin']), .6, .5*Hb, False, sharp=sharp), P['L'], P['B'], P['bodyrho'], None)
elif P['body'] == 'box': body = fm.Body(fm.Straight(o), tb.layout(o, P['L'], sc, .6, .5*Hb, False), P['L'], P['B'], P['bodyrho'], None)
else: body = fm.disc(half, Hb, P['bodyrho'], s_n=P['ring1'] or None, L=P['L'], B=P['B'])
f = H/.25
F = fm.Form([room, body], 1., P['rho'], P['eps']*f)
if P['fine']: F.theta = .5; F.rule((tb.product(8), 8))
V = np.array([[float(x) for x in P['V'].split(',')]]); dt = P['dt']; y = P['y0'] or half+P['gap']; out = dict(P=P, n=int(F.n), s=[], F=[], F1=[], book=[], sec=[]); print(P, F.n, flush=True)
for i in range(P['n']):
    s = P['s0']+(i-(P['n']-1)/2)*P['by']; w = time.time(); q0 = np.array([[P['x0']+s, y, 0.]]); S = st.Sim(F, q0, [True], P['passes'], bool(P['skew'])); Fs, F1, B = [], [], []
    for k in range(P['steps']): f, b = S.step(dt, q0+(k+1)*dt*V, V, lambda x: ((q0+(k+x)*dt*V).ravel(), V.ravel())); Fs.append(f.ravel().tolist()); F1.append((S.next[2][S.z[0, 1:]]/dt).tolist()); B.append({a: float(v) for a, v in b.items() if np.ndim(v) == 0}); S.accept()
    out['s'].append(s); out['F'].append(Fs); out['F1'].append(F1); out['book'].append(B); out['sec'].append(time.time()-w); print(i, '%.5f' % s, '%.1fs' % out['sec'][-1], np.round(Fs[-1], 4), 'carried', np.round(F1[-1], 4), flush=True); json.dump(out, open(sys.argv[1], 'w'))
