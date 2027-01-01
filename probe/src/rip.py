"""rip.py: the force of ONE step from rest along a slide, for many alpha = rho / (mu dt) from the same matrices. No carrying in it (the old flow is nought).
R(alpha) = told block of (alpha M + K) after the free amounts are solved away: force = mu R V. 3 x 3, symmetric, a Ritz value on its diagonal.
python rip.py OUT.json key=value ...   (see P below)"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'b1'))
import form as fm, step as st, table as tb
P = dict(body='box', H=.25, Hroom=0., Hbody=0., gap=.056, x0=4.0371, y0=0., ang=0., by=.00075, n=41, eps=2.5e-6, sc=0., skin=0., fine=0, L=1., B=.5, size=1., nring=0, ring1=0.,
         alphas='0,400,2000,4000,20000,40000,400000,1e9', epss='1,100,.01', s0=0., turn=0)
for a in sys.argv[2:]: k, v = a.split('='); P[k] = type(P[k])(v) if not isinstance(P[k], str) else v
H = P['H']; Hr = P['Hroom'] or H; Hb = P['Hbody'] or H; f = Hb/.25
room = fm.room(8, 6, Hr/2, .6, Hr, 1., .5)
if P['body'] == 'box':
    o = fm.box(P['size'], P['size']); sc = P['sc'] or .004*f
    if P['skin']:                                   # cells of size `skin` all along the skin (size law by the distance to the skin, not to the corners)
        m = int(np.ceil(P['size']/P['skin'])); sharp = np.concatenate([o[i]+np.linspace(0, 1, m, endpoint=False)[:, None]*(o[(i+1) % 4]-o[i]) for i in range(4)]); G = tb.layout(o, P['L'], min(sc, P['skin']), .6, .5*Hb, False, sharp=sharp); body = fm.Body(fm.Straight(o), G, P['L'], P['B'], 0., None)
    else: body = fm.Body(fm.Straight(o), tb.layout(o, P['L'], sc, .6, .5*Hb, False), P['L'], P['B'], 0., None)
    half = P['size']/2
else: body = fm.disc(P['size']/2, Hb, 0., n=P['nring'] or None, s_n=P['ring1'] or None, L=P['L'], B=P['B']); half = P['size']/2
F = fm.Form([room, body], 1., 1., P['eps']*(H/.25))
if P['fine']: F.theta = .5; F.rule((tb.product(8), 8))
y = P['y0'] or half+P['gap']; t = F.zd[1, 1:]; fr = np.setdiff1d(np.arange(F.n), t); al = [float(a) for a in P['alphas'].split(',')]; es = [float(e) for e in P['epss'].split(',')]
out = dict(P=P, n=int(F.n), corners=[len(b.G.X) for b in F.b], s=[], R={}, sec=[]); print(P, 'unknowns', F.n, 'corners', out['corners'], flush=True)
for i in range(P['n']):
    s = P['s0']+(i-(P['n']-1)/2)*P['by']; w = time.time(); v = np.array([P['x0']+(0 if P['turn'] else s), y, P['ang']+(s if P['turn'] else 0)]); p = F.pieces(v); M, K = F.mats(p); Mw, Kw = F.weak(v); out['s'].append(s)
    for a in al:
        for e in (es if a == al[min(3, len(al)-1)] else es[:1]):
            A = ((a if a < 1e8 else 1.)*(M+e*Mw)+(K+e*Kw if a < 1e8 else 0*K)).tocsr(); D = st.Direct(A[fr][:, fr].tocsr(), True); X = D(-A[fr][:, t].toarray()); D.free(); R = A[t][:, t].toarray()+A[t][:, fr]@X; out['R'].setdefault('%g %g' % (a, e), []).append(R.tolist())
    out['sec'].append(time.time()-w)
    if i < 2 or i % 10 == 0: print(i, '%.5f' % s, '%.1fs' % out['sec'][-1], np.round(R.ravel(), 4), flush=True)
    json.dump(out, open(sys.argv[1], 'w'))
