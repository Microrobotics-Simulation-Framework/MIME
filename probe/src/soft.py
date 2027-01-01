"""soft.py: one scene with a soft body, one json out.  python soft.py FILE.json:NAME --dt .05 --H .25 --out out.json (format: open_soft.json)"""
import json, time, re, argparse, numpy as np
import march, form as fm, step as st, table as tb, bend as bd
from march import ramp
r = lambda t: ramp(t)[1]
def scene(d, room, mu, H, eps=2.5e-6, passes=1, stiff=None, sides=None):
    rho = d['density']; G_ = d['G'] if stiff is None else stiff; q = d['rest']; P = fm.box(q['w'], q['h']) if q['kind'] == 'box' else None
    body = fm.straight(P, H, rho, G_) if P is not None else fm.softdisc(q['R'], H, rho, G_, sides); F = fm.Form([fm.room(*room, H/2, .6, H, 1., .5), body], mu, rho, eps*(H/.25)); a = d.get('turned', 0.); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])@np.array(d.get('stretch_at_start', np.eye(2)), float)
    m = st.mt.Matter(body); X = m.Y@R.T+d['middle']; S = st.Sim.__new__(st.Sim); S.matter = {1: m}; x = S.grid(1, X); v = np.r_[0., 0, 0, x.ravel()]
    told, given = [], []
    for k in ('x', 'y', 'turn'): s = d.get('drive', {}).get(k, 'free'); told.append(s.startswith('told')); given.append(s)
    val = lambda s: 0. if s.split()[-1] == '0' or s == 'free' else float((re.search(r'(-?[\d.]+)\*r\(t\)', s) or [0, 1.])[1]); amp = np.array([val(s) for s in given]); told = np.array(told); return F, v, {1: X}, told, amp, m
def load(d, m, i, amp, told, t0, t1):
    """mean outer push over t0..t1 as a load on the amounts: spread evenly over the matter, a turning push as T (r across) / I, or a push given place by place"""
    x, w = np.polynomial.legendre.leggauss(4); T = t0+(t1-t0)*(x+1)/2; free = ~told; s = d.get('push_per_area')
    if s: n = [float(z) for z in re.findall(r'-?\d*\.?\d+', s)]; a, f0, f1, A, end = n[0], n[1], n[2], np.array(n[3:7]).reshape(2, 2), n[9] if 'sin^2' in s else None; g = sum(w/2*np.where(T < end, np.sin(np.pi*T/end)**2, 0)); f = a*g*(np.array([f0, f1])+m.Y@A.T)
    else: f = None; g = sum(w/2*np.array([r(t) for t in T]))
    def on(n):
        c, area, J = on.S.mid[i]
        if f is not None: a = m.M2@f; r_ = on.S.F.split(n['v'])[1][i]; y = m.nodes(r_)-c; on.total = np.r_[a.sum(0), (y[:, 0]*a[:, 1]-y[:, 1]*a[:, 0]).sum()]; return n['V'][i].T@a.T.ravel()
        on.total = amp*g*free; return n['R'][i]@on.total
    return on
def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--passes', type=int, default=1); a.add_argument('--rub', action='store_true'); a.add_argument('--T', type=float); a.add_argument('--stiff', type=float); a.add_argument('--sides', type=int); a.add_argument('--at'); a.add_argument('--keep', action='store_true'); a.add_argument('--out', default='out.json'); z = a.parse_args()
    f, _, n = z.scene.partition(':'); D = json.load(open(f)); d = D['scenes'][n] if n else D; room = d.get('room') or D['common']['room']; F, v, X, told, amp, m = scene(d, room, d.get('mu', 1.), z.H, stiff=z.stiff, sides=z.sides); S = st.Sim(F, v, told[None], z.passes, X=X); S.rub = z.rub; o = dict(scene=n, dt=z.dt, H=z.H, n=F.n, t=[], gap=[], drive=[], P=[], V=[], c=[], W=[], book=[], sec=[], alarm=[], corners=[]); N = int(round((z.T or d['T'])/z.dt)); V0 = np.zeros(3); rho = d['density']; o['W0'] = m.energy(X[1])
    def advance(t0, t1, deep=0):                    # one step; if the places don't settle: loudly two half steps, once
        on = load(d, m, 1, amp, told, t0, t1); on.S = S; h = tuple((amp*r(t))[told] for t in (t0, t1))
        try: fo, b = S.settle(t1-t0, np.zeros((1, 3)), lambda g: (np.zeros(3), np.zeros(3)), on, h)
        except st.Unsettled as e:
            if deep: raise SystemExit('STOP %s' % e)
            print('HALVED: the step from t %.4f is done as two (%s)' % (t0, e), flush=True); o.setdefault('halved', []).append(t0); f1, b1 = advance(t0, (t0+t1)/2, 1); f2, b2 = advance((t0+t1)/2, t1, 1); return (f1+f2)/2, b2 | {k: b1[k]+b2[k] for k in ('loss', 'loss_weak', 'work', 'false', 'repeats')}
        S.accept(); return fo[0]+on.total*~told, b
    G = F.b[1].G; ks = [int(np.argmin(np.hypot(*(G.X[G.loop]-y).T))) for y in F.b[1].skin.P] if not F.b[1].skin.curved else [0]
    at = march.points(z.at)
    for k in range(N):
        t0, t1, w = k*z.dt, (k+1)*z.dt, time.time(); dr, b = advance(t0, t1); V = S.end['R'][1].T@S.x; c, A, J = S.mid[1]; P = dr-rho*np.array([A, A, J])*(V-V0)/z.dt; V0 = V
        r_ = F.split(S.end['v'])[1][1][F.b[1].G.loop]; skin = np.array([bd._at(r_, bd.second(r_), a, u/8)[0] for a in range(len(r_)) for u in range(8)]) if F.b[1].bends else r_
        [o[q].append(np.asarray(x).tolist()) for q, x in (('t', t1), ('drive', dr), ('P', P), ('V', V), ('c', c), ('W', b['stored']), ('book', b), ('sec', time.time()-w), ('corners', skin[ks]), ('gap', skin[:, 1].min()))]
        print('t %.4f P %s drive %s V %s W %.5g E %.5g det %.4f %.4f false %.1e shut %.0e repeats %d %.0fs' % (t1, P.round(3), dr.round(3), V.round(5), b['stored'], b['E'], *b['det'], b['false'], b['shut'], b['repeats'], o['sec'][-1]), flush=True)
        if k in (0, N//2, N-1): al = S.alarm(); o['alarm'].append(al); print('ALARM: the loss summed again differs by %.3g %%' % (100*al) if abs(al) > 1e-3 else 'loss summed again: %.2g' % al, flush=True)
        march.look(o, S, at); json.dump(o, open(z.out, 'w')); np.savez('state.npz', v=S.end['v'], x=S.x, old=S.old, p=S.p, rl=S.rl, X=S.X[1], dv=S.dv, k=S.k, t=t1) if z.keep else None
if __name__ == '__main__': main()
