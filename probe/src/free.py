"""free.py: free rigid bodies: the places at the step's end are a balance.  python free.py FILE.json:NAME --point FLAGSHIP --dt .05 --out out.json
A told body may stand beside free ones: give move.told = [true, false, ...] and move.V."""
import json, time, argparse, numpy as np
import march, step as st, cut as ct
JET = None
def outline(b, q): P = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array(b['box'])/2 if 'box' in b else np.array(b['poly'], float); c, s = np.cos(q[2]), np.sin(q[2]); return P@np.array([[c, s], [-s, c]])+q[:2]
def to_poly(x, P):                                  # signed distance of the points x to the convex outline P
    E = np.roll(P, -1, 0)-P; r = x[:, None]-P; t = np.clip((r*E).sum(2)/(E*E).sum(1), 0, 1); d = np.hypot(*np.moveaxis(r-t[..., None]*E, 2, 0)).min(1); return np.where((E[:, 0]*r[..., 1]-E[:, 1]*r[..., 0] > 0).all(1), -d, d)
def gaps(d, q):                                     # every body against every other and each wall
    B, (W, H) = d['bodies'], d['room']; o = []
    for i, b in enumerate(B):
        if 'R' in b: o += [q[i, 0]-b['R'], W-q[i, 0]-b['R'], q[i, 1]-b['R'], H-q[i, 1]-b['R']]
        else: P = outline(b, q[i]); o += [P[:, 0].min(), W-P[:, 0].max(), P[:, 1].min(), H-P[:, 1].max()]
        for j in range(i):
            c = B[j]
            if 'R' in b and 'R' in c: o.append(np.hypot(*(q[i]-q[j])[:2])-b['R']-c['R'])
            elif 'R' in b: o.append(to_poly(q[i:i+1, :2], outline(c, q[j]))[0]-b['R'])
            elif 'R' in c: o.append(to_poly(q[j:j+1, :2], P)[0]-c['R'])
            else: o.append(min(to_poly(P, outline(c, q[j])).min(), to_poly(outline(c, q[j]), P).min()))
    return np.array(o)
def balance(S, d, dt, t0, f, told, pose, rate, log, most=25):
    """-> forces, book: P_1 = P_0 + dt x speeds, found from the misses (Broyden, slope 1 at the start). Raises Unsettled."""
    q0 = S.end['v'].reshape(-1, 3); fr = ~told; g0 = gaps(d, q0); dv = getattr(S, 'V', np.zeros_like(q0)); q = q0.copy(); q[told] = pose(t0+dt)[told]; J = np.eye(3*fr.sum()); move = (dt*dv[fr]).ravel(); base = q0[fr].ravel(); p = base.copy(); last = None; seen = []
    for it in range(most+1):
        for cut in range(60):                       # a trial that crosses skins or takes over nine tenths of a gap is cut back
            q[fr] = (p+move).reshape(-1, 3); q[told] = pose(t0+dt)[told]; g = gaps(d, q)
            if (g > .1*np.minimum(g0, 1e9)).all() or (last is not None and (g > .1*gl).all()): break
            move = move/2
        else: raise st.Unsettled('every trial crosses skins; least gap %.3g' % g0.min())
        p = p+move; gl = g; V = (q-q0)/dt
        def mid(s): Q, U = q0+s*(q-q0), V.copy(); Q[told], U[told] = pose(t0+s*dt)[told], rate(t0+s*dt)[told]; return Q.ravel(), U.ravel()
        try: F, b = S.step(dt, q, V, mid, lambda n: S.load(f), half=True)
        except ct.Halvings: raise st.Unsettled('a trial brought skins to %.3g; before it %s' % (g.min(), seen))
        x = S.next[0][S.z[:, 1:]]; miss = p-base-dt*x[fr].ravel()
        seen.append('%.3g/%.1e' % (g.min(), abs(miss).max()))
        if last is not None: y = miss-last; w = move@J; J = J+np.outer(move-J@y, w)/(w@y)
        move = -J@miss; last = miss; q[fr] = (p+move).reshape(-1, 3); g = gaps(d, q); way = max(abs(dt*x).max(), 1e-300)
        if abs(move).max() < 1e-7*way and (abs(g-gl) < 1e-6*gl).all():
            q[fr] = p.reshape(-1, 3); h = 1e-3; c = gl-g0-(gaps(d, q0+h*(q-q0))-gaps(d, q0-h*(q-q0)))/2/h; pair = c/g0
            if pair.max() > 1: raise st.Unsettled('the step curves by %.3g gaps' % pair.max())
            S.V = V; b['trials'] = it+1; b['curve'] = float(pair.max()); return F, b
    raise st.Unsettled('not settled in %d trials, gap / miss: %s' % (most, ' '.join(seen)))
def run(d, rho, dt, H, passes=1, T=None, hard=False, eps=2.5e-6, out=None, follow=None, at=None, rub=False):
    mv = d['move']; nb = len(d['bodies']); told = np.array(mv.get('told', [False]*nb)); V = np.array(mv.get('V', np.zeros((nb, 3))), float); q0 = np.array(d['q0'], float); dens = [0. if a else r for a, r in zip(told, mv['density_ratio'])]; F = march.build(d, H, rho, eps, dens, hard); S = st.Sim(F, q0, told, passes); S.follow, S.rub = follow, rub; S.jetrule = JET; pose, rate = (lambda t: q0+march.ramp(t)[0]*V), (lambda t: march.ramp(t)[1]*V)
    p, Tp = np.array(mv['push_per_density'], float)*rho, mv['push_time']; I = lambda t: (lambda z: Tp*(3*z*z-2*z**3))(min(max(t/Tp, 0.), 1.)); o = dict(n=F.n, t=[0.], q=[q0.tolist()], V=[np.zeros_like(q0).tolist()], gap=[float(gaps(d, q0).min())], t_all=[0.], gap_all=[float(gaps(d, q0).min())], F=[], book=[], halved=[], sec=[], alarm=[])
    def load(f): z = np.zeros(S.n); z[S.z[~told, 1:]] = f[~told]; return z
    S.load = load
    def advance(t0, t1, deep=0):
        try: f, b = balance(S, d, t1-t0, t0, p*(I(t1)-I(t0))/(t1-t0), told, pose, rate, print); S.accept(); o['t_all'].append(t1); o['gap_all'].append(float(gaps(d, S.end['v'].reshape(-1, 3)).min())); o['book'].append(b); return f*(t1-t0)
        except st.Unsettled as e:
            if deep == 4: raise SystemExit('STOP free bodies: four halvings did not help: %s' % e)
            print('HALVED: the step %.5f to %.5f is done as two (%s)' % (t0, t1, e), flush=True); o['halved'].append([t0, t1, str(e)]); m = (t0+t1)/2; return advance(t0, m, deep+1)+advance(m, t1, deep+1)
    n = int(round((T or d['T'])/dt))
    for k in range(n):
        w = time.time(); f = advance(k*dt, (k+1)*dt); b = o['book'][-1]; q = S.end['v'].reshape(-1, 3); o['t'].append((k+1)*dt); o['q'].append(q.tolist()); o['V'].append(S.x[S.z[:, 1:]].tolist()); o['gap'].append(o['gap_all'][-1]); o['F'].append((f/dt).ravel().tolist()); o['sec'].append(time.time()-w)
        print('t %.4f V %s gap %.4g E %.5g up %.1e shut %.0e trials %d curve %.2g %.0fs' % (o['t'][-1], np.array2string(np.array(o['V'][-1]).ravel(), precision=5, max_line_width=200), o['gap'][-1], b['E'], b['false'], b['shut'], b['trials'], b['curve'], o['sec'][-1]), flush=True)
        if k in (0, n//2, n-1): a = S.alarm(); o['alarm'].append(a); print('ALARM: the loss summed again differs by %.3g %%' % (100*a) if abs(a) > 1e-3 else 'loss summed again: %.2g' % a, flush=True)
        march.look(o, S, at)
        if out: json.dump(o, open(out, 'w'))
    return o, S
def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--passes', type=int, default=1); a.add_argument('--rub', action='store_true'); a.add_argument('--T', type=float); a.add_argument('--at'); a.add_argument('--follow', action='store_true'); a.add_argument('--jet'); a.add_argument('--out', default='out.json'); z = a.parse_args()
    globals()['JET'] = z.jet; f, _, n = z.scene.partition(':'); d = json.load(open(f)); d = d[n] if n else d; rho = d['rho'][z.point] if isinstance(d['rho'], dict) else d['rho']; o, S = run(d, rho, z.dt, z.H, z.passes, z.T, z.point == 'HARD', out=z.out, follow=True if z.follow else None, at=march.points(z.at)); o.update(scene=n or f, point=z.point, dt=z.dt, H=z.H, passes=z.passes, rule='plain'); json.dump(o, open(z.out, 'w'))
if __name__ == '__main__': main()
