"""march.py: one scene in, one json out.  python march.py SCENE.json[:name] --point FLAGSHIP --dt .05 --H .25 --rule plain|two --passes 2 --out out.json"""
import json, time, argparse, numpy as np
import form as fm, step as st
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
LAYER = None
def build(d, H, rho, eps=2.5e-6, dens=None, hard=False, sides=None):
    B = [fm.room(*d['room'], H/2, .6, H, 1., .5)]
    for i, b in enumerate(d['bodies']):
        r = 0. if dens is None else dens[i]*rho
        B.append(fm.disc(b['R'], H, r, n=sides if sides and b['R'] >= .2 else int(round(64*.25/H)) if hard and b['R'] >= .2 else None, s_n=LAYER if b['R'] >= .2 else None) if 'R' in b else fm.straight(fm.box(*b['box']) if 'box' in b else b['poly'], H, r))
    return fm.Form(B, d['mu'], rho, eps*(H/.25))
def look(o, S, at): o.setdefault('flow', []).append(S.flow(at).tolist()) if at is not None else None        # speeds of the flow at given points, at the step's end
def points(f): return None if f is None else np.array(json.load(open(f)), float)
def told(d, rho, dt, H, rule='plain', passes=1, T=None, hard=False, skew=True, eps=2.5e-6, at=None, follow=None, rub=False, jet=None, turn=None, sides=None):
    F = build(d, H, rho, eps, hard=hard, sides=sides); q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); q0[-1, 2] = turn or 0.; pose = lambda t: q0+ramp(t)[0]*V; rate = lambda t: ramp(t)[1]*V; S = st.Sim(F, q0, [True]*len(q0), passes, skew); S.follow, S.rub = follow, rub; S.jetrule = jet; n = int(round((T or d['T'])/dt)); o = dict(n=F.n, corners=[len(b.G.X) for b in F.b], t=[], F=[], book=[], sec=[], alarm=[])
    for k in range(n):
        t0 = k*dt; w = time.time(); f, b = S.step(dt, pose(t0+dt), rate(t0+dt), lambda s: (pose(t0+s*dt).ravel(), rate(t0+s*dt).ravel()), two=rule == 'two'); S.accept(); o['t'].append(t0+dt); o['F'].append(f.ravel().tolist()); o['book'].append(b); o['sec'].append(time.time()-w); look(o, S, at); o.setdefault('jet', []).append(S.diag); S.diag = []
        print('t %.4f F %s E %.6g false %.2e shut %.1e %.1fs' % (t0+dt, np.array2string(f.ravel(), precision=5, max_line_width=250), b['E'], b['false'], b.get('shut', 0), o['sec'][-1]), flush=True)
        if k in (0, n//2, n-1): a = S.alarm(); o['alarm'].append(a); print('ALARM: the loss summed again differs by %.3g %%' % (100*a) if abs(a) > 1e-3 else 'loss summed again: %.2g' % a, flush=True)
    o['cg'] = S.counts(); print(o['cg']); return o, S
def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--rule', default='plain'); a.add_argument('--passes', type=int, default=1); a.add_argument('--rub', action='store_true'); a.add_argument('--T', type=float); a.add_argument('--out', default='out.json'); a.add_argument('--noskew', action='store_true'); a.add_argument('--eps', type=float, default=2.5e-6); a.add_argument('--at'); a.add_argument('--follow', action='store_true'); a.add_argument('--jet'); a.add_argument('--turn', type=float); a.add_argument('--sides', type=int); a.add_argument('--layer', type=float); z = a.parse_args(); globals()['LAYER'] = z.layer
    f, _, n = z.scene.partition(':'); d = json.load(open(f)); d = d[n] if n else d; rho = d['rho'][z.point] if isinstance(d['rho'], dict) else d['rho']
    o, S = told(d, rho, z.dt, z.H, z.rule, z.passes, z.T, z.point == 'HARD', skew=not z.noskew, eps=z.eps, at=points(z.at), follow=True if z.follow else None, rub=z.rub, jet=z.jet, turn=z.turn, sides=z.sides); o.update(jetrule=z.jet, turn=z.turn, sides=z.sides, scene=n or f, point=z.point, dt=z.dt, H=z.H, rule=z.rule, passes=z.passes); json.dump(o, open(z.out, 'w'))
if __name__ == '__main__': main()
