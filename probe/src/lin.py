"""lin.py: the frozen program, its step untouched, with what it throws away written down; told and free bodies.
python lin.py SCENES.json NAME POINT STEP OUT.json [options of run.py] [own=1: the bodies' own resistance at the step's start, middle and end] [until=T: stop there and save the state] [from=FILE: go on from a saved state]
More in each entry of books: mom = the step's push on the water less friction at its end (moving along, and the water's gain in the friction solve), over the step; fr = friction of the end's flow on the bodies' rows. force (plain) = mom + fr. own = [R at start, middle, end], each 3n x 3n."""
import sys, json, numpy as np
import step as st, run as rn
OPT = {}
class Lin(st.March):
    def step(s, dt, q1, v1, vg=None):
        o = super().step(dt, q1, v1, vg); t = s.F.told; x = o['x']
        o['fr'] = (o['K1']@x)[t].tolist(); o['mom'] = ((o['r1']+(o['M1']@(x-o['b']))[t])/dt).tolist()
        th = dt if not (s.two and s.k >= 2) else 2*dt/3; Z = st.told_solve((o['M1']+th*o['K1']).tocsr(), np.zeros((s.F.n, len(t))), t, np.eye(len(t)), True)[1]; w1, w0, wo = np.ravel(v1), np.ravel(s.v), np.ravel(s.vo); o['in_end'] = (Z@(w1-w0 if th == dt else w1-(4*w0-wo)/3)/th).tolist(); o['in_mean'] = (Z@(w1-w0)/dt).tolist()
        if OPT.get('own') and not len(s.free):
            R = lambda K: st.told_solve(K.tocsr(), np.zeros((s.F.n, len(t))), t, np.eye(len(t)), True)[1]
            if getattr(s, 'Rs', None) is None: s.Rs = R(s.mats(s.q, None, 3)[3])
            a = s.Rs; b = R(s.mats(s.pose(s.t+dt/2), None, 3)[3]); s.Rs = R(o['K1']); o['own'] = [z.tolist() for z in (a, b, s.Rs)]
        return o
    def advance(s, dt, deep=0):
        if not deep and 'from' in OPT and s.t == 0.:
            z = np.load(OPT.pop('from')); [setattr(s, k, z[k]) for k in ('q', 'v', 'vo', 'x')]; s.t = float(z['t']); s.k = int(z['k']); s.xo, s.p, s.rl = (z[k] if k in z.files else None for k in ('xo', 'p', 'rl')); _, s.M0, _, s.k0, _ = s.mats(s.q, None, 3); s.log('goes on from t %.4f' % s.t)
        if not deep and 'until' in OPT and s.t > float(OPT['until'])-1e-9:
            np.savez(OPT['save'], t=s.t, k=s.k, **{k: getattr(s, k) for k in ('q', 'v', 'vo', 'x', 'xo', 'p', 'rl') if getattr(s, k) is not None}); raise st.Stop('state saved')
        return super().advance(dt, deep)
if __name__ == '__main__':
    a = sys.argv[1:]; OPT.update(z.split('=', 1) for z in a[5:] if z.split('=')[0] in ('own', 'until', 'from')); OPT['save'] = a[4].replace('.json', '.npz'); st.March = Lin; rn.main(a[:5]+[z for z in a[5:] if z.split('=')[0] not in OPT])
