"""carried.py: a check only. What stage 1 alone does to two free bodies: approach momentum and ordinary energy before and after it, step by step; and the same step with c's constants following the speeds."""
import json, sys, numpy as np
import march, free, step as st
def main():
    n, P, T, follow = sys.argv[1], sys.argv[2], float(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == 'follow'; d = json.load(open('open_scenes.json'))[n]; rho = d['rho'][P]; B = d['bodies']; m = [rho*r*np.pi*b['R']**2 for r, b in zip(d['move']['density_ratio'], B)]; mu = m[0]*m[1]/(m[0]+m[1]); acc = st.Sim.accept; i0 = st.Sim.__init__
    def init(s, *a, **k): i0(s, *a, **k); s.follow = follow
    def accept(s):
        e0, e1, x0, (x, b, r, _, _) = s.end, s.new, s.x, s.next; q0, q1 = e0['v'].reshape(-1, 3), e1['v'].reshape(-1, 3); z = s.z[:, 1:]; en = lambda M, v: v@(M@v)/2
        u = lambda q: (lambda w: w/np.hypot(*w))((q[1]-q[0])[:2])
        app = lambda v, q: -mu*((v[z][1]-v[z][0])[:2]@u(q)); pt = lambda M, v: (M@v)[z][:, :2]; com = lambda v: (m[0]*v[z][0, :2]+m[1]*v[z][1, :2])/(m[0]+m[1])
        w = lambda M, v, q: -(m[1]*pt(M, v)[0]*0+0).sum() if 0 else -((pt(M, v)[1]*m[0]-pt(M, v)[0]*m[1])/(m[0]+m[1]))@u(q)      # with the water that goes along
        print('friction of the carrying flow at the second inner time: amounts %.5g, speeds replaced %.5g, constants following %.5g' % s.jet); print('STAGE1 gap %.3g to %.3g | approach momentum of the bodies %.5g -> %.5g (first moment a %.5g) -> after stage 2 %.5g | with the water: %.5g -> %.5g | energy %.6g -> %.6g -> %.6g | common speed %s -> %s, its change over the last step %s' % (free.gaps(d, q0).min(), free.gaps(d, q1).min(), app(x0, q0), app(b, q1), app(s.a, q0), app(x, q1), w(e0['Mo'], x0, q0), w(e1['Mo'], b, q1), en(e0['Mo'], x0), en(e1['Mo'], b), en(e1['Mo'], x), com(x0).round(4), com(x).round(4), (com(x0)-com(s.old)).round(4)), flush=True); acc(s)
    st.Sim.accept = accept; st.Sim.__init__ = init; free.run(d, rho, .05, .25, 1, T, P == 'HARD', out='out.json')
if __name__ == '__main__': main()
