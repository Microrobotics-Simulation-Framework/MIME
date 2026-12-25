"""Slow flow in the film between a disc and the box wall: force of the approach and of the slide, against thin-film theory: approach 3 sqrt(2) pi mu V (R / g)^1.5; slide (no turn) 2 sqrt(2) pi mu V (R / g)^.5 (leading terms; the rest of the box adds a part of order 1).
python film.py OUT.json R H"""
import sys, json, numpy as np, reg, one2, solid as So
if __name__ == '__main__':
    R, H = map(float, sys.argv[2:4]); X, T, b = So.disc(R, H); out = []; mu = 1.; X = X[b]; k = X[:, 0].argmax(); a = -np.arctan2(X[k, 1], X[k, 0]); Q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); X = X @ Q.T
    for h in (1., .5, .25):
        for g in (1., .4, .2, .1, .05, .02, .01):
            try:
                Z = X + np.array([10. - g - X[:, 0].max(), 5.13]); m = reg.Mesh(Z, h, int(10 / h), int(10 / h)); f = one2.Fluid(m, 1e-7, mu).setup(1.); B = np.zeros((2 * len(Z), 3)); r = Z - Z.mean(0); B[0::2, 0] = 1; B[1::2, 1] = 1; B[0::2, 2] = -r[:, 1]; B[1::2, 2] = r[:, 0]; F = B.T @ f.F @ B; f.lu.free(); t = 3 * np.sqrt(2) * np.pi * (R / g) ** 1.5, 2 * np.sqrt(2) * np.pi * (R / g) ** .5
                o = dict(h=h, g=g, F=F.tolist(), err=f.err, least=float(np.linalg.eigvalsh(F)[0]))
                print('H %g h %g gap %g (gap/h %.3f): approach %.5g theory %.4g ratio %.3f | slide %.5g theory %.4g ratio %.3f | turn %.5g | solve error %.0e' % (H, h, g, g / h, F[0, 0], t[0], F[0, 0] / t[0], F[1, 1], t[1], F[1, 1] / t[1], F[2, 2], f.err), flush=True)
            except Exception as e: o = dict(h=h, g=g, stop=repr(e)); print(o, flush=True)
            out.append(o); json.dump(out, open(sys.argv[1], 'w'))
