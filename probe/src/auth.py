"""The other code (seam.py, unchanged) with its cell bubble as it is, or squared (slope zero on the cell's edge). Blind scan; at each jump: is a point on a line?"""
import sys, json, numpy as np, seam
sq, bgp = int(sys.argv[1]), sys.argv[2]
class T2(seam.Toy):
    def basis(s, X, Y, c):
        F, Gx, Gy, P, W, Wc = super().basis(X, Y, c)
        if s.bub and sq:
            k = slice(seam.N**2+s.np1**2, None); w = np.where(Wc > 0, Wc, 1)[:, None]; wc = Wc[:, None]
            b = F[:, k]/w  # bubble; F = Wc b, G = Wc b' + Wc' b ; wanted Wc b^2
            dWx = s.dW(X, Y, c, 0)[:, None]; dWy = s.dW(X, Y, c, 1)[:, None]
            bx = (Gx[:, k]-dWx*b)/w; by = (Gy[:, k]-dWy*b)/w
            F[:, k] = wc*b*b; Gx[:, k] = wc*2*b*bx+dWx*b*b; Gy[:, k] = wc*2*b*by+dWy*b*b
        return F, Gx, Gy, P, W, Wc
    def dW(s, X, Y, c, d):  # slope of 1-W, square window
        dx = (X-c[0]+seam.N/2) % seam.N-seam.N/2; dy = (Y-c[1]+seam.N/2) % seam.N-seam.N/2; c_, s_ = np.cos(s.th), np.sin(s.th)
        a1 = c_*dx+s_*dy; a2 = -s_*dx+c_*dy; W1, d1 = seam.win(np.abs(a1), s.r1, s.r2); W2, d2 = seam.win(np.abs(a2), s.r1, s.r2)
        g1 = d1*np.sign(a1)*W2; g2 = W1*d2*np.sign(a2); return -(c_*g1-s_*g2) if d == 0 else -(s_*g1+c_*g2)
t = T2(ng=int(sys.argv[3]), r1=2, r2=3, shape='sq', bgp=bgp, bub=1); D = np.array([1, .6]); D /= np.hypot(*D); C = np.array([4.03, 3.91])
f = lambda s: t.energy(tuple(C+s*D), 1e4)
def near(s):  # least distance of a patch point (inside the window) to a fixed line, and of a fixed point to a patch line
    X1, Y1, w1, X2, Y2, w2 = t.points(C+s*D); d = lambda v: np.abs(v-np.round(v)); c = C+s*D
    a = min(d(X2-t.off[0]).min(), d(Y2-t.off[1]).min()); x = (X1-c[0]+4) % 8-4; y = (Y1-c[1]+4) % 8-4
    p = np.cos(t.th)*x+np.sin(t.th)*y; r = -np.sin(t.th)*x+np.cos(t.th)*y; m = (np.abs(p) < 3) & (np.abs(r) < 3); return float(a), float(min(d(p[m]).min(), d(r[m]).min()))
n0 = np.array([near(s) for s in np.random.default_rng(0).uniform(0, 1, 400)]); print('typical least distance point to line (median):', np.median(n0, 0))
ts = np.linspace(0, 1, 65); R = [f(s) for s in ts]; E = np.array([r[0] for r in R]); Em = E.mean(); dd = np.abs(np.diff(E)); so = dd.copy(); so[1:-1] = np.abs(dd[1:-1]-.5*(dd[:-2]+dd[2:])); med = np.median(dd)*64
for i in np.argsort(so)[-4:]:
    lo, hi, a, b = ts[i], ts[i+1], R[i], R[i+1]; tr = []
    while hi-lo > 1e-9:
        z = np.linspace(lo, hi, 5); r = [a]+[f(s) for s in z[1:-1]]+[b]; e = np.abs(np.diff([q[0] for q in r])); k = int(np.argmax(e)); lo, hi, a, b = z[k], z[k+1], r[k], r[k+1]; tr.append((hi-lo, e[k]/Em))
    print(json.dumps(dict(sq=sq, bgp=bgp, t=round(lo, 6), counts=[a[1:], b[1:]], near=near(lo), d=['%.0e:%.1e' % v for v in tr[2::3]])), flush=True)
