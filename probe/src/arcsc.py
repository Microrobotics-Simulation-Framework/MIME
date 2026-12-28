"""more plane scenes: a box with one corner cut off, thin smooth bodies drawn with a given number of sides"""
import math, numpy as np
from mscene import *
def cutbox(c, L=1.4, t=.35, ang=.25):
    x, y = L/2, t/2; P = [[-x, -y], [x, -y]]+([[x, y]] if c == 0 else [[x, y-c], [x-c, y]])+[[-x, y]]; return rot(P, ang)
def ribbon(x, y, t):
    """band of thickness t about a smooth middle line given at n + 1 points"""
    C = np.stack([x, y], 1); d = np.gradient(C, axis=0, edge_order=2); d /= np.hypot(*d.T)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1)*t/2; P = np.concatenate([C-n, (C+n)[::-1]]); return P if area(P) > 0 else P[::-1]
def lens(n, L=1.8, t=.05):
    s = t/2; R = (L*L/4+s*s)/2/s; a = math.asin(L/2/R); u = np.linspace(-a, a, n//2+1); q = np.stack([R*np.sin(u), -R*np.cos(u)+R-s], 1); return np.concatenate([q[:-1], -q[:-1]])
def wavy(n, L=1.8, t=.05, A=.2): m = n//2-1; x = np.linspace(-L/2, L/2, m+1); return ribbon(x, A*np.sin(2*math.pi*x/L), t)
def rolled(n, t=.05): m = n//2-1; a = np.linspace(0, 1.5*2*math.pi, 400); r = .25+.3*a/(2*math.pi)*.7; x, y = r*np.cos(a), r*np.sin(a); l = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]; s = np.linspace(0, l[-1], m+1); th = np.interp(s, l, a); r = .25+.21*th/(2*math.pi); return ribbon(r*np.cos(th), r*np.sin(th), t)
def egg(n, L=1.8, t=.05): u = 2*math.pi*(np.arange(n)+.5)/n; return np.stack([L/2*np.cos(u), t/2*np.sin(u)], 1)
SH = dict(disc=lambda n: disc(0, 0, .35, n), oval=lambda n: rot(np.stack([.6*np.cos(2*np.pi*np.arange(n)/n), .25*np.sin(2*np.pi*np.arange(n)/n)], 1), .4), lens=lens, wavy=wavy, rolled=rolled, egg=egg)
def get(name):
    """cut_C ; SHAPE_N[_gG][_c][_mM]: G gap over the floor, c: can be squeezed, M stiffness"""
    f = name.split('_')
    if f[0] == 'cut': return scene(name, PLAIN, [(drop(cutbox(float(f[1]))+[3, 0], .1), mat(10.))])
    P = SH[f[0]](int(f[1])); g = [float(x[1:]) for x in f[2:] if x[0] == 'g']; mu = [float(x[1:]) for x in f[2:] if x[0] == 'm']; P = drop(P+[3, 0], g[0]) if g else P+[3, 2]; c = 'c' in f[2:]
    return scene(name, PLAIN, [(P, mat(mu[0] if mu else 10., lam=3. if c else None))], [1] if c else ())
