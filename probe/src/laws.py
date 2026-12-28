"""What a stuff declares: a list of laws. A law may store things (kind: how it is carried) and gives the solve, at the stuff's points,
(T: step of the map, G: slopes at the last guess, g: length that changes the speed, end: 1 if the share is plain, 0 if mirrored)
a = weight of (speed - w)^2, w, eta = rubbing, sig = (Sxx - Syy, Sxy) stress already there, f = push. Nothing here knows which stuff it belongs to."""
import numpy as np
class Speed:
    """matter keeps its speed; strength = density"""
    stores = dict(speed='mass')
    def __init__(s, rho): s.rho = rho
    def start(s, X, u): return dict(speed=u(X))
    def give(s, v, T, G, g, end): return dict(a=s.rho/g, w=v['speed'])
class Rub:
    stores = {}
    def __init__(s, mu): s.mu = mu
    def start(s, X, u): return {}
    def give(s, v, T, G, g, end): return dict(eta=s.mu)
class Push:
    stores = {}
    def __init__(s, f): s.fun = f
    def start(s, X, u): return {}
    def give(s, v, T, G, g, end): return dict(f=s.fun)
class Spring:
    """stored energy m (|F|^2 - 2)/2, plane, volume kept. Stress from the mean stretch of the step; share e of it read at the end"""
    stores = dict(F='stretch')
    def __init__(s, m, e=1., F0=np.eye(2)): s.m, s.e, s.F0 = m, e, np.array(F0, float)
    def start(s, X, u): return dict(F=np.repeat(s.F0[None], len(X), 0))
    def give(s, v, T, G, g, end):
        Fm = np.linalg.solve(np.eye(2)-T/2*G, v['F']); B = s.m*Fm@Fm.transpose(0, 2, 1); t = T/4*(B[:, 0, 0]+B[:, 1, 1]); e = 2*G[:, 0, 0]; g = G[:, 0, 1]+G[:, 1, 0]        # t (the same rubbing twice): the part that follows the speed is solved for, what it was at the guess taken off
        return dict(eta=t*(1+s.e*end), sig=np.stack([B[:, 0, 0]-B[:, 1, 1]-2*t*e, B[:, 0, 1]-t*g], 1))
    def loss(s, v, T, G):
        """what the share read at the end takes away, a unit time"""
        Fm = np.linalg.solve(np.eye(2)-T/2*G, v['F']); return s.e*T/4*s.m*(Fm**2).sum((1, 2))*(4*G[:, 0, 0]**2+(G[:, 0, 1]+G[:, 1, 0])**2)
    def energy(s, v): return .5*s.m*((v['F']**2).sum((1, 2))-2)
class Melt(Spring):
    """spring that forgets: the kept stretch relaxes at rate r after each step (a new stuff, written after everything else)"""
    def __init__(s, m, r, **k): super().__init__(m, **k); s.r = r
    def after(s, v, T):
        b = v['F']@v['F'].transpose(0, 2, 1); q = np.exp(-s.r*T); b = q*b+(1-q)*np.eye(2); b /= np.sqrt(np.linalg.det(b))[:, None, None]; w, V = np.linalg.eigh(b); return dict(F=(V*np.sqrt(w)[:, None])@V.transpose(0, 2, 1))
class Heat:
    """a plain number a mass that spreads (heat, dissolved stuff): needs no stretch. law: how it is stored (field.py); fine: its cells"""
    def __init__(s, spread, start, name='heat', law='quad', fine=.25): s.name, s.fun, s.stores, s.smooth = name, start, {name: 'mass'}, {name: dict(spread=spread, law=law, fine=fine)}
    def start(s, X, u): return {s.name: s.fun(X)}
    def give(s, v, T, G, g, end): return {}
