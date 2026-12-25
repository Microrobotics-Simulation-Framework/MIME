"""one time step of the plane flow round moving rigid bodies: backward Euler, old field read as a function, transport by a norm-keeping step"""
import numpy as np
from pr import *
from p4cells import Ratio
def space(bodies, o, n, h=1., f=1., rho=0., old=None, ng=9, ramp=None, mu=1., mass=None, dt=None):
    """bodies: outlines (first the room). f < 1: every asked size smaller by f"""
    b = [q for q in bodies if not q.outer]; S = Space([Src(q.t/1.2, q) for q in b], bodies, Ratio(bodies, h, f), o, n, h=h, old=old, mu=mu, rho=rho, ng=ng, ramp=ramp, dt=dt).matrices()
    if rho: S.bodymass([(0., 0.)]*(S.nm//3) if mass is None else mass)
    return S
def start(S, q):
    """slow flow of the given motions, as first field"""
    S.resist(); return S.u@q
def step(old, u, S, q, dt, carry=False, load=None):
    """new field on S from field u on old; q: motions at the new time (n x 3 numbers), None where free. Returns field, force on every body, energy balance"""
    ut = old.transport(u, dt) if carry else u; c = old.at(S.X, [ut])[0]; r = S.rho*(S.V[0].T@(S.W*c[:, 0])+S.V[1].T@(S.W*c[:, 1])); r[2*S.ns:] += S.mb[2*S.ns:]*ut[2*old.ns:]
    E0 = .5*u@old.MM@u; K = S.MM/dt+S.A; n = 2*S.ns; free = np.array([z is None or not np.isfinite(z) for z in q], bool); fr = np.r_[np.arange(n), n+np.where(free)[0]]; v = np.zeros(S.N); v[n:] = [0. if z else x for z, x in zip(free, q)]
    b = r/dt
    if load is not None: b = b.copy(); b[n:] += load
    x, p = S.kkt(K, fr)((b-K@v)[fr][:, None], -(S.B@v)[:, None]); v[fr] = x[:, 0]; F = (K@v-r/dt+S.B.T@p[:, 0])[n:]; E1 = .5*v@S.MM@v
    return v, F, (E1-E0-dt*F@v[n:])/max(E0, 1e-300)
