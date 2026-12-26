"""run.py SCENE 'h,..' [opt ..]: opts core=none|.5|r, out=TP, nq=8, see, a=0, cuts (rank cut sweep), noqr"""
import sys, time, json, numpy as np, soft, fem, scn
from scipy.linalg import eigh
def truth(S, mu, q=1., a=0.):
    if None in mu and len(mu) == 1: L = S['loads']; return fem.solve(S['room'], [np.asarray(b.geo) for b in S['bodies']], S['thick'], mu, lambda X, k: L(X, k)[:2], q=q, a=a)
    return fem.solve(S['room'], [np.asarray(b.geo) for b in S['bodies']], S['thick'], mu, S['loads'], q=q, a=a, rate=-1. if S['swell'] else None, wall=S['wall'])
def err(A, R): l = eigh((A+A.T)/2, (R+R.T)/2)[0]; return np.r_[100*(np.diag(R)/np.diag(A)-1), 100*(1/l[-1]-1), 100*(1/l[0]-1)]
def form(S, h, mu, **k):
    soft.RM = np.array([0., 0., 7., S['H']]); soft.ROOM = S['room']; soft.Loop.half = True
    for b, m in zip(S['bodies'], mu): b.mu = 1e6 if m is None else m
    return soft.Form(S['bodies'], h, off=S['off'], given=S['given'], ng=5 if len(S['bodies'][0].geo) <= 8 else 3, **k)
def swell(S, F, A, R, mu):
    own = mu[0]*soft.area(S['bodies'][0].geo); c = S['bodies'][0].c+[1e-6, 2e-6]; v = F.vel(c[None], 1)[0, 0]; i = np.argmin(((R['xy']-c)**2).sum(1)); n = len(R['xy']); z = np.array([R['U0'][i], R['U0'][n+i]]); return dict(spent=[F.diss, R['D']], less_own=100*((F.diss-own)/(R['D']-own)-1), drift=v.tolist(), drift_true=z.tolist(), flux=list(map(float, F.flux)))
if __name__ == '__main__':
    name = sys.argv[1]; hs = list(map(float, sys.argv[2].split(','))); op = sys.argv[3:]; kv = dict(x.split('=') for x in op if '=' in x); a = float(kv.get('a', 0)); done = {}
    for h in hs:
        S = scn.scene(name, h, kv.get('core', 'hand'), float(kv['e']) if 'e' in kv else None)
        if h == hs[0]: print('SCENE', name, json.dumps({k: round(v, 4) for k, v in S['what'].items()}), flush=True)
        for mu in S['mus']:
            if 'm' in kv and mu != S['mus'][int(kv['m'])]: continue
            for b in S['bodies']:
                if 'tied' in op: b.pieces = None; b.rigid()
            if 'tied' in op: mu = (None,)*len(mu)
            t = time.time()
            if mu not in done: r1, r2 = truth(S, mu, 1., a), truth(S, mu, .65, a); done[mu] = r2; print('REF', mu, r2['n'], 'own error % ', (100*(np.diag(r1['P'])/np.diag(r2['P'])-1)).round(3).tolist(), 'res %.0e' % r2['res'], *([100*(r1['D']/r2['D']-1)] if S['swell'] else []), flush=True)
            R = done[mu]; F = form(S, h, mu, out=kv.get('out', 'TP'), nq=int(kv.get('nq', 8)), see='see' in op, a=a, qr='qr' in op); A = F.solve(S['loads']); 
            if 'tied' in op: A = A[:2, :2]
            if S['swell']: A_ = A[1:, 1:]
            else: A_ = A
            d = dict(scene=name, opt=op, h=h, mu=mu, err=err(A_, R['P']).round(2).tolist(), unk=F.unk, rows=F.nrow, drop=F.dropped, least=float(F.least), pts=F.npt, sec=round(time.time()-t))
            if S['swell']: d.update(swell(S, F, A, R, mu))
            print('RES', json.dumps(d), flush=True)
            if a and not S['swell']: ar = soft.area(S['bodies'][0].geo); f = lambda P: ar/np.diag(P)[:2]-a; print('DENSE', h, mu, 'fluid force per mean speed (push, slide), % error', (100*(f(A_)/f(R['P'])-1)).round(2).tolist(), 'share of all', (f(R['P'])/(f(R['P'])+a)).round(3).tolist(), flush=True)
            if 'qr' in op:
                for c, dr, nr, P in F.solveqr(S['loads'], (1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14, 1e-16, 1e-18, 1e-20, 1e-23, 1e-26, 1e-29, 0.)): P = P[1:, 1:] if S['swell'] else P; print('QR', c, dr, nr, err(P, R['P']).round(3).tolist(), flush=True)
                print('SPECTRUM', [float('%.1e' % x) for x in F.spec[::-1][:40]], flush=True)
            if 'cuts' in op:
                for c in (1e-6, 1e-8, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16): A = F.solve(S['loads'], cut=c); print('CUT', c, F.dropped, err(A[1:, 1:] if S['swell'] else A, R['P']).round(3).tolist(), *([F.diss] if S['swell'] else []), flush=True)
