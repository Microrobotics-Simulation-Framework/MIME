"""arm.py out kind Re key=val ...   kinds: sweep, fast, energy, eig"""
from lev2 import *
out, kind, Re = sys.argv[1], sys.argv[2], float(sys.argv[3]); k = dict(a.split('=') for a in sys.argv[4:])
ns = [int(x) for x in k.get('n', '5,20,80,320,1280').split(',')]; forms = k.get('forms', 'snap,fade,klin,klin2,kc1,kflat,kflat4,still,coarse').split(',')
Rp, Wd, Nc, tr = float(k.get('Rp', 2.6)), float(k.get('W', 1)), int(k.get('Nc', 12)), int(k.get('tr', 1)) == 1
rig = Rig(Nc=Nc, Re=Re, transport=tr); f = open(out, 'w'); X0 = (Nc/2-1.37, Nc/2+.13)
def put(o): o.update(Re=Re, kind=kind, Rp=Rp, W=Wd, tr=tr); f.write(json.dumps(o)+'\n'); f.flush(); print(o, flush=True)
if kind == 'sweep':
    for n in ns:
        F0, E0, o = one(rig, 'full', n, X0=X0); put(o)
        for m in forms:
            if m == 'still':     # no event: the patch stands still and is wide enough for the whole path
                sv = Rig.strength; mid = (X0[0]+1.25, X0[1]); rig.strength = lambda X, a, b, c: sv(rig, mid, a+1., b, c)
                F, E, o = one(rig, 'kflat', n, F0, X0=X0); del rig.strength; o['form'] = 'still'
            else: F, E, o = one(rig, m, n, F0, X0=X0, Rp=Rp, Wd=Wd)
            put(o)
if kind == 'fast':
    for n in ns:
        F0, E0, o = one(rig, 'full', n, X0=X0); put(o)
        for c in (0, 2, 8, 32):
            for m in forms:
                F, E, o = one(rig, m, n, F0, X0=X0, Wd=Wd, Rfun=lambda t: Rp+.3+.5*np.sin(2*np.pi*c*t)); o['cyc'] = c; put(o)
if kind == 'energy':
    for n in ns:
        for m in ['full']+forms:
            F, E, o = one(rig, m, n, X0=X0, Rp=Rp, Wd=Wd, stop=.9); i = int(np.ceil(.9*n))+1; r = np.diff(E[i:])/E[i:-1]
            o.update(rises=int((r > 1e-12).sum()), steps=len(r), worst=float(r.max()), left=float(E[-1]/E[i])); put(o)
