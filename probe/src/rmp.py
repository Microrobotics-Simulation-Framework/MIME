"""small bodies: the flat ramp of levels on and off, cells at the body x times the rule's, two lattice places"""
from scn import *
FO['xfade'] = dict(ALL, fade=0)
def go(k):
    kind, b, s, M, ng, o0 = scene(k); R, I = refs(b, (.35,))[0]
    for i in range(2):
        o = o0+i*np.array([.31, .17])
        for f in (1., .84, .71, .59, .5, .25):
            for nm in ('all', 'xfade'):
                A, S = lattice(b, s, FO[nm], o, 1., f, 5); st = [z for z in getattr(S, 'st', {}).values()]; out(test='ramp', k=k, i=i, f=f, form=nm, d=np.round(np.diag(A)/np.diag(R)-1, 5).tolist(), half=sum(1e-3 < z < .999 for z in st), least=min(st, default=1), N=S.N)
if __name__ == '__main__':
    for x in sys.argv[1:]: go(int(x))
