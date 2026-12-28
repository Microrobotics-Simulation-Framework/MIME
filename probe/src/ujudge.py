"""as sjudge.py, with the scenes and marches of scu.py added; -t LIST: truth on two meshes only"""
import sys, json, numpy as np, mscene as ms, sown, scu, scx
O, M = ms.openset, ms.marches
class Rest(dict):
    def __missing__(s, n): p, a, k = n.split('-'); return (scu if p == 'scu' else scx if p == 'scx' else sown).rest(int(a))[k]
class Mar(dict):
    def __missing__(s, n): p, a, k = n.split('-'); return (scu if p == 'scm' else scx if p == 'scy' else sown).paths(int(a))[k]
ms.openset = lambda: Rest(O()); ms.marches = lambda: Mar(M())
import mjudge
if __name__ == '__main__':
    if sys.argv[1] == '-t':
        import mref
        for n, sc in mjudge.scenes(sys.argv[2:]):
            z = .4 if any(b['mat']['lam'] is not None for b in sc['bodies']) else .7; a, b = (mref.sample(sc, mref.Ref(sc, q)) for q in (z, .6*z)); m = len(a['P']); e = np.linalg.eigvals(np.linalg.solve(b['P'], a['P'])).real-1; f = lambda k: float(np.sqrt(((a[k]-b[k])**2).sum((1, 2))[:m]/(b[k]**2).sum((1, 2))[:m]).max())
            print(json.dumps(dict(truth=n, power=float(abs(e).max()), flow=f('A'), near=f('B'), sides=len(sc['bodies'][0]['poly']))), flush=True)
    else: mjudge.main()
