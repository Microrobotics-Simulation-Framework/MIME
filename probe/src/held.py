"""held-out scenes from a seed: held.py make SEED N -> held.json ; the runner reads them by name heldK"""
import sys, json, numpy as np, iface, geo
from iface import box
def seg(a, b, c, d):
    f = lambda p, a, b: np.hypot(*(a+np.clip((p-a)@(b-a)/((b-a)@(b-a)), 0, 1)*(b-a)-p)); return min(f(a, c, d), f(b, c, d), f(c, a, b), f(d, a, b))
def gap(P, Q): return min(seg(P[i], P[(i+1) % len(P)], Q[j], Q[(j+1) % len(Q)]) for i in range(len(P)) for j in range(len(Q)))
def meet(P, Q):
    for A in (P, Q):
        for i in range(len(A)):
            e = A[(i+1) % len(A)]-A[i]; n = np.array([e[1], -e[0]]); a, b = P@n, Q@n
            if a.max() < b.min() or b.max() < a.min(): return False
    return True
if __name__ == '__main__':
    NB = int(sys.argv[3]) if len(sys.argv) > 3 else 0; r = np.random.default_rng(int(sys.argv[1])); O = []; R = np.array(iface.rect(0, 0, 9, 6), float)
    while len(O) < int(sys.argv[2]):
        n = NB or 1+len(O) % 2; B = [(r.uniform(1.2, 7.8), r.uniform(.8, 5.2), r.uniform(1, 3), float(np.exp(r.uniform(np.log(.005), np.log(.6)))), r.uniform(0, np.pi)) for _ in range(n)]; P = [np.array(box((b[0], b[1]), b[2], b[3], b[4])['rim'][0]) for b in B]
        if any((p < .02).any() or (p > [8.98, 5.98]).any() for p in P): continue
        if any(meet(P[i], P[j]) for i in range(n) for j in range(i)): continue
        g = min([min(p.min(), (np.array([9, 6])-p).min()) for p in P]+[gap(P[i], P[j]) for i in range(n) for j in range(i)])
        if not .02 < g < 1: continue
        if NB and sorted(gap(P[i], P[j]) for i in range(n) for j in range(i))[1] > .8: continue
        O.append(dict(B=B, gap=g, off=r.uniform(0, 1, 2).tolist()))
    json.dump(O, open('heldb.json' if NB else 'held.json', 'w'))
    for i, o in enumerate(O): print(i, 'gap %.3f' % o['gap'], [np.round(b, 3).tolist() for b in o['B']])
