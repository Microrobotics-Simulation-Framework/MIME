"""control: with no pair declared the changed time stepper gives the unchanged one's numbers"""
import sys, json, numpy as np, carry, con, cases, cases25 as C
out, steps = sys.argv[1], int(sys.argv[2]); O = []
for name in sys.argv[3:]:
    c = cases.get(name); pose = C.poses(name.split('+')[0])[1]; A = carry.run(c, pose, steps=steps)
    for ref in (4, 25):
        B = con.run(cases.get(name), pose, steps=steps, ref=ref); q = dict(case=name, ref=ref, stop=[A['stop'], B['stop']], steps=[A['steps'], B['steps']])
        for k in ('E', 'diss', 'Q2', 'W', 'ledger', 'parea'):
            a, b = np.array(A[k], float), np.array(B[k], float); n = min(len(a), len(b)); q[k] = float(np.abs(a[:n] - b[:n]).max() / max(np.abs(a).max(), 1e-300))
        q['its'] = [A['its'], B['its']]; O.append(q); print(q, flush=True)
json.dump(O, open(out, 'w'))
