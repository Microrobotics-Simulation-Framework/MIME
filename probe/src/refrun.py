"""python refrun.py OUT.jsonl SET I N: the reference at the distinct (n, seed, x) of a set, two truncations"""
import sys, json, time, jobs, field as fl, ref
I = lambda n: [[m] + [(0, 0, 0)] * n for m in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
if __name__ == '__main__':
    q = sorted({(j['n'], j['seed'], j['x']) for z in sys.argv[2].split(',') for j in jobs.SETS[z]()})
    for n, s, x in q[int(sys.argv[3])::int(sys.argv[4])]:
        D = [(x, 0., 1.)] + fl.field(s, n)
        for k in (((28, 20, 2.2), (34, 24, 2.)) if "hi" in sys.argv else ((16, 12, 3.), (22, 16, 2.5))):
            t = time.time(); F, e, sh = ref.solve(D, fl.RC, I(n), *k[:2], np_=k[2]); open(sys.argv[1], 'a').write(json.dumps(dict(n=n, seed=s, x=x, trunc=k, K=F[:, 0].T.tolist(), F=F[:, 1:].tolist(), miss=e, size=sh, wall=round(time.time() - t, 1))) + '\n'); print(n, s, x, k, e, sh, round(time.time() - t, 1), flush=True)
