"""the present lean form on my rest scenes. python uni.py OUT scene"""
import sys, json, time, bench, mform_r6uni as F
o = open(sys.argv[1], 'w')
for n in sys.argv[2:]:
    sc = bench.opens()[n]; r = bench.ref(sc); t = time.time(); f = F.solve(sc, 1.); d = dict(s=n, **bench.score(sc, f, r), i=f.info, sec=round(time.time()-t, 1)); print(json.dumps(d), flush=True); o.write(json.dumps(d)+'\n')
