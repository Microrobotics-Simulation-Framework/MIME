"""true value and slopes at given places of the design problems. python tj.py out.jsonl "tag prob x1 x2 / .." """
import sys, json, opt, numpy as np
fo = open(sys.argv[1], 'a')
for l in sys.argv[2].split('/'):
    tag, i, a, b = l.split(); F = opt.Ref(int(i), .4); f = F.f(np.array([float(a), float(b)])); r = dict(tag=tag, prob=int(i), x=[float(a), float(b)], f=f, g=F.G.tolist()); fo.write(json.dumps(r)+'\n'); fo.flush(); print(r, flush=True)
