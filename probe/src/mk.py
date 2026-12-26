"""does the code's own warning come on at the middle of each line? python mk.py out.jsonl FORM first last"""
import sys, os, json
F = sys.argv[2]
if F == 'Z': sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tie'))
import scn
if F == 'P': import present as m
else: import zpot as m
fo = open(sys.argv[1], 'a')
for k in range(int(sys.argv[3]), int(sys.argv[4])):
    d = scn.draw(k)
    for i in (4, 16, 28): s = scn.line(1.)[i]; r = m.rest(scn.at(k, s, d), 1., tuple(d['off'])); o = dict(form=F, k=k, s=s, warn=bool(r['warn']), marks={a: float(b) for a, b in r['marks'].items() if b is not None}); fo.write(json.dumps(o)+'\n'); fo.flush(); print(o, flush=True)
