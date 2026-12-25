"""many settings in one arm: python sweep.py OUT.jsonl ref|hold 'a=1,b=2' 'a=2' ...   every value list x/y/z is expanded; common settings first as '@a=1,b=2'"""
import sys, json, itertools, time
import ref, hold
def expand(q):
    z = [p.split('=') for p in q.split(',') if p]; return [[f'{k}={v}' for (k, _), v in zip(z, vs)] for vs in itertools.product(*[v.split('/') for _, v in z])]
if __name__ == '__main__':
    out, kind, *A = sys.argv[1:]; com = [q for a in A if a[0] == '@' for q in a[1:].split(',')]; D = ref.DEF if kind == 'ref' else hold.DEF
    for a in A:
        if a[0] == '@': continue
        for c in expand(a):
            o = ref.args(com + c, D); t = time.time()
            try: r = (ref.hard(o)[1] if o['mode'] == 'hard' else ref.solve2(o)[1] if o['mode'] == 'dual' else ref.solve3(o)[1] if o['mode'] == 'path' else ref.solve(o)[3]) if kind == 'ref' else hold.run(o, log=False)[3]
            except Exception as e: r = dict(error=repr(e))
            r.update(opt=o, tag=','.join(c), secs=time.time() - t); open(out, 'a').write(json.dumps(r, default=float) + '\n'); print(r['tag'], {k: v for k, v in r.items() if k not in ('hist', 'opt', 'tag')}, flush=True)
