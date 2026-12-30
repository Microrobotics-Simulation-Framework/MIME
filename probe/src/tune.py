"""tune.py: the same frozen form with ONE declared number times .5 or 2. python tune.py LIST.json RES.jsonl SHARE OF [scenes ...]
LIST.json: {"entry": file, "files": [module files patched, in import order], "nums": [[name, module, old text, new text with {v}, value, whole number?], ...]}
The frozen files are read and changed in memory only; every old text must be there exactly once (or as often as said). Scenes at whole cells through the frozen judge."""
import sys, os, json, time, types, importlib, traceback, numpy as np
import score8; from scene8 import Scene
J = json.load(open(sys.argv[1])); out = sys.argv[2]; a, n = int(sys.argv[3]), int(sys.argv[4]); scenes = sys.argv[5:]; HERE = os.path.dirname(os.path.abspath(__file__))
def load(patch=None):
    for f in J['files']: sys.modules.pop(f[:-3], None)
    for f in J['files']:
        t = open(os.path.join(HERE, f)).read()
        if patch and patch[1] == f:
            k = patch[6] if len(patch) > 6 else 1; assert t.count(patch[2]) == k, (patch[0], t.count(patch[2])); t = t.replace(patch[2], patch[3])
        m = types.ModuleType(f[:-3]); m.__file__ = os.path.join(HERE, f); sys.modules[f[:-3]] = m; exec(compile(t, f, 'exec'), m.__dict__)
    return sys.modules[J['entry'][:-3]]
def text(v): return repr(float('%.12g' % v))
jobs = [(None, 1.)]+[(p, f) for p in J['nums'] for f in (.5, 2.)]
if __name__ == '__main__':
    if n == 0:                                     # check only: every patch loads
        for p, f in jobs: load(p and p[:3]+[p[3].replace('{v}', str(int(round(p[4]*f))) if p[5] else text(p[4]*f))]+p[4:]); print(p and p[0], f, 'ok')
        sys.exit()
    for p, f in jobs[a::n]:
        v = None if p is None else int(round(p[4]*f)) if p[5] else p[4]*f
        for sc in scenes:
            S = Scene('scenes/%s.json' % sc); z, own = score8.refer(S); t = time.time(); d = dict(num=p and p[0], factor=f, value=v, scene=sc)
            try: F = load(p and p[:3]+[p[3].replace('{v}', str(v) if p[5] else text(v))]+p[4:]); r = F.solve(S, 1.); c = score8.compare(S, r['P'], z['P']); d.update(worst=c['worst'], mix=c['mix'], single=c['single'], hold=c.get('hold_vector'), n=r.get('n'), warn=r.get('warn'))
            except Exception as ex: traceback.print_exc(); d['failed'] = repr(ex)[:200]
            d['sec'] = round(time.time()-t, 1); print(json.dumps(d), flush=True); open(out, 'a').write(json.dumps(d)+'\n')
