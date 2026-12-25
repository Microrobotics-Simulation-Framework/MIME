"""python one.py OUT.jsonl SEED MINUTES case ... : every part of every case in a process of its own, watched: stopped over 9.5 GB or over its share of time.
Parts F answer, L lower side, H lower side on half leaves, Z frozen lower side (thin only), E reference, V upper side with one check rule, U upper side as frozen (two check rules).
Order: all parts but U for every case, then U while time is left."""
import sys, os, json, time, subprocess
def part(argv):
    import numpy as np, go, set4
    go.run.case = set4.case; what, out, seed, c = argv[0], argv[1], int(argv[2], 0), int(argv[3]); j = set4.draw(seed)[c]
    if what == 'V': go.bnd.C['chk'] = ((12, 1e-7),)
    if what == 'E2':
        import conv, bie
        C, cen = conv.scene(set4.case(j)); V = []
        for f in (6., 4., 2.5):
            if len(bie.start(C, fac=f)) * bie.P < 6500: V.append(bie.resistance(C, cen, nmax=7000, rounds=7, fac=f, tol=1e-9))
        R, i = V[-1]; e = np.maximum(abs(np.diag(V[-2][0]) / np.diag(R) - 1), np.maximum(i['change'], i['asym'])); r = dict(R=(.5 * (R + R.T)).tolist(), err=e.tolist())
    else: r = dict(F=lambda: go.ans(j), L=lambda: go.low(go.bndf, j, 0), H=lambda: go.low(go.bndf, j, 1), Z=lambda: go.low(go.bnd, j, 0), E=lambda: go.ref(j), V=lambda: go.up(go.bndf, j), U=lambda: go.up(go.bndf, j))[what]()
    if 'R' not in r: raise ValueError(str(r)[:300])
    open(out, 'a').write(json.dumps(dict(case=c, what=what, seed=seed, **r)) + '\n'); print(c, what, np.diag(np.array(r['R'])).tolist(), r.get('err'), flush=True)
def rss(p):
    try: return int(next(l for l in open(f'/proc/{p}/status') if l.startswith('VmRSS')).split()[1]) / 1e6
    except Exception: return 0.
def watch(what, out, seed, c, limit):
    t = time.time(); log = open('part.log', 'w+'); p = subprocess.Popen([sys.executable, 'one.py', '-p', what, out, seed, c], stdout=log, stderr=subprocess.STDOUT); top = 0.; why = None
    while p.poll() is None:
        time.sleep(.25); m = rss(p.pid); top = max(top, m)
        if m > 9.5 or time.time() - t > limit: why = 'memory' if m > 9.5 else 'time'; p.kill(); p.wait()
    log.seek(0); s = log.read(); w = round(time.time() - t, 1); ok = p.returncode == 0
    if not ok: open(out, 'a').write(json.dumps(dict(case=int(c), what=what, error=why or s.strip().split('\n')[-1][:300], tb=s[-600:])) + '\n')
    open(out, 'a').write(json.dumps(dict(case=int(c), what='cost', of=what, wall=w, peak=round(top, 2), ok=ok, why=why)) + '\n'); print(s[-900:] if ok else s[-600:], '  wall', w, 'peak', round(top, 2), why, flush=True); return ok
if __name__ == '__main__':
    if sys.argv[1] == '-p': part(sys.argv[2:]); sys.exit()
    import set4
    out, seed, mins, cs = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]; end = time.time() + 60 * mins; H = set4.draw(int(seed, 0)); left = lambda: max(20., end - time.time())
    for c in cs:
        for w in 'FLH' + ('Z' if H[int(c)]['tag'] == 'thin' else '') + 'E':
            ok = watch(w, out, seed, c, min(900., left()))
            if w == 'E' and not ok: watch('E2', out, seed, c, min(900., left()))
    for c in cs: watch('V', out, seed, c, left() / 2)
    for c in cs: watch('U', out, seed, c, left())
