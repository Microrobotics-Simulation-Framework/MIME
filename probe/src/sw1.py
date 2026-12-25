"""1-D sweep: python sw1.py GROUP -> out/GROUP.jsonl (one row a case; each case at leaf size H and H/2)."""
import numpy as np, json, sys, os
import film1d as f
grp = sys.argv[1]; os.makedirs('out', exist_ok=True); rows = []
SH = (0.013, 0.0467, 0.0911)

def both(g, lv, lam, tag, drop=(), droprow=False):
    r = f.run(g, lv, lam, drop=drop, droprow=droprow)
    lv2 = f.halve(lv); d2 = tuple(2 * k for k in drop) + tuple(2 * k + 1 for k in drop)
    r2 = f.run(g, lv2, lam, drop=d2, droprow=droprow)
    r.update(tag); r['Fh2'] = r2['Fh']; r['Urep2'] = r2['Urep']; r['L2'] = r2['L']; rows.append(r)
    print(json.dumps(r), flush=True)

def wav(g0, eps, lam, ph=0.3):
    return lambda x: g0 * (1 + eps * np.sin(2 * np.pi * x / lam + ph))

def round_g(g0, R=6.0):
    return lambda x: g0 + R - np.sqrt(R * R - x * x)

if grp == 'wavy':
    H = 1 / 8
    for g0 in (1e-3, 1e-4):
        for eps in (0.1, 0.2, 0.3):
            for ratio in (8, 4, 2, 1, 0.5, 0.25, 0.125):       # wave length over leaf
                for sh in SH:
                    lam = H * ratio
                    both(wav(g0, eps, lam), f.leaves_uniform(-4, 4, H, sh * H * 8), lam, dict(case='wavy', g0=g0, eps=eps, ratio=ratio, sh=sh, H=H))
elif grp == 'conv':
    lam = 1 / 8
    for H in (1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64, 1 / 128):
        both(wav(1e-3, 0.3, lam), f.leaves_uniform(-4, 4, H, 0.013), lam, dict(case='conv', g0=1e-3, eps=0.3, ratio=lam / H, H=H))
elif grp == 'flat':
    for g0 in (1e-2, 1e-3, 1e-4):
        for sh in SH:
            both(wav(g0, 0.0, 1.0), f.leaves_uniform(-4, 4, 1 / 8, sh), 1.0, dict(case='flat', g0=g0, sh=sh))
elif grp == 'round':
    for g0 in (1e-2, 1e-3, 1e-4):
        g = round_g(g0)
        for sh in SH[:2]:
            full = f.leaves_rule(g, -5, 5, sh)
            kfull = int(round(np.log2(1 / min(b - a for a, b in full if abs(a) < 4 and abs(b) < 4))))
            for miss in (0, 1, 2, 3, 4, 5):
                lv = full if miss == 0 else f.leaves_rule(g, -5, 5, sh, cap=kfull - miss)
                both(g, lv, 1e9, dict(case='round', g0=g0, sh=sh, miss=miss, kfull=kfull))
elif grp == 'sliver':
    H = 1 / 8
    for eps, ratio in ((0.0, 8), (0.3, 1), (0.3, 4)):
        for fr in (1e-3, 1e-6, 1e-9, 0.5):
            lam = H * ratio
            both(wav(1e-3, eps, lam), f.leaves_uniform(-4, 4, H, -4 + fr * H), lam, dict(case='sliver', eps=eps, ratio=ratio, frac=fr))
elif grp == 'drop':
    H = 1 / 8
    for eps, ratio in ((0.0, 8), (0.3, 4), (0.3, 1)):
        for every in (16, 8, 4):
            lam = H * ratio; lv = f.leaves_uniform(-4, 4, H, 0.013)
            both(wav(1e-3, eps, lam), lv, lam, dict(case='drop', eps=eps, ratio=ratio, every=every), drop=tuple(range(7 % every, len(lv), every)))
    g = round_g(1e-3); lv = f.leaves_rule(g, -5, 5, 0.013)
    for every in (16, 8, 4):
        both(g, lv, 1e9, dict(case='drop', eps=-1, ratio=0, every=every), drop=tuple(range(3, len(lv), every)))
if grp == 'drop2':
    H = 1 / 8
    for eps, ratio in ((0.3, 4), (0.3, 2), (0.3, 1), (0.2, 0.25)):
        for every in (16, 4, 1):
            lam = H * ratio; lv = f.leaves_uniform(-4, 4, H, 0.013)
            both(wav(1e-3, eps, lam), lv, lam, dict(case='drop2', eps=eps, ratio=ratio, every=every, g0=1e-3), drop=tuple(range(7 % every, len(lv), every)), droprow=True)
    for g0 in (1e-2, 1e-3):
        g = round_g(g0); lv = f.leaves_rule(g, -5, 5, 0.013)
        for every in (16, 4, 1):
            both(g, lv, 1e9, dict(case='drop2', eps=-1, ratio=0, every=every, g0=g0), drop=tuple(range(3 % every, len(lv), every)), droprow=True)
json.dump(rows, open('out/%s.json' % grp, 'w'))
