#!/usr/bin/env python3
"""set_lines_fast (eng84): lines for suite/fast.py from calibration runs with no lines (every value MEASURED), by set_lines.py's
rules: identities and exact rows MULT x the floor (the largest unplanted value over the runs' poses); counts by equality per pose;
curved rows (Rule B) CURVED x the rung's own value. usage: set_lines_fast.py <rung> <calib.jsonl> [...] -> lines_fast.json[rung]"""
import json, sys, os
MULT, CURVED = 100.0, 1.5
COUNTS = {'K0_volumes_nonpos': 'max', 'K_inertia_neg': 'max', 'dead_velocity_rows': 'max', 'saddle_S_neg': 'max', 'pressure_nulls': 'eq',
          'G_nulls_dg': 'eq', 'dup_rows': 'eq'}
CURV = {'K2_P_R_rimlayer', 'K3_L_R'}
ROUNDING = 64 * 2.0 ** -52                           # lead85: a curved row's value at or under 64 eps (1.4e-14) is rounding, not a
                                                    # quadrature residual (the lift cases' K3_L_R: 5.1e-16 on the laptop, 8.8e-16 on a
                                                    # runner, where Rule B's 1.5x failed (probe g1ra-a); their K2_P_R_rimlayer 3.7e-15)
MEASURED_ONLY = {'Korn_strain_over_grad'}           # d11's Korn line stays MEASURED (smaller is worse; no bar yet)
rung = sys.argv[1]; base = {}; plant = {}
for f in sys.argv[2:]:
    for r in (json.loads(l) for l in open(f)):
        if r.get('stage') != 'test':
            continue
        n = r['name']
        if n.split('@')[0] in MEASURED_ONLY:
            continue
        if '@' in n:
            plant.setdefault(n.split('@')[0], []).append(r['value'])
        else:
            base.setdefault(n, {})[r['pose']] = r['value']
L = {}
for n, v in base.items():
    if n in COUNTS:
        L[n] = dict(kind=COUNTS[n], line=(0.0 if COUNTS[n] == 'max' else v), note='count')
    elif n in CURV and max(v.values()) > ROUNDING:
        L[n] = dict(kind='max', line=CURVED * max(v.values()), floor=max(v.values()), mult=CURVED, note='regression line (curved row, Rule B)')
    elif n in CURV:   # lead85: a curved row at rounding carries no quadrature residual to regress on; its value is the machine's
        fl = max(v.values()); L[n] = dict(kind='max', floor=fl, mult=MULT, line=MULT * fl, note='curved row at rounding: identity rule')
    else:
        fl = max(v.values()); L[n] = dict(kind='max', floor=fl, mult=MULT, line=MULT * fl if fl > 0 else 1e-16, note='identity / exact rows')
    if n in plant and L[n]['kind'] == 'max':
        pm = min(plant[n]); L[n]['plant_min'] = pm; L[n]['window_ok'] = bool(L[n]['line'] <= pm / 10)
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lines_fast.json')
SL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lines.json')
slow = (json.load(open(SL)) if os.path.exists(SL) else {}).get(rung, {})
L = {n: v for n, v in L.items() if n not in slow}          # a rung the slow suite has lines for keeps them: only the fast tier's own here
A = json.load(open(P)) if os.path.exists(P) else {}; A[rung] = L; json.dump(A, open(P, 'w'), indent=1)
print(json.dumps(L, indent=0)[:3000])
