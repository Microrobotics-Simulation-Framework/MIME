#!/usr/bin/env python3
"""set_lines: lines from a calibration run (no lines.json present: every test MEASURED). Identities and exact rows: line = MULT x the
floor (the largest unplanted value over both poses); the window is checked against the plants (line <= least plant value / 10).
Counts: equality per pose. Curved rows (consistent, not exact): a regression line, CURVED x the rung's own unplanted value, per rung
(Rule B, F0 10 Dec): it detects a change from the record and makes no accuracy claim.
usage: set_lines.py <small calib.jsonl> <duct lin calib.jsonl>  ->  lines.json = {"small": {...}, "duct": {...}}"""
import json, sys
MULT, CURVED = 100.0, 1.5
COUNTS = {'K0_volumes_nonpos': 'max', 'K_inertia_neg': 'max', 'dead_velocity_rows': 'max', 'saddle_S_neg': 'max', 'pressure_nulls': 'eq', 'G_nulls_dg': 'eq'}
CURV = {'K2_P_R_rimlayer', 'K3_L_R'}
R = [json.loads(l) for l in open(sys.argv[1])]; T = [r for r in R if r.get('stage') == 'test']
base = {}; plant = {}
for r in T:
    n = r['name']
    if '@' in n:
        plant.setdefault(n.split('@')[0], []).append(r['value'])
    else:
        base.setdefault(n, {})[r['pose']] = r['value']
L = {}
for n, v in base.items():
    if n in COUNTS:
        L[n] = dict(kind=COUNTS[n], line=(0.0 if COUNTS[n] == 'max' else v), note='count')
    elif n in CURV:
        L[n] = dict(kind='max', line=CURVED * max(v.values()), floor=max(v.values()), mult=CURVED, note='regression line (curved row): CURVED x this rung\'s own unplanted value; detects a change from the record, no accuracy claim')
    else:
        fl = max(v.values()); L[n] = dict(kind='max', floor=fl, mult=MULT, line=MULT * fl if fl > 0 else 1e-16, note='identity / exact rows')
    if n in plant and L[n]['kind'] == 'max':
        pm = min(plant[n]); L[n]['plant_min'] = pm; L[n]['window_ok'] = bool(L[n]['line'] <= pm / 10)
Ld = json.loads(json.dumps(L))
for r in (json.loads(l) for l in open(sys.argv[2])):
    if r.get('stage') == 'test' and r['name'] in CURV:
        Ld[r['name']].setdefault('_v', {})[r['pose']] = r['value']
for n in CURV:
    v = Ld[n].pop('_v'); assert set(v) == {'centred', 'off'}, (n, v)
    Ld[n].update(line=CURVED * max(v.values()), floor=max(v.values()), mult=CURVED)
json.dump({'small': L, 'duct': Ld}, open('lines.json', 'w'), indent=1); print(json.dumps({'small': L, 'duct': {n: Ld[n] for n in CURV}}, indent=0)[:4000])
