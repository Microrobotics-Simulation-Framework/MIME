#!/usr/bin/env python3
"""registry (lead87, int): the build's checks of engine.declared.REGISTRY, on one pose of a rung (default micro, centred). Seconds
to minutes: Geo builds only (the rule is checked by declared.check_rule, as core.assemble calls it, without assembling).
- REG_default_rule: the default Geo's rule is declared.LEAD_RULE and every length check passes (value 0 or 2).
- REG_outer_cell_fold90: the default outer cell equals 0.125 x fold90's hR, bit for bit, hR computed here by fold90's own code
  (an/fold90.py hr_cell, verbatim) on the build's coordinates (value: |tout - 0.125 hR| / tout).
- Plants that must stop (declared.Breach naming the entry): tout_fh 2.0 with no override (@plant_outer_cell); the Gram tie on the
  fold with no override (@plant_rule_gram); the as-built rim with no override (@plant_rule_asbuilt); 1.0 fold heights with the outer
  cell named but not the floor (@plant_floor_1fh); a declared hM of 0.3 (@plant_hR_over_hM, hR / hM about 2).
- Controls that must not stop: tout_fh 2.0 named (CTL_named_outer_cell, its override in the next record); the as-built rim named.
int4 (lead90): the outer cell c 0.2 (REG_outer_cell_fold90 reads declared.OUTER_C); the floor per cell; the skin by bowH, a refusal:
REG_skin_default (the default build meets both lines), REG@plant_skin_thin (bowH with t halved, not named: Breach 'skin'),
CTL_named_skin_rung (the rung's fractions named: builds), REG_skin_rung_fractions (the rung's fractions not named: MEASURED, whether
it stops; the old duct's skin must). det J against each cell's reference orientation: REG_orientation_ref (no cell of the default
build inverted at its centre), REG@plant_detJ_minority (one inner cell of the minority orientation turned inside out: Breach) and its
control CTL_detJ_minority_old_rule (lead89's rule, the cell's own centre sign, does not see it: the plant discriminates).
int5 (lead91): onebody's body rule: REG@plant_body_rule_unnamed (the sphere rule, not named: Breach 'body_rule'), CTL_named_body_rule
(the sphere control named: passes, its override in the record), REG_body_geometry (d_geo, MEASURED). The step's layer (layer_delta,
h1 <= 1.7 delta at s > 0, checked at core.assemble): REG_layer_default_s0 (s 0: exempt by the formula), REG_layer_default_s1381 (int5:
MEASURED; int6: a test, below), REG@plant_layer_2p5delta (bowH scaled to h1 = 2.5 delta, the
skin named, s 1381: core.assemble raises Breach 'layer_delta'), CTL_layer_2p5delta_s0 (the same build at s 0 meets it),
CTL_layer_1p6delta (h1 = 1.6 delta at s 1381 meets it: the line discriminates), CTL_named_layer (the plant named: passes).
int6 (lead92): REG_layer_default_s1381 is the refusal itself (PASS iff the default build at s 1381 refuses on layer_delta naming both
lines, the skin's bow line and the layer line: declared.Breach.lines); REG_layer_default_s100 (MEASURED: whether it meets both at s 100).
The end-node rule (end_nodes) is checked at engine.fold.end_rule and the read-out, after assembly: the suites' builds carry it.
usage: python -I -B suite/registry.py <out.jsonl> [rung] [pose]; exit 0 only if every test passes and every plant stops."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
from engine import rt, declared, fold   # noqa: E402
from engine.rt import put   # noqa: E402
from engine.core import setup, Geo, calibrate, assemble   # noqa: E402
import suite as su   # noqa: E402

RES = []
LAST = {}                                                 # int5: the last build's sp3 (calibrate's input: mu = c_L, as core.assemble reads it)


def say(name, verdict, **rec):
    RES.append((name, verdict)); put(stage='test', name=name, verdict=verdict, **rec, ok=True); print('TEST', name, verdict, flush=True)


def hr_cell_fold90(G):
    """an/fold90.py's hr_cell, verbatim (fold90, wave 84): the reference the engine's rule is checked against"""
    oc = fold.outer_cells(G); top = G.XR[G.vnR[oc]].reshape(len(oc), 3, 3, 3, 3)[:, :, :, 2]
    return np.stack([np.linalg.norm(top[:, 2, 0] - top[:, 0, 0], axis=-1), np.linalg.norm(top[:, 2, 2] - top[:, 0, 2], axis=-1),
                     np.linalg.norm(top[:, 0, 2] - top[:, 0, 0], axis=-1), np.linalg.norm(top[:, 2, 2] - top[:, 2, 0], axis=-1)], 1).mean(1)


def geo(rung, pose, hM=None, sigma=None, **kw):
    tag = rt.JOB.get('tag'); rt.JOB.clear(); rt.JOB.update(dict(rung, pose=pose, tag=tag))
    declared.set_override(None); a, T, B_, sp3, M = setup(su.POSES[pose]); rt.EXACT[0] = True; LAST['sp3'] = sp3
    if hM is not None:
        rt.JOB['hM'] = hM
    if sigma is not None:                                 # int3: the job's hold strength (declared.sigma reads it)
        rt.JOB['sigma'] = sigma
    return Geo(a, B_, M, (a['xbs'][0], a['cy'], a['cz']), **kw)


def stops(name, entry, build, after=None):
    try:
        G = build()
        if after:
            for k, v in after.items():
                setattr(G, k, v)
            declared.check_rule(G, fold.LIFT_SUB); declared.check_body(G)      # int5: the build's two rule checks, as core.assemble
        say(name, 'MISSED', entry=entry)
    except declared.Breach as e:
        say(name, 'DETECTED' if e.entry == entry else 'MISSED', entry=entry, stopped_on=e.entry, measured=e.measured, line=e.line, msg=str(e)[:300])


def main():
    out = sys.argv[1]; rung_name = sys.argv[2] if len(sys.argv) > 2 else 'micro'; pose = sys.argv[3] if len(sys.argv) > 3 else 'centred'
    import fast   # noqa: E402  (the micro rung's keys)
    rung = fast.FAST_RUNGS.get(rung_name) or su.RUNGS.get(rung_name) or json.load(open(os.path.join(HERE, 'rungs.json')))[rung_name]
    t0 = time.time(); rt.start(dict(tag=f'registry-{rung_name}'), out, echo=False)
    put(stage='start', sha256=su.code_sha(), argv=sys.argv[1:], registry=sorted(declared.REGISTRY), checked=list(declared.CHECKED), ok=True)
    G = geo(rung, pose); rule = declared.check_rule(G, fold.LIFT_SUB)
    bad = [k for k, v in G.registry.items() if v.get('ok') is False] + ([] if rule['value'] == declared.LEAD_RULE and rule['ok'] else ['rim_rule'])
    say('REG_default_rule', 'PASS' if not bad else 'FAIL', value=float(2 * len(bad)), rule=rule, checks=G.registry, bad=bad)
    hR = float(np.median(hr_cell_fold90(G))); tout = G.colinfo['tout']; d = abs(tout - declared.OUTER_C * hR) / tout
    say('REG_outer_cell_fold90', 'PASS' if d == 0.0 else 'FAIL', value=d, tout=tout, hR_fold90=hR, hR_engine=G.hR, c=declared.OUTER_C)
    # int4: each cell's reference orientation; a minority inner cell inverted at its centre (the check reads it turned inside out)
    nci = int((G.osg != G.osg_ref).sum()); maj = 1.0 if (G.osg_ref > 0).sum() >= (G.osg_ref < 0).sum() else -1.0
    say('REG_orientation_ref', 'PASS' if nci == 0 else 'FAIL', value=float(nci), n_minority_ref=int((G.osg_ref != maj).sum()), n_cells=int(len(G.fc)))
    oc = fold.outer_cells(G); ic = np.setdiff1d(np.arange(len(G.fc)), oc); mi = ic[G.osg_ref[ic] != maj]
    if len(mi):
        e = int(mi[0]); stops('REG@plant_detJ_minority', 'detJ_cells', lambda: declared.check_cells(G, plant=dict(invert=e)))
        try:
            r0 = declared.check_cells(G, plant=dict(invert=e), ref=False)['detJ_cells']; say('CTL_detJ_minority_old_rule', 'PASS', cell=e, record=r0,
                                                                                            note="lead89's rule (centre sign) does not see the plant")
        except declared.Breach as ex:
            say('CTL_detJ_minority_old_rule', 'FAIL', cell=e, stopped_on=ex.entry, note="lead89's rule saw the plant: it does not discriminate")
    else:
        say('REG@plant_detJ_minority', 'MISSED', note='no inner cell in the minority orientation to plant')
    # int7 (lead93, F0's brief W84_INT7 item 3): a folded outer cell turned inside out (its layers and fold weights mirrored: det J
    # changes sign at every rule point) must stop on det J every run, whatever the thickness lines say
    oc_f = fold.folded_cells(G)
    stops('REG@plant_detJ_folded', 'detJ_cells', lambda: declared.check_cells(G, plant=dict(invert=int(oc_f[0]))))
    sk = G.registry['skin']; say('REG_skin_default', 'PASS' if sk['ok'] and not sk['skin_lines_broken'] else 'FAIL', value=sk['value'], skin=sk,
                                 fold_floor=G.registry['fold_floor'])
    # int5 (lead91): onebody's body rule on the default build (the sphere rule unnamed must stop; d_geo recorded)
    say('REG_body_geometry', 'MEASURED', body_geometry=G.registry['body_geometry'])
    G.body_rule = 'sphere'
    try:
        declared.check_body(G); say('REG@plant_body_rule_unnamed', 'MISSED', entry='body_rule')
    except declared.Breach as e:
        say('REG@plant_body_rule_unnamed', 'DETECTED' if e.entry == 'body_rule' else 'MISSED', entry='body_rule', stopped_on=e.entry, msg=str(e)[:300])
    G.body_rule = 'skin'
    # int5 (lead91): the step's layer, h1 <= 1.7 delta (declared.check_layer, as core.assemble calls it: s the job's, mu calibrate's c_L)
    b, mco, bco = calibrate(LAST['sp3']); mu = float(b[0]); s_ = declared.S1381; dl = (mu / s_) ** 0.5
    r0 = declared.check_layer(G, 0.0, mu)
    say('REG_layer_default_s0', 'PASS' if (r0['ok'] and r0['value'] == 0.0 and r0['exempt']) else 'FAIL', value=r0['value'], layer=r0)
    q0 = declared.first_layer(G)['h1'] / dl
    # int6 (lead92, F0's brief W84_INT6 item 4): the refusal itself is the row: the default build at s 1381 must refuse on layer_delta,
    # naming both lines (the skin's bow line and the layer line, Breach.lines); at s 100 whether it meets both (MEASURED)
    try:
        r1 = declared.check_layer(G, s_, mu); say('REG_layer_default_s1381', 'FAIL', stopped=False, h1_over_delta=q0, layer=r1,
                                                    note='the default build at s 1381 must refuse (int5: the two lines cannot both be met at n 2)')
    except declared.Breach as e:
        ln_ = getattr(e, 'lines', None) or {}; named = bool(e.entry == 'layer_delta' and 'skin_bow_line_t_min' in ln_ and 'layer_line_t_max' in ln_
                                                            and 'bow line' in str(e) and 'layer line' in str(e))
        say('REG_layer_default_s1381', 'PASS' if named else 'FAIL', stopped=True, stopped_on=e.entry, h1_over_delta=q0, measured=e.measured, line=e.line,
            lines=ln_, msg=str(e)[:600], note='PASS iff the default refuses on layer_delta naming both lines')
    try:
        r1 = declared.check_layer(G, 100.0, mu); say('REG_layer_default_s100', 'MEASURED', stopped=False, h1_over_delta=r1['value'], layer=r1)
    except declared.Breach as e:
        say('REG_layer_default_s100', 'MEASURED', stopped=True, stopped_on=e.entry, measured=e.measured, lines=getattr(e, 'lines', None), msg=str(e)[:600])
    t0_ = G.colinfo['skin']['t'] if isinstance(G.colinfo.get('skin'), dict) and 't' in G.colinfo['skin'] else None
    del G
    sko = {'skin': 'registry plant: bowH scaled so that h1 = %s delta at s 1381, under the bow line, named so only the layer check stops it'}
    G2 = geo(rung, pose, skin=('bowH', 2.5 / q0), override={'skin': sko['skin'] % '2.5'}); q2 = declared.first_layer(G2)['h1'] / dl
    rt.JOB['s'] = s_; G2.registry.pop('layer_delta', None)
    try:
        assemble(G2, 'HY', b, mco); say('REG@plant_layer_2p5delta', 'MISSED', entry='layer_delta', h1_over_delta=q2)
    except declared.Breach as e:
        say('REG@plant_layer_2p5delta', 'DETECTED' if e.entry == 'layer_delta' else 'MISSED', entry='layer_delta', stopped_on=e.entry,
            h1_over_delta=q2, measured=e.measured, line=e.line, t_default=t0_, scale=2.5 / q0, msg=str(e)[:400])
    r = declared.check_layer(G2, 0.0, mu); say('CTL_layer_2p5delta_s0', 'PASS' if r['ok'] and r['value'] == 0.0 else 'FAIL', h1_over_delta=q2, layer=r)
    G2.override = dict(G2.override, layer_delta='registry control: the 2.5 delta plant, named')
    try:
        r = declared.check_layer(G2, s_, mu)
        say('CTL_named_layer', 'PASS' if r.get('override') == G2.override['layer_delta'] and not r['ok'] else 'FAIL', layer=r)
    except declared.Breach as e:
        say('CTL_named_layer', 'FAIL', stopped_on=e.entry, msg=str(e)[:300])
    del G2
    G3 = geo(rung, pose, skin=('bowH', 1.6 / q0), override={'skin': sko['skin'] % '1.6'}); q3 = declared.first_layer(G3)['h1'] / dl
    try:
        r = declared.check_layer(G3, s_, mu); say('CTL_layer_1p6delta', 'PASS' if r['ok'] else 'FAIL', h1_over_delta=q3, layer=r)
    except declared.Breach as e:
        say('CTL_layer_1p6delta', 'FAIL', h1_over_delta=q3, stopped_on=e.entry, msg=str(e)[:300])
    del G3
    stops('REG@plant_skin_thin', 'skin', lambda: geo(rung, pose, skin=('bowH', 0.5)))
    try:
        Gr = geo(rung, pose, skin='rung'); say('REG_skin_rung_fractions', 'MEASURED', stopped=False, skin=Gr.registry['skin']); del Gr
    except declared.Breach as ex:
        say('REG_skin_rung_fractions', 'MEASURED', stopped=True, stopped_on=ex.entry, measured=ex.measured, msg=str(ex)[:300])
    stops('REG@plant_outer_cell', 'outer_cell', lambda: geo(rung, pose, tout_fh=2.0))
    stops('REG@plant_rule_gram', 'rim_rule', lambda: geo(rung, pose), after=dict(kout='gram', rimtie='none'))
    stops('REG@plant_rule_asbuilt', 'rim_rule', lambda: geo(rung, pose, layout='bilinear', rim='q2'), after=dict(kout='gram'))
    stops('REG@plant_floor_1fh', 'fold_floor', lambda: geo(rung, pose, tout_fh=1.0, override={'outer_cell': 'registry plant: 1.0 fh'}))
    stops('REG@plant_hR_over_hM', 'hR_over_hM', lambda: geo(rung, pose, hM=0.3))
    stops('REG@plant_seam_unnamed', 'seam_rule', lambda: geo(rung, pose, seam='I'))       # int7 (lead93): v0.10's seam, not named
    # int3 (lead89): sigma outside the lead layout's flat window; an inverted outer cell (0.8 fold heights, the outer cell and the floor
    # both named: ct1 measured det J ratio -0.17 at 0.83 fh), which only the det J check can stop
    stops('REG@plant_sigma_window', 'sigma_window', lambda: geo(rung, pose, sigma=2.0))
    stops('REG@plant_detJ_inverted', 'detJ_cells', lambda: geo(rung, pose, tout_fh=0.8, override={'outer_cell': 'registry plant: 0.8 fh',
                                                                                              'fold_floor': 'registry plant: 0.8 fh, under the floor'}))
    rt.JOB.pop('sigma', None)
    for nm, kw in (('asbuilt_old_duct', dict(layout='bilinear', rim='q2', override={'rim_rule': 'registry: the as-built rim'})),):
        Gs = geo(rung, pose, **kw); sk = Gs.registry['skin']                  # int3: the skin's lines, measured on the bilinear layout
        say('REG_skin_measured_' + nm, 'MEASURED', skin_lines_broken=sk['skin_lines_broken'], skin=sk, detJ=Gs.registry['detJ_cells']); del Gs
    for name, kw, after in (('CTL_named_outer_cell', dict(tout_fh=2.0, override={'outer_cell': 'registry control: tout_fh 2.0'}), None),
                            ('CTL_named_seam_I', dict(seam='I', override={'seam_rule': "registry control: seam 'I' (v0.10's)"}), None),
                            ('CTL_named_skin_rung', dict(skin='rung', override={'skin': "registry control: the rung's own fractions"}), None),
                            ('CTL_named_body_rule', dict(override={'body_rule': 'registry control: CTL_two_descriptions, the sphere rule'}),
                             dict(body_rule='sphere')),
                            ('CTL_named_asbuilt', dict(layout='bilinear', rim='q2', override={'rim_rule': 'registry control: the as-built rim'}), dict(kout='gram'))):
        try:
            G = geo(rung, pose, **kw)
            if after:
                for k, v in after.items():
                    setattr(G, k, v)
                declared.check_rule(G, fold.LIFT_SUB); declared.check_body(G)
            put(stage='control_record', name=name, ok=True)
            rec = json.loads(open(out).read().strip().split('\n')[-1])
            say(name, 'PASS' if rec.get('override') == kw['override'] else 'FAIL', override_in_record=rec.get('override'))
            del G
        except declared.Breach as e:
            say(name, 'FAIL', stopped_on=e.entry, msg=str(e)[:300])
    declared.set_override(None)
    nfail = sum(v == 'FAIL' for n, v in RES if '@' not in n); nmiss = sum(v == 'MISSED' for n, v in RES if '@' in n)
    put(stage='summary', n_tests=sum('@' not in n for n, _ in RES), n_fail=nfail, n_plants=sum('@' in n for n, _ in RES), n_missed=nmiss,
        t_total=round(time.time() - t0, 1), ok=True)
    print('SUITE registry %s %s: fail %d missed %d; %.1f s' % (rung_name, pose, nfail, nmiss, time.time() - t0), flush=True)
    sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()
