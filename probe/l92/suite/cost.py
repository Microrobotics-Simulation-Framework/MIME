#!/usr/bin/env python3
"""cost: counts (no timing) for one pose at a rung, for the clip (Geo) and the assembly (assemble, the hold, the DG constraint).
usage: python -I -B suite/cost.py <rung: small|duct> <out.jsonl>
- candidate pairs: (M cell, rim triangle) pairs the outside moments clip; (triangle, M cell) pairs the rim pieces clip (bbox)
- clipped pieces: tets kept, rim polygons, their sizes (ragged: the padded shape is count x max)
- data-dependent branches: executed If/While/IfExp lines in the clip and assembly functions (line tracing)
- kernels (lower bound): C-level calls the profiler sees (numpy/scipy functions and methods; operators and ufuncs are not seen)
- gathers: static fancy-index sites (a subscript by a non-constant) in those functions
- the serial kernel chain: the engine is one serial Python thread, so the chain is the kernel count
- operator passes a step: the step as the engine would take it (one build, one factorisation, two sweeps a solve)"""
import os, sys, json, time, ast, inspect, cProfile, pstats, textwrap
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np   # noqa: E402
from engine import rt, geo as gmod, core, hold, dg, adjoint   # noqa: E402
from engine.rt import put, EXACT, BCO, JOB   # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from suite import RUNGS, POSES   # noqa: E402

CLIP = [gmod.box_tets, gmod.clip_tets, gmod.clip_poly, gmod.tets_rule, gmod.poly_rule, gmod.moments, core.Geo.__init__, core.Geo.tri_cand,
        core.Geo.out_moments, core.Geo.rim_pieces]
ASSM = [core.assemble, core.gram, core.mcell_tab, core.absgrad, gmod.cell_tables, hold.hold_rows, hold._hold_w, hold.rlocate, hold.newton_q2,
        hold.mtheta, hold.dtab, core.inside_H, dg.build_dg, dg.build_Rdg, dg.dg_basis, adjoint.build_Badj, core.build_B, adjoint.invR]


def sites(fns):
    """branch lines and static gather sites of each function: (file, line) sets"""
    br, ga = set(), 0
    for f in fns:
        src, l0 = inspect.getsourcelines(f); t = ast.parse(textwrap.dedent(''.join(src)))
        fn = inspect.getsourcefile(f)
        for n in ast.walk(t):
            if isinstance(n, (ast.If, ast.While, ast.IfExp)):
                br.add((fn, l0 + n.lineno - 1))
            if isinstance(n, ast.Subscript) and not isinstance(n.slice, (ast.Constant, ast.Slice)):
                ga += 1
    return br, ga


def traced(fn, br):
    cnt = {}

    def tr(frame, ev, arg):
        if ev == 'line':
            k = (frame.f_code.co_filename, frame.f_lineno)
            if k in br:
                cnt[k] = cnt.get(k, 0) + 1
        return tr
    sys.settrace(tr)
    try:
        out = fn()
    finally:
        sys.settrace(None)
    return out, sum(cnt.values())


def profiled(fn):
    pr = cProfile.Profile(); pr.enable(); out = fn(); pr.disable(); st = pstats.Stats(pr).stats
    c = sum(v[1] for k, v in st.items() if k[0] == '~')     # built-in (C-level) calls
    py = sum(v[1] for k, v in st.items() if k[0] != '~')
    return out, c, py


def main():
    rn, out = sys.argv[1], sys.argv[2]; rung = RUNGS.get(rn) or json.load(open(os.path.join(HERE, 'rungs.json')))[rn]
    rt.start(dict(rung, tag=f'cost-{rn}'), out, echo=False); JOB['pose'] = POSES['centred']
    a, T, B_, sp3, M = core.setup(POSES['centred']); b, mco, bco = core.calibrate(sp3); BCO[0] = bco; EXACT[0] = True
    cen = (a['xbs'][0], a['cy'], a['cz'])
    brC, gaC = sites(CLIP); brA, gaA = sites(ASSM)
    G, nbC = traced(lambda: core.Geo(a, B_, M, cen), brC)
    _, kC, pyC = profiled(lambda: core.Geo(a, B_, M, cen))
    lo, hi = M.lo, M.hi; c = np.asarray(G.c); near = np.clip(c, lo, hi); dmin = np.linalg.norm(near - c, axis=1)
    corners = np.stack([np.where(np.array([(bb >> d) & 1 for d in range(3)])[None, :] == 1, hi, lo) for bb in range(8)], 1)
    dmax = np.linalg.norm(corners - c, axis=2).max(1); cand = np.nonzero((dmin < G.rout) & (dmax > G.rin))[0]
    pairs_mom = int(sum(len(G.tri_cand(e)) for e in cand)); pairs_rim = 0
    for t in range(len(G.tri)):
        A_ = G.tri[t]; bl, bh = A_.min(0), A_.max(0); n_ = 1
        for d, e_ in enumerate((M.xe, M.ye, M.ze)):
            n_ *= max(0, min(len(e_) - 1, np.searchsorted(e_, bh[d], 'left')) - max(0, np.searchsorted(e_, bl[d], 'right') - 1))
        pairs_rim += n_
    npts = [len(w) for (_, _, _, w) in G.pieces]

    def assembly():
        A = core.assemble(G, 'HY', b, mco); h = hold.hold_rows(G, b, mco); Q = dg.build_dg(G, A, bco, mco); return A, h, Q
    (A, h, Q), nbA = traced(assembly, brA)
    _, kA, pyA = profiled(assembly)
    nu = int((~A['dir']).sum()); n_p = int(Q['B'].shape[0])
    rec = dict(rung=rn, pose='centred', n_u=nu, n_p=n_p, n_unknowns=nu + n_p, ncut=len(G.mu), n_cand_cells=int(len(cand)), ntri=len(G.tri),
               candidate_pairs=dict(moments_cell_x_tri=pairs_mom, rim_tri_x_cell_bbox=pairs_rim),
               clipped=dict(tets=int(G.ntet), rim_polygons=len(G.pieces), poly_points_max=int(max(npts)), poly_points_distinct=len(set(npts)),
                            padded_poly_points=int(len(npts) * max(npts)), poly_points_total=int(sum(npts))),
               branches=dict(clip=int(nbC), assembly=int(nbA), clip_sites=len(brC), assembly_sites=len(brA)),
               kernels_lower_bound=dict(clip=int(kC), assembly=int(kA)), python_calls=dict(clip=int(pyC), assembly=int(pyA)),
               gathers_static_sites=dict(clip=int(gaC), assembly=int(gaA)),
               serial_kernel_chain_lower_bound=int(kC + kA),
               operator_passes_step=dict(assembly=4, factorisation=1, sweeps_per_solve=2, note='K, Mass, B, the hold each assembled once; a direct solve'),
               marks=dict(launch_us=0.72, serial_kernels_in_100us=140, ns_per_unknown_pass=[0.23, 0.45]), ok=True)
    put(stage='cost', **rec)
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
