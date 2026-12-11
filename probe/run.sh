#!/bin/bash
# int7's probe (from int6's): MIME's continuum-core engine (a numpy/scipy research copy). Trees listed in probe/TREES (name, commit), run one after
# another in each arm's job on the same machine. One arm per job (PROBE_ARM).
# Writes probe/out/<arm>_<tree>.{jsonl,log}, <arm>.log and <arm>.exit (each run's own exit status, one line a run).
set -u
A=${PROBE_ARM:?no arm}; P=$(cd "$(dirname "$0")" && pwd); O=$P/out; mkdir -p "$O"; TS=$(cat "$P/TREENAMES")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
{ echo "arm $A $(date -u +%FT%TZ) trees $(tr '\n' ' ' < "$P/TREES")"; lscpu | grep -E '^Model name|^CPU\(s\)'; free -g | head -2; } > "$O/$A.log"
uv venv -q --python 3.12 "$P/venv" >> "$O/$A.log" 2>&1
uv pip install -q --python "$P/venv/bin/python" numpy==2.5.5 scipy==1.18.1 pyamg==5.4.1 pypardiso==0.4.7 mkl==2026.2.2 >> "$O/$A.log" 2>&1 \
  || { echo "install failed" >> "$O/$A.log"; echo "install 90" > "$O/$A.exit"; exit 1; }
PY=$P/venv/bin/python; "$PY" -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)" >> "$O/$A.log"
(cd "$P" && sha256sum */engine/*.py */engine/h80/* */suite/*.py */suite/*.json an/*.py jobs/*.json 2>/dev/null) >> "$O/$A.log"
/usr/bin/time -v true > /dev/null 2>&1 && TV="/usr/bin/time -v" || TV=""
T="timeout --kill-after=60 150m"; : > "$O/$A.exit"
plain() {   # trees, then the script's args with OUT where the output path goes; each run from its tree's root
  local ts=$1; shift
  for t in $ts; do
    local args=(); for x in "$@"; do [ "$x" = OUT ] && args+=("$O/${A}_$t.jsonl") || args+=("$x"); done
    (cd "$P/$t" && $T $TV "$PY" -I -B "${args[@]}") >> "$O/${A}_$t.log" 2>&1; echo "$t $?" >> "$O/$A.exit"
  done; }
L=$(echo $TS | awk '{print $NF}')   # the last tree: lead87 (the controls run there alone; int2: the head)
F1=$(echo $TS | awk '{print $1}')
ctl() {   # the as-built control in one job: the first tree's default build, then the last tree with cfg=asbuilt (same machine)
  plain "$F1" "$@"; plain "$L" "$@" cfg=asbuilt; }
case "$A" in
  fast_micro)     plain "$TS" suite/fast.py fast micro OUT 20 centred,off ;;
  fast_small)     plain "$TS" suite/fast.py fast small OUT 20 centred,off ;;
  fast_micro_t1|fast_micro_t2|fast_micro_t3) plain "$L" suite/fast.py fast micro OUT 20 centred,off ;;
  suite_small)    plain "$TS" suite/suite.py small OUT ;;
  suite_duct)     plain "$TS" suite/suite.py duct OUT ;;
  contract_micro) plain "$TS" suite/contract.py micro OUT 20 centred,off ;;
  contract_small) plain "$TS" suite/contract.py small OUT 20 centred,off ;;
  contract_duct)  plain "$TS" suite/contract.py duct OUT 20 centred,off ;;
  contract_micro_near) plain "$TS" suite/contract.py micro OUT 20 near ;;
  contract_small_near) plain "$TS" suite/contract.py small OUT 20 near ;;
  contract_duct_near)  plain "$TS" suite/contract.py duct OUT 20 near ;;
  ctoy)           plain "$TS" suite/contract_toy.py OUT ;;
  fold_index)     plain "$TS" suite/fold_index.py OUT ;;
  registry_micro) plain "$TS" suite/registry.py OUT micro centred ;;
  registry_duct)  plain "$TS" suite/registry.py OUT duct centred ;;
  fast_slow_micro) plain "$L" suite/fast.py slow micro OUT 20 centred,off ;;
  fast_slow_small) plain "$L" suite/fast.py slow small OUT 20 centred,off ;;
  contract_micro_asb2) plain "$TS" suite/contract.py micro OUT 20 centred,off cfg=asbuilt ;;
  contract_small_asb2) plain "$TS" suite/contract.py small OUT 20 centred,off cfg=asbuilt ;;
  contract_duct_asb2)  plain "$TS" suite/contract.py duct OUT 20 centred,off cfg=asbuilt ;;
  contract_micro_near_asb2) plain "$TS" suite/contract.py micro OUT 20 near cfg=asbuilt ;;
  contract_small_near_asb2) plain "$TS" suite/contract.py small OUT 20 near cfg=asbuilt ;;
  contract_duct_near_asb2)  plain "$TS" suite/contract.py duct OUT 20 near cfg=asbuilt ;;
  suite_small_asb2) plain "$TS" suite/suite.py small OUT cfg=asbuilt ;;
  suite_duct_asb2)  plain "$TS" suite/suite.py duct OUT cfg=asbuilt ;;
  fast_micro_asb2)  plain "$TS" suite/fast.py fast micro OUT 20 centred,off cfg=asbuilt ;;
  fast_small_asb2)  plain "$TS" suite/fast.py fast small OUT 20 centred,off cfg=asbuilt ;;
  tet_dg1_centred|tet_dg1_vtx|tet_dg1_edge|tet_dg1_face|tet_dg1_cell) plain "$L" suite/tet.py dg1 OUT ${A#tet_dg1_} ;;
  tet_k1b)        plain "$L" suite/tet.py k1b OUT ;;
  sparse_small)   plain "$L" suite/sparse_route.py small OUT ;;
  sparse_micro)   plain "$L" suite/sparse_route.py micro OUT ;;
  sparse_small_ab) plain "$TS" suite/sparse_route.py small OUT ;;
  sparse_micro_ab) plain "$TS" suite/sparse_route.py micro OUT ;;
  contract_micro_c0125) plain "$TS" suite/contract.py micro OUT 20 centred,off cfg=c0125 ;;
  fast_slow_micro_ab) plain "$TS" suite/fast.py slow micro OUT 20 centred,off ;;
  fast_slow_small_ab) plain "$TS" suite/fast.py slow small OUT 20 centred,off ;;
  registry_small_ab)  plain "$TS" suite/registry.py OUT small centred ;;
  diag6_*)        plain "$L" ../an/ledger6.py OUT ${A#diag6_} ;;
  registry_small) plain "$TS" suite/registry.py OUT small centred ;;
  contract_micro_seamI) plain "$L" suite/contract.py micro OUT 20 centred,off cfg=seamI ;;
  contract_small_seamI) plain "$L" suite/contract.py small OUT 20 centred,off cfg=seamI ;;
  contract_duct_seamI)  plain "$L" suite/contract.py duct OUT 20 centred,off cfg=seamI ;;
  contract_duct_near_seamI) plain "$L" suite/contract.py duct OUT 20 near cfg=seamI ;;
  geo_micro|geo_small|geo_duct) plain "$L" ../an/geo_g.py OUT ${A#geo_} centred,off,near ;;
  b_repro)        for t in $TS; do (cd "$P/$t" && WT2_ENG="$P/$t" $T $TV "$PY" -I -B ../an/wt2.py ../jobs/b_repro.json "$O/${A}_$t.jsonl") >> "$O/${A}_$t.log" 2>&1; echo "$t $?" >> "$O/$A.exit"; done ;;
  film_*)         (cd "$P/$L" && WT2_ENG="$P/$L" $T $TV "$PY" -I -B ../an/wt2.py ../jobs/$A.json "$O/${A}_$L.jsonl") >> "$O/${A}_$L.log" 2>&1; echo "$L $?" >> "$O/$A.exit" ;;
  hq_*|iv_*|u2_*|u4_*) (cd "$P/$L" && WT1_ENG="$P/$L" WT1_REF="$P/$L/suite" $T $TV "$PY" -I -B ../an/s3.py ../jobs/$A.json "$O/${A}_$L.jsonl") >> "$O/${A}_$L.log" 2>&1; echo "$L $?" >> "$O/$A.exit" ;;
  *) echo "unknown arm" >> "$O/$A.log"; echo "unknown 91" > "$O/$A.exit"; exit 1 ;;
esac
echo "done $(date -u +%FT%TZ)" >> "$O/$A.log"
sed -i "s|$P|probe|g" "$O"/*.log "$O"/*.jsonl 2>/dev/null
exit 0
