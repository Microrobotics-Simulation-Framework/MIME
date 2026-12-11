#!/bin/bash
# filmx's probe: MIME's continuum-core engine (probe/code/eng, a numpy/scipy research copy) and two drivers (a sphere approaching a plane wall). One arm per job
# (PROBE_ARM); probe/arms_jobs.txt lists each arm's jobs, run in order. Writes probe/out/<job>.{jsonl,log}, <arm>.log and
# exits.txt lines '<job> <its own exit status>'. The script exits 0 so that only set-up failures read red.
set -u
A=${PROBE_ARM:?no arm}; P=$(cd "$(dirname "$0")" && pwd); O=$P/out; mkdir -p "$O"
{ echo "arm $A $(date -u +%FT%TZ) tree $(cat "$P/code/eng/TREE")"; lscpu | grep -E '^Model name|^CPU\(s\)'; free -g | head -2; } > "$O/setup_$A.log"
uv venv -q --python 3.12 "$P/venv" >> "$O/setup_$A.log" 2>&1
uv pip install -q --python "$P/venv/bin/python" numpy==2.5.5 scipy==1.18.1 pyamg==5.4.1 pypardiso==0.4.7 mkl==2026.2.2 >> "$O/setup_$A.log" 2>&1 \
  || { echo "install failed" >> "$O/setup_$A.log"; echo "install 90" > "$O/$A.exit"; exit 1; }
J=$(awk -v a="$A" '$1 == a {for(i=2;i<=NF;i++) printf "%s ", $i}' "$P/arms_jobs.txt")
[ -n "$J" ] || { echo "unknown arm" >> "$O/setup_$A.log"; echo "unknown 91" > "$O/$A.exit"; exit 1; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PY=$P/venv/bin/python OUT=$O
timeout --kill-after=60 25m bash "$P/code/run_jobs.sh" $J; echo "arm $A rc $? $(date -u +%FT%TZ)" >> "$O/$A.exit"
sed -i "s|$P|probe|g" "$O"/*.log "$O"/*.jsonl "$O"/*.txt 2>/dev/null
exit 0
