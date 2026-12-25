#!/usr/bin/env bash
# A diagnosis probe (written by diag_probe.py): runs one arm of a plain numpy/scipy instrument on a runner.
# From the repository root, with PROBE_ARM set by the workflow. It makes a virtual environment of the seat's own Python
# and exact distributions (probe/env/), copies the instrument (probe/src/) to a work folder, runs the arm's command there
# with the seat's thread count, and puts in probe/out/: arm.log, timing.json, env.json, and under files/ every file the arm
# wrote or changed, at its path relative to the instrument.
set -u
root="$(pwd)"
out="$root/probe/out"
mkdir -p "$out/files"
arm="${PROBE_ARM:-}"
cmd="$(awk -F '\t' -v a="$arm" '$1 == a { print $2; exit }' probe/arms.cmd)"
[ -n "$cmd" ] || { echo "run.sh: no command for arm '$arm' in probe/arms.cmd"; exit 2; }
pyver="$(cat probe/env/python_version.txt)"
seat_uv="$(cat probe/env/uv_version.txt)"
threads="$(cat probe/env/threads)"
scratch="${RUNNER_TEMP:-$(mktemp -d)}/diag"
rm -rf "$scratch"; mkdir -p "$scratch"
venv="$scratch/venv"
now() { date +%s.%N; }

t_env0="$(now)"
uv_used="runner uv $(uv --version 2>/dev/null | awk '{print $2}')"
if ! uv venv --quiet --managed-python --python "$pyver" "$venv" 2>"$scratch/uv_venv.err"; then
  echo "run.sh: the runner's uv has no Python $pyver ($(tail -n 1 "$scratch/uv_venv.err")); trying the seat's uv $seat_uv"
  if uvx --quiet "uv@$seat_uv" venv --quiet --managed-python --python "$pyver" "$venv"; then
    uv_used="seat's uv $seat_uv (uvx)"
  else
    echo "run.sh: no Python $pyver from uv $seat_uv either: falling back to ${pyver%.*} (recorded in env.json; bits may differ)"
    uv venv --quiet --managed-python --python "${pyver%.*}" "$venv" || exit 3
    uv_used="runner uv, Python ${pyver%.*} (FALLBACK: not the seat's $pyver)"
  fi
fi
uv pip install --quiet --python "$venv/bin/python" --no-deps -r probe/env/requirements.txt || exit 3
# The system packages the seat's shared objects load (probe/env/apt.txt, from ldd and dpkg on the seat's machine, Ubuntu
# 24.04; the runner's ubuntu-latest had glibc 2.43 on 2026-12-14): only those the runner lacks are installed; one that
# fails is recorded (apt.json), and the arm still runs.
apt_missing=""; apt_failed=""
if [ -f probe/env/apt.txt ]; then
  while IFS= read -r pkg; do
    [ -n "$pkg" ] && ! dpkg -s "$pkg" >/dev/null 2>&1 && apt_missing="$apt_missing $pkg"
  done < probe/env/apt.txt
  if [ -n "$apt_missing" ]; then
    echo "run.sh: installing system packages the runner lacks:$apt_missing"
    sudo apt-get update -qq >/dev/null 2>&1
    if ! sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $apt_missing >/dev/null; then
      for pkg in $apt_missing; do
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$pkg" >/dev/null 2>&1 \
          || apt_failed="$apt_failed $pkg"
      done
    fi
  fi
fi
[ -n "$apt_failed" ] && echo "run.sh: system packages that did not install:$apt_failed"
printf '{"installed": "%s", "failed": "%s"}\n' "${apt_missing# }" "${apt_failed# }" > "$out/apt.json"
t_env1="$(now)"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads"
# The seat's variables for every arm (probe/env/vars.txt, VAR=VALUE a line), e.g. OPENBLAS_CORETYPE or MKL_CBWR.
[ -f probe/env/vars.txt ] && while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done < probe/env/vars.txt
"$venv/bin/python" -I probe/env_report.py > "$out/env.json" || echo "run.sh: env_report failed"

work="$scratch/work"
cp -a probe/src "$work"
# Folders the instrument writes into but git cannot hold empty (probe/env/mkdirs.txt, relative to the instrument).
[ -f probe/env/mkdirs.txt ] && while IFS= read -r d; do [ -n "$d" ] && mkdir -p "$work/$d"; done < probe/env/mkdirs.txt
(cd "$work" && find . -type f -print0 | xargs -0 -r sha256sum) | LC_ALL=C sort > "$scratch/before.sha256"
export PATH="$venv/bin:$PATH" VIRTUAL_ENV="$venv"
unset PYTHONPATH
echo "run.sh: arm '$arm': $cmd (threads $threads)"
t_run0="$(now)"
(cd "$work" && bash -c "$cmd") > "$out/arm.log" 2>&1
rc=$?
t_run1="$(now)"
echo "run.sh: arm '$arm' exit $rc"
tail -n 20 "$out/arm.log"

# Every file the arm wrote or changed, at its path under the instrument (no byte code).
(cd "$work" && find . -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -print0 | xargs -0 -r sha256sum) | LC_ALL=C sort > "$scratch/after.sha256"
LC_ALL=C comm -13 "$scratch/before.sha256" "$scratch/after.sha256" | sed 's/^[0-9a-f]*  //' | while IFS= read -r rel; do
  mkdir -p "$out/files/$(dirname "$rel")"; cp -p "$work/$rel" "$out/files/$rel"
done

"$venv/bin/python" -I - "$out/timing.json" "$arm" "$rc" "$t_env0" "$t_env1" "$t_run0" "$t_run1" "$uv_used" "$threads" <<'PYTHON'
import json, sys
path, arm, rc, e0, e1, r0, r1, uv_used, threads = sys.argv[1:]
json.dump({"arm": arm, "exit": int(rc), "arm_wall_s": float(r1) - float(r0), "env_setup_s": float(e1) - float(e0),
           "uv": uv_used, "threads": int(threads),
           "note": "wall time on a shared GitHub runner: noisy, never a timing claim"}, open(path, "w"), indent=1)
PYTHON
exit "$rc"
