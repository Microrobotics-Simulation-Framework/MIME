#!/bin/bash
# run the listed jobs in order: pe* = the engine driver (an_e/wt3x.py), b* = block3's harness (an_b/bk3x.py), xbren = the Brenner check
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1
for j in "$@"; do
  case $j in
    pe*) WT3_ENG=$PWD/eng /usr/bin/time -v "$PY" -I -B an_e/wt3x.py jobs/$j.json "$OUT/$j.jsonl" > "$OUT/$j.log" 2>&1 ;;
    xbren) "$PY" -I -B an_b/xbren.py "$OUT/xbren.json" > "$OUT/$j.log" 2>&1 ;;
    *) /usr/bin/time -v "$PY" -I -B an_b/bk3x.py jobs/$j.json "$OUT/$j.jsonl" > "$OUT/$j.log" 2>&1 ;;
  esac
  echo "$j $?" >> "$OUT/exits.txt"
done
(sha256sum an_e/*.py an_b/*.py eng/engine/*.py; cat eng/TREE) > "$OUT/code_sha.txt"
