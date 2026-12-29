k	for r in 1e4 1e6; do for s in "2 .4" "1.4 .25"; do CORE=.5,$r python -W ignore refr.py round-100-1-1-0-0-0 th 3 $s; for f in out/*_core.npz; do mv $f ${f%_core.npz}_c$r.npz; done; done; done
