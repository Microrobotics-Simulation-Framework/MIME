r9scb-35-g	for s in f-pair0 f-pair1 ; do python -W ignore ga2run.py one $s ; done ; for d in .05 .025 ; do python -W ignore ga2run.py march m-pair $d ; done
