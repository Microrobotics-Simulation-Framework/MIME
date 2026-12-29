b1	for r in 1 100 1e4 1e6; do python -W ignore runr.py round-$r-1-1-0-0-0 n=6 top=8; done; python -W ignore runr.py round-100-1-1-0-0-0 h=.5 n=6 top=7
