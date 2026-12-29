c1	for r in 100 1e4 1e6; do for g in 0 1; do python -W ignore runr.py round-$r-.3-.3-3-0-0 grade=$g n=7 top=8; done; done
c2	for g in 0 1; do python -W ignore runr.py round-1e4-.3-.3-3-0-0 grade=$g n=6 top=7 h=.5; done
t1	for r in 1 100 1e4 1e6; do for g in 0 1; do python -W ignore runr.py round-$r-.4-.1-3-.35-0 grade=$g n=7 top=8; done; done
t2	for g in 0 1; do python -W ignore runr.py round-1e4-.4-.1-3-.35-0 grade=$g n=6 top=7 h=.5; done
u1	for r in 100 1e4; do for g in 0 1; do python -W ignore runr.py round-$r-.3-.03-3-.35-0 grade=$g n=7 top=8; done; done
r1	for r in 100 1e4 1e6; do python -W ignore runr.py ring-$r-1-.3-0-.35-0 w=.5 n=6 top=7; python -W ignore runr.py ring-$r-1-.3-0-.35-0 w=.5 hb=.25 tag=ring$r-hb25 n=6 top=7; done
r2	python -W ignore runr.py ring-100-1-.3-0-.35-0 w=.5 h=.5 n=5 top=6; python -W ignore runr.py ring-1e4-1-.3-0-.35-0 w=.5 h=.5 n=5 top=6
d1	for a in 1000 1e4; do for r in 1 100; do python -W ignore runr.py round-$r-1-1-0-0-$a n=6 top=8; done; done; python -W ignore runr.py round-100-.4-.1-3-.35-1000 grade=1 n=6 top=7
