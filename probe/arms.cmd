a	NP=4 python -W ignore turn.py tag=fine
b	NP=4 python -W ignore turn.py n=4 nr=4 "near=(.15,)" tag=coarse
c	NP=4 python -W ignore turn.py n=4 nr=4 "near=(.15,)" dt=.05 tag=coarse_half
d	NP=4 python -W ignore turn.py G=30 n=5 tag=soft
