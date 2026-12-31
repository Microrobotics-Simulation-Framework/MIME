w	for g in .1 .01 .001; do for N in 32 16; do python skin.py kind=wall gap=$g N=$N a=-1; done; python skin.py kind=wall gap=$g N=32 sn=.015 a=-1; done
d	for g in .1 .01 .001; do for N in 32 16; do python skin.py kind=duo gap=$g N=$N a=-1; done; python skin.py kind=duo gap=$g N=32 sn=.015 a=-1; done
e	for k in wall duo; do for v in N=8 N=64 "N=32 th=.5" "N=32 ng=8" "N=32 turn=.5" "N=32 turn=.25" "N=32 var=P" "N=32 H=.125 sn=.0075" "N=32 eps=1e-5"; do python skin.py kind=$k gap=.001 a=-1 $v; done; done
