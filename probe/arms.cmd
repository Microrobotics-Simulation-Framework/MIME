w1	for g in .1 .01 .001; do for v in "N=32" "N=16" "N=32 sn=.015"; do for x in A C; do python skin.py kind=wall gap=$g a=-1 var=$x $v; done; done; done
d1	for g in .1 .01 .001; do for v in "N=32" "N=16" "N=32 sn=.015"; do python skin.py kind=duo gap=$g a=-1 var=C $v; done; done
d2	for g in .1 .01 .001; do for v in "N=32" "N=16" "N=32 sn=.015"; do python skin.py kind=duo gap=$g a=-1 var=A $v; done; done
e1	for v in "N=32 th=.5" "N=32 ng=8" "N=32 turn=.5" "N=32 turn=.25" "N=32 rg=16" "N=32 eps=1e-5" "N=8" "N=64 sn=.015 H=.125"; do python skin.py kind=wall gap=.001 a=-1 var=C $v; done; python skin.py kind=wall gap=.001 a=-1 var=P N=32
e2	for v in "N=32 th=.5" "N=32 ng=8" "N=32 turn=.5" "N=32 turn=.25" "N=32 rg=16" "N=32 eps=1e-5" "N=8" "N=64 sn=.015 H=.125"; do python skin.py kind=duo gap=.001 a=-1 var=C $v; done; python skin.py kind=duo gap=.001 a=-1 var=P N=32
