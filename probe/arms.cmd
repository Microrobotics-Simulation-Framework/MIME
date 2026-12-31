s0	for n in pfin psq@0.7853981634; do for g in .01 .001; do python skin.py kind=duo name=$n gap=$g N=40 sn=.015 var=C lev=0 a=0; python skin.py kind=duo name=$n gap=$g N=40 sn=.015 var=C lev=0 a=1280; done; done
s1	for n in pfin psq@0.7853981634; do for g in .01 .001; do python skin.py kind=duo name=$n gap=$g N=40 sn=.015 var=C lev=1 a=1280; done; done
s2	for n in pfin psq@0.7853981634; do for g in .01 .001; do python skin.py kind=duo name=$n gap=$g N=40 sn=.015 var=C lev=1 a=0; done; done
c1	for n in pfin+pfin psq@0.7853981634+psq@0.7853981634 psq+psq@0.7853981634; do BOTH=0 THETA=1 python twoC.py ours $n .1,.01,.001 0; done
c2	for n in pfin+pfin psq@0.7853981634+psq@0.7853981634 psq+psq@0.7853981634; do BOTH=0 THETA=1 python twoC.py ours $n .1,.01,.001 1; done
c3	BOTH=0 THETA=1 python twoC.py ours psq+psq .1,.01,.001 0
c4	for n in pfin+pfin psq@0.7853981634+psq@0.7853981634 psq+psq@0.7853981634; do BOTH=0 THETA=1 python twoskin.py ours $n .1,.01 0; done
