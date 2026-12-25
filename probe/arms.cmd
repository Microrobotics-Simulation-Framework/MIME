cb	python ex.py conv s=10 ref=0 K=1 t=20 n=50,100,400 amp=.3 forms=C2
cbI	python ex.py conv s=10 ref=0 K=inf t=20 n=50,100,400 amp=.3 forms=C2
cv4	python ex.py conv s=1 ref=0 K=1e4 t=20 n=100,200,400 amp=.6 forms=C2
cv6	python ex.py conv s=1 ref=0 K=1e6 t=20 n=100,200,400 amp=.6 forms=C,H,Hm mixed=1
chain0s7	python ex.py fresh lay=chain con=0 seed=7 ref=0 forms=C,C2,T
chain1e2s7	python ex.py fresh lay=chain con=1e2 seed=7 ref=1 forms=C,C2,T
chain1e4s7	python ex.py fresh lay=chain con=1e4 seed=7 ref=1 forms=C,C2,T
chainIs7	python ex.py fresh lay=chain con=0 K=inf seed=7 forms=C,C2
plate7	python ex.py fresh lay=plate seed=7 con=1 ref=1 t=6 n=30,60,120,240 forms=C,C2,T,H
core0s7	python ex.py fresh lay=core con=0 seed=7 forms=C2,C n=10,20,40
core1e2s7	python ex.py fresh lay=core con=1e2 ref=1 seed=7 forms=C2,C n=10,20,40
chain0s8	python ex.py fresh lay=chain con=0 seed=8 ref=0 forms=C,C2,T
chain1e2s8	python ex.py fresh lay=chain con=1e2 seed=8 ref=1 forms=C,C2,T
chain1e4s8	python ex.py fresh lay=chain con=1e4 seed=8 ref=1 forms=C,C2,T
chainIs8	python ex.py fresh lay=chain con=0 K=inf seed=8 forms=C,C2
plate8	python ex.py fresh lay=plate seed=8 con=1 ref=1 t=6 n=30,60,120,240 forms=C,C2,T,H
core0s8	python ex.py fresh lay=core con=0 seed=8 forms=C2,C n=10,20,40
core1e2s8	python ex.py fresh lay=core con=1e2 ref=1 seed=8 forms=C2,C n=10,20,40
