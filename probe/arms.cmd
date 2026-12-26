z0	python -W ignore go.py a.json "P1 today L=3 move=1,0,0" "P1 second move=1,0,0" "C2 today L=3 beta=.25" "P1 today L=3 beta=.25" "P2 today L=4 SP=1" "T2 today L=4 SP=1"
z1	python -W ignore go.py a.json "P1 today L=1 top=1 beta=1" "P1 today L=4 top=0 SP=1" "C1 today L=3 top=2 SP=1" "C5 today L=5 top=2 SP=1" "C5 today L=6 SP=1"
