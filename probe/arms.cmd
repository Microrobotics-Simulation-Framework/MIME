r10jmp-19-p1	mkdir -p out ; python wz.py S2 H=.125 lay=.75 B=.5 at=-.031 ridge=5e-6 kind=law rule=plain it=10 ; true
r10jmp-19-p2	mkdir -p out ; python wz.py S2 H=.125 lay=.75 B=.5 at=.031 ridge=5e-6 kind=law rule=plain it=10 ; true
r10jmp-19-pp	mkdir -p out ; python wz.py S2 H=.125 lay=.75 B=.5 at=.031 ridge=5e-6 kind=law rule=plain it=10 plant=.05 seed=11 ; true
r10jmp-19-s	mkdir -p out ; python scan.py S2 H=.125 lay=.75 B=.5 at=.5 n=31 top=4 ridge=5e-6 kind=law ; true
r10jmp-19-sp	mkdir -p out ; python scan.py S2 H=.125 lay=.75 B=.5 at=.5 n=31 top=2 ridge=5e-6 kind=law plant=.05 seed=5 ; true
