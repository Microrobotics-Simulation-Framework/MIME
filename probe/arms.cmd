r10jmp-14-two	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=9 wid=.125 top=0 ridge=1e-5 kind=law carry=two ; true
r10jmp-14-alone	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=11 wid=.125 top=0 ridge=1e-5 kind=law carry=old ; true
r10jmp-14-on	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=11 wid=.125 top=0 ; true
r10jmp-14-onz	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=7 wid=.0625 top=1 ; true
r10jmp-14-acc	mkdir -p out ; python acc.py S2 H=.125 lay=.75 B=.5 T=1 dt=.05 arms=1e-5:law:old,1e-5:law:read,1e-5:law:two ; true
