r10jmp-15-one	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=11 wid=.125 top=0 ridge=2.5e-6 kind=law carry=old ; true
r10jmp-15-two	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=9 wid=.125 top=0 ridge=2.5e-6 kind=law carry=two ; true
r10jmp-15-onez	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=7 wid=.0625 top=1 ridge=2.5e-6 kind=law carry=old ; true
r10jmp-15-c25	mkdir -p out ; python whole.py S2 H=.25 T=.75 shifts=11 top=0 ridge=2.5e-6 kind=law carry=old ; python whole.py S2 H=.25 T=.75 shifts=11 top=0 ridge=2.5e-6 kind=law carry=two ; true
