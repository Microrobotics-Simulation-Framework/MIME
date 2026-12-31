r10jmp-12-r	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.25 T=.75 shifts=17 wid=.125 top=0 ridge=1e-5 kind=law carry=read ; true
r10jmp-12-o	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.25 T=.75 shifts=17 wid=.125 top=0 ridge=1e-5 kind=law carry=old ; true
r10jmp-12-b	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=17 wid=.125 top=0 ridge=1e-5 kind=law carry=read ; true
