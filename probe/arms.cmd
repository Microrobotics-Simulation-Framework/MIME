r10jmp-10-oldf	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 wid=.125 top=0 ridge=1e-5 kind=law carry=old ; true
r10jmp-10-readf	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 wid=.125 top=0 ridge=1e-5 kind=law carry=read ; true
r10jmp-10-twof	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 wid=.125 top=0 ridge=1e-5 kind=law carry=two ; true
