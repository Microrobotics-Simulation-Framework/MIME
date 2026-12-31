r10jmp-16-a	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 shifts=11 wid=.125 top=0 ridge=5e-6 kind=law carry=old ; true
r10jmp-16-z1	mkdir -p out ; python wz.py S2 H=.125 lay=.75 B=.5 at=-.031 ridge=5e-6 kind=law carry=old ; true
r10jmp-16-z2	mkdir -p out ; python wz.py S2 H=.125 lay=.75 B=.5 at=.031 ridge=5e-6 kind=law carry=old ; true
r10jmp-16-zp	mkdir -p out ; python wz.py S2 H=.125 lay=.75 B=.5 at=-.031 ridge=5e-6 kind=law carry=old plant=.05 seed=7 ; true
r10jmp-16-d25	mkdir -p out ; python whole.py S2 H=.25 T=.75 dt=.025 shifts=11 top=0 ridge=2.5e-6 kind=law carry=old ; python whole.py S2 H=.25 T=.75 dt=.025 shifts=11 top=0 ridge=2.5e-6 kind=law carry=read ; true
r10jmp-16-d125	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 dt=.025 shifts=9 wid=.125 top=0 ridge=5e-6 kind=law carry=old ; true
r10jmp-16-d125r	mkdir -p out ; python whole.py S2 H=.125 lay=.75 B=.5 T=.75 dt=.025 shifts=9 wid=.125 top=0 ridge=5e-6 kind=law carry=read ; true
r10jmp-16-ct	mkdir -p out ; python cens.py C2 tri=1 H=.125 lev=.5 levc=.5 lay=.8 B=.5 t0=.5 T=.6 band=3 follow=4 ; true
r10jmp-16-ct2	mkdir -p out ; python cens.py C2 tri=1 H=.125 lev=.5 levc=.5 lay=.8 B=.5 t0=.65 T=.75 band=3 follow=4 sx=.04 sy=.02 ; true
r10jmp-16-cd5	mkdir -p out ; python cens.py C2 tri=1 H=.5 dt=.025 t0=.5 T=.7 band=3 follow=4 ; true
r10jmp-16-cd25	mkdir -p out ; python cens.py C2 tri=1 H=.25 lev=.5 dt=.025 t0=.5 T=.6 band=3 follow=4 ; true
r10jmp-16-cs	mkdir -p out ; python cens.py S2 H=.125 lay=.75 B=.5 t0=.4 T=.75 band=5 follow=3 ; true
