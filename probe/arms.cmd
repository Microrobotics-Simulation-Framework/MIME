r10jmp-11-accf	mkdir -p out ; python acc.py S2 H=.125 T=1 dt=.05 arms=1e-5:law:old,1e-5:law:read,1e-5:law:two ; python acc.py S2 H=.125 T=1 dt=.025 arms=1e-5:law:old,1e-5:law:read,1e-5:law:two ; true
r10jmp-11-t5	mkdir -p out ; python cens.py C2 tri=1 H=.5 t0=.4 T=.85 band=3 follow=8 sx=.155 sy=.085 ; python cens.py C2 tri=1 H=.5 t0=.4 T=.85 band=3 follow=8 sx=.31 sy=.225 ; true
r10jmp-11-t25	mkdir -p out ; python cens.py C2 tri=1 H=.25 lev=.5 t0=.4 T=.65 band=3 follow=6 sx=.0775 sy=.0425 ; true
r10jmp-11-t25b	mkdir -p out ; python cens.py C2 tri=1 H=.25 lev=.5 t0=.6 T=.85 band=3 follow=6 sx=.155 sy=.1125 ; true
r10jmp-11-zf	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=9 wid=.125 top=1 ridge=1e-5 kind=law carry=read ; true
