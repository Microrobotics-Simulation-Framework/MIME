r10jmp-18-s1	mkdir -p out ; python cens.py S2 H=.125 lay=.75 B=.5 t0=.4 T=.75 band=5 follow=3 sx=.03 sy=.05 ; python cens.py S2 H=.125 lay=.75 B=.5 t0=.4 T=.75 band=5 follow=3 sx=.07 sy=.02 ; true
r10jmp-18-s2	mkdir -p out ; python cens.py S2 H=.125 lay=.75 B=.5 t0=.4 T=.75 band=5 follow=3 sx=.1 sy=.09 ; true
r10jmp-18-d	mkdir -p out ; python cens.py S2 H=.125 lay=.75 B=.5 dt=.025 t0=.5 T=.75 band=5 follow=3 ; true
