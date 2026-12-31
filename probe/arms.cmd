r10jmp-1-s5	mkdir -p out ; python cens.py S2 H=0.5 sx=0 sy=0  ; python cens.py S2 H=0.5 sx=0.155 sy=0.085  ; python cens.py S2 H=0.5 sx=0.31 sy=0.225  ; python cens.py S2 H=0.5 sx=0.425 sy=0.355  ; true
r10jmp-1-s25	mkdir -p out ; python cens.py S2 H=0.25 sx=0 sy=0  ; python cens.py S2 H=0.25 sx=0.0775 sy=0.0425  ; python cens.py S2 H=0.25 sx=0.155 sy=0.1125  ; python cens.py S2 H=0.25 sx=0.2125 sy=0.1775  ; true
r10jmp-1-s125a	mkdir -p out ; python cens.py S2 H=0.125 sx=0 sy=0  ; python cens.py S2 H=0.125 sx=0.03875 sy=0.02125  ; true
r10jmp-1-s125b	mkdir -p out ; python cens.py S2 H=0.125 sx=0.0775 sy=0.05625  ; python cens.py S2 H=0.125 sx=0.10625 sy=0.08875  ; true
r10jmp-1-d5	mkdir -p out ; python cens.py S2 H=0.5 sx=0 sy=0 dt=.025 ; python cens.py S2 H=0.5 sx=0.155 sy=0.085 dt=.025 ; python cens.py S2 H=0.5 sx=0.31 sy=0.225 dt=.025 ; python cens.py S2 H=0.5 sx=0.425 sy=0.355 dt=.025 ; true
r10jmp-1-d25	mkdir -p out ; python cens.py S2 H=0.25 sx=0 sy=0 dt=.025 ; python cens.py S2 H=0.25 sx=0.0775 sy=0.0425 dt=.025 ; python cens.py S2 H=0.25 sx=0.155 sy=0.1125 dt=.025 ; true
r10jmp-1-d125	mkdir -p out ; python cens.py S2 H=0.125 sx=0 sy=0 dt=.025 ; true
r10jmp-1-ar	mkdir -p out ; python cens.py S2 H=0.125 sx=0 sy=0 lay=.75 B=.5 lev=1 ; python cens.py S2 H=0.125 sx=0.03875 sy=0.02125 lay=.75 B=.5 lev=1 ; true
r10jmp-1-ab	mkdir -p out ; python cens.py S2 H=0.25 sx=0 sy=0 lev=.5 ; python cens.py S2 H=0.25 sx=0.0775 sy=0.0425 lev=.5 ; python cens.py S2 H=0.25 sx=0.155 sy=0.1125 lev=.5 ; true
r10jmp-1-c5	mkdir -p out ; python cens.py C2 H=0.5 sx=0 sy=0 t0=.3 T=.9 band=5 ; python cens.py C2 H=0.5 sx=0.155 sy=0.085 t0=.3 T=.9 band=5 ; true
r10jmp-1-c25	mkdir -p out ; python cens.py C2 H=0.25 sx=0 sy=0 t0=.4 T=.8 band=5 ; true
r10jmp-1-r	mkdir -p out ; python acc.py S2 H=.25 ridge=1e-6,1e-8,1e-10,1e-12 ; python acc.py S2 H=.125 ridge=1e-8,1e-10 ; true
