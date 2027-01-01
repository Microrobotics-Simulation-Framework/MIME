r11rac-10-a	mkdir -p out ; timeout 3500 python jref.py stop-in HARD lay=.0015 h0=1e-5 grow=1.0465 hm=.0025 hpre=.005 till=0.55 out=stop-in_HARD_D
r11rac-10-b	mkdir -p out ; timeout 3500 python jref.py stop-on HARD lay=.0015 h0=1e-5 grow=1.0465 hm=.0025 hpre=.005 till=0.6 out=stop-on_HARD_D
