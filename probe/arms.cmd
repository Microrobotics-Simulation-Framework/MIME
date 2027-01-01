r11rac-5-g	mkdir -p out ; timeout 3300 python jref.py stop-on HARD lay=.0015 h0=4e-5 grow=1.2 hm=.01 out=stop-on_HARD_A ; timeout 3300 python jref.py stop-on HARD lay=.0015 h0=4e-5 grow=1.2 hm=.01 f=1.4 out=stop-on_HARD_C
r11rac-5-h	mkdir -p out ; timeout 3300 python jref.py stop-on HARD lay=.0015 h0=2e-5 grow=1.095 hm=.005 out=stop-on_HARD_B
