r11rac-9-a	mkdir -p out ; timeout 3400 python jref.py stop-on HARD lay=.0015 h0=1e-5 grow=1.0465 hm=.0025 till=0.6 out=stop-on_HARD_D
r11rac-9-b	mkdir -p out ; timeout 3400 python jref.py stop-on HARD lay=.0015 h0=4e-5 grow=1.2 hm=.01 f=.7 till=0.6 out=stop-on_HARD_E
r11rac-9-c	mkdir -p out ; timeout 3400 python jref.py go-on HARD lay=.0015 h0=1e-5 grow=1.0465 hm=.0025 till=0.2 out=go-on_HARD_D
r11rac-9-d	mkdir -p out ; timeout 3400 python jref.py go-on HARD lay=.0015 h0=4e-5 grow=1.2 hm=.01 f=.7 till=0.2 out=go-on_HARD_E
