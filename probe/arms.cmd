r11ja-2-a	mkdir -p out ; timeout 3500 python ref.py tS HARD scenes=try.json dt=.00625 f=.7
r11ja-2-b	mkdir -p out ; timeout 3500 python ref.py tR HARD scenes=try.json dt=.00625 f=.7
r11ja-2-c	mkdir -p out ; timeout 3500 python jref.py tJ HARD scenes=try.json lay=.0015 h0=2e-5 grow=1.095 hm=.005 out=tJ-HARD-B
r11ja-2-d	mkdir -p out ; timeout 3500 python jref.py tJ HARD scenes=try.json lay=.0015 h0=4e-5 grow=1.2 hm=.01 out=tJ-HARD-A ; timeout 3500 python jref.py tJ HARD scenes=try.json lay=.0015 h0=4e-5 grow=1.2 hm=.01 f=1.4 out=tJ-HARD-C
