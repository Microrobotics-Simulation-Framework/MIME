r11ja-22-a	mkdir -p out ; timeout 3500 python ref.py R HARD scenes=all.json dt=.00625 f=.7
r11ja-22-b	mkdir -p out ; timeout 3500 python ref.py T HARD scenes=all.json dt=.00625 ; timeout 3500 python ref.py M HARD scenes=all.json dt=.00625
r11ja-22-c	mkdir -p out ; timeout 3500 python jref.py J HARD scenes=all.json lay=.0015 h0=2e-5 grow=1.095 hm=.005 out=J-HARD-B
r11ja-22-d	mkdir -p out ; timeout 3500 python jref.py J HARD scenes=all.json lay=.0015 h0=4e-5 grow=1.2 hm=.01 out=J-HARD-A ; timeout 3500 python jref.py J HARD scenes=all.json lay=.0015 h0=4e-5 grow=1.2 hm=.01 f=1.4 out=J-HARD-C
