r11ja-28-a	mkdir -p out ; timeout 3500 python ref.py V FLAGSHIP scenes=all.json dt=.00625 g_laywall=.02 ; timeout 3500 python ref.py V FLAGSHIP scenes=all.json dt=.003125 g_laywall=.02
r11ja-28-b	mkdir -p out ; timeout 3500 python ref.py hP HARD scenes=all.json dt=.003125
r11ja-28-c	mkdir -p out ; timeout 3500 python ref.py hN HARD scenes=all.json dt=.003125 g_laywall=.01
