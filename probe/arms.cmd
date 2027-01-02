r11ja-38-a	mkdir -p out ; timeout 1800 python ref.py hF HARD scenes=all.json dt=.00625 ; timeout 1700 python ref.py hF HARD scenes=all.json dt=.00625 f=.7
r11ja-38-b	mkdir -p out ; timeout 1800 python ref.py hP HARD scenes=all.json dt=.00625 ; timeout 1700 python ref.py hP HARD scenes=all.json dt=.00625 f=.7
r11ja-38-c	mkdir -p out ; timeout 3500 python ref.py hN HARD scenes=all.json dt=.00625 g_laywall=.01 ; timeout 3500 python ref.py hN FLAGSHIP scenes=all.json dt=.00625 g_laywall=.01 ; timeout 3500 python ref.py hN FLAGSHIP scenes=all.json dt=.003125 g_laywall=.01
r11ja-38-d	mkdir -p out ; timeout 3500 python ref.py hE HARD scenes=all.json dt=.00625  ; timeout 3500 python ref.py hE FLAGSHIP scenes=all.json dt=.00625  ; timeout 3500 python ref.py hE FLAGSHIP scenes=all.json dt=.003125
