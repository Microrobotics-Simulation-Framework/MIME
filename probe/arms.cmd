r11ja-6-a	mkdir -p out ; timeout 3500 python ref.py tS FLAGSHIP scenes=try.json dt=.00625 f=.7 ; timeout 3500 python ref.py tR FLAGSHIP scenes=try.json dt=.00625 f=.7
r11ja-6-b	mkdir -p out ; timeout 3500 python ref.py tT HARD scenes=try.json dt=.003125 f=.7
r11ja-6-c	mkdir -p out ; timeout 3500 python ref.py tB HARD scenes=try.json dt=.003125 f=.7 g_laywall=.02
