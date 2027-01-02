r11ja-12-a	mkdir -p out ; timeout 3500 python ref.py tT HARD scenes=try.json dt=.0125 ; timeout 3500 python ref.py tT HARD scenes=try.json dt=.0125 f=.7
r11ja-12-b	mkdir -p out ; timeout 3500 python ref.py tT HARD scenes=try.json dt=.0125 f=.5
r11ja-12-c	mkdir -p out ; timeout 3500 python ref.py tM HARD scenes=try.json dt=.0125 ; timeout 3500 python ref.py tM HARD scenes=try.json dt=.0125 f=.7
r11ja-12-d	mkdir -p out ; timeout 3500 python ref.py tM HARD scenes=try.json dt=.0125 f=.5
r11ja-12-e	mkdir -p out ; timeout 3500 python ref.py tB HARD scenes=try.json dt=.00625 g_laywall=.007 g_hc=.0003
r11ja-12-f	mkdir -p out ; timeout 3500 python ref.py tT HARD scenes=try.json dt=.00625 g_lay=.006
