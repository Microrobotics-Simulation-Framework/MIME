r11ja-7-a	mkdir -p out ; timeout 3500 python ref.py tH HARD scenes=try.json dt=.003125 f=.7
r11ja-7-b	mkdir -p out ; timeout 3300 python ref.py tW HARD scenes=try.json dt=.0125 ; timeout 3300 python ref.py tW FLAGSHIP scenes=try.json dt=.0125
