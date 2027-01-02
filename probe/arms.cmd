r11ja-34-a	mkdir -p out ; timeout 3500 python ref.py M FLAGSHIP scenes=all.json dt=.00625 f=.7 ; timeout 1700 python ref.py T FLAGSHIP scenes=all.json dt=.00625 f=.7
r11ja-34-b	mkdir -p out ; timeout 3500 python ref.py hE HARD scenes=all.json dt=.003125
r11ja-34-c	mkdir -p out ; timeout 3500 python ref.py hF HARD scenes=all.json dt=.003125
