r11ja-15-a	mkdir -p out ; timeout 3500 python ref.py wB HARD scenes=try3.json dt=.00625 ; timeout 3500 python ref.py wB HARD scenes=try3.json dt=.003125
r11ja-15-b	mkdir -p out ; timeout 3500 python ref.py wB HARD scenes=try3.json dt=.00625 f=.7
