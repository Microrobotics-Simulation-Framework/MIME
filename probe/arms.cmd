r11ja-14-a	mkdir -p out ; timeout 3500 python ref.py uB HARD scenes=try2.json dt=.00625 ; timeout 3500 python ref.py uB HARD scenes=try2.json dt=.003125
r11ja-14-b	mkdir -p out ; timeout 3500 python ref.py uB HARD scenes=try2.json dt=.00625 f=.7
