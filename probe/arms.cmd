r11sq2-1-a	mkdir -p out ; timeout 3400 python ref.py sq HARD scenes=sq.json dt=.003125
r11sq2-1-b	mkdir -p out ; timeout 3400 python ref.py sq HARD scenes=sq.json dt=.00625 f=.7
r11sq2-1-c	mkdir -p out ; timeout 3400 python ref.py sq HARD scenes=sq.json dt=.00625 ; timeout 3400 python ref.py sq FLAGSHIP scenes=sq.json dt=.00625
r11sq2-1-d	mkdir -p out ; timeout 3400 python ref.py sq FLAGSHIP scenes=sq.json dt=.003125 ; timeout 3400 python ref.py sq FLAGSHIP scenes=sq.json dt=.00625 f=.7
r11sq2-1-e	mkdir -p out ; timeout 3400 python ref.py sw HARD scenes=sq.json dt=.003125
r11sq2-1-f	mkdir -p out ; timeout 3400 python ref.py sw HARD scenes=sq.json dt=.00625 f=.7
r11sq2-1-g	mkdir -p out ; timeout 3400 python ref.py sw HARD scenes=sq.json dt=.00625 ; timeout 3400 python ref.py sw FLAGSHIP scenes=sq.json dt=.00625
r11sq2-1-h	mkdir -p out ; timeout 3400 python ref.py sw FLAGSHIP scenes=sq.json dt=.003125 ; timeout 3400 python ref.py sw FLAGSHIP scenes=sq.json dt=.00625 f=.7
