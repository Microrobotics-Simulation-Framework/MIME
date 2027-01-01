r11rac-fra-a	mkdir -p out ; timeout 3500 python ref.py f-strand FLAGSHIP dt=.0125 ; timeout 3500 python ref.py f-strand FLAGSHIP dt=.00625
r11rac-fra-b	mkdir -p out ; timeout 3500 python ref.py f-three FLAGSHIP dt=.0125 ; timeout 3500 python ref.py f-three FLAGSHIP dt=.00625
r11rac-fra-c	mkdir -p out ; timeout 3500 python ref.py f-corner FLAGSHIP dt=.00625 ; timeout 3500 python ref.py f-corner FLAGSHIP dt=.003125
r11rac-fra-d	mkdir -p out ; timeout 3500 python ref.py f-boxes FLAGSHIP dt=.00625 ; timeout 3500 python ref.py f-boxes FLAGSHIP dt=.003125
r11rac-fra-e	mkdir -p out ; timeout 3500 python ref.py f-strand HARD dt=.0125 ; timeout 3500 python ref.py f-strand HARD dt=.00625
r11rac-fra-f	mkdir -p out ; timeout 3500 python ref.py f-strand HARD dt=.0125 f=.7
r11rac-fra-g	mkdir -p out ; timeout 3500 python ref.py f-three HARD dt=.0125
r11rac-fra-h	mkdir -p out ; timeout 3500 python ref.py f-three HARD dt=.00625
r11rac-fra-i	mkdir -p out ; timeout 3500 python ref.py f-three HARD dt=.0125 f=.7
r11rac-fra-j	mkdir -p out ; timeout 3500 python ref.py f-corner HARD dt=.00625
r11rac-fra-k	mkdir -p out ; timeout 3500 python ref.py f-corner HARD dt=.003125
r11rac-fra-l	mkdir -p out ; timeout 3500 python ref.py f-corner HARD dt=.00625 f=.7
r11rac-fra-m	mkdir -p out ; timeout 3500 python ref.py f-boxes HARD dt=.00625
r11rac-fra-n	mkdir -p out ; timeout 3500 python ref.py f-boxes HARD dt=.003125
