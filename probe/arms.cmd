r11rac-fr1-a	mkdir -p out ; timeout 3500 python ref.py f-boxes HARD dt=.00625 f=.7
r11rac-fr1-b	mkdir -p out ; timeout 3500 python ref.py f-strand FLAGSHIP dt=.0125 f=.7 ; timeout 3500 python ref.py f-three FLAGSHIP dt=.0125 f=.7
r11rac-fr1-c	mkdir -p out ; timeout 3500 python ref.py f-corner FLAGSHIP dt=.00625 f=.7 ; timeout 3500 python ref.py f-boxes FLAGSHIP dt=.00625 f=.7
