r11jb-bc-ra1-f-ra	mkdir -p out ; timeout 3400 python ref.py rA1 FLAGSHIP dt=.0125 out=R_rA1_FLAGSHIP_a
r11jb-bc-ra1-f-rb	mkdir -p out ; timeout 3400 python ref.py rA1 FLAGSHIP dt=.00625 out=R_rA1_FLAGSHIP_b
r11jb-bc-ra1-f-rm	mkdir -p out ; timeout 3400 python ref.py rA1 FLAGSHIP dt=.0125 f=.7 out=R_rA1_FLAGSHIP_m
r11jb-bc-rz1-f-ra	mkdir -p out ; timeout 3400 python ref.py rZ1 FLAGSHIP dt=.0125 out=R_rZ1_FLAGSHIP_a
r11jb-bc-rz1-f-rb	mkdir -p out ; timeout 3400 python ref.py rZ1 FLAGSHIP dt=.00625 out=R_rZ1_FLAGSHIP_b
r11jb-bc-rz1-f-rm	mkdir -p out ; timeout 3400 python ref.py rZ1 FLAGSHIP dt=.0125 f=.7 out=R_rZ1_FLAGSHIP_m
