r11jb-ca-rz2-f-ra	mkdir -p out ; timeout 3400 python ref.py rZ2 FLAGSHIP dt=.0125 out=R_rZ2_FLAGSHIP_a
r11jb-ca-rz2-f-rb	mkdir -p out ; timeout 3400 python ref.py rZ2 FLAGSHIP dt=.00625 out=R_rZ2_FLAGSHIP_b
r11jb-ca-rz2-f-rm	mkdir -p out ; timeout 3400 python ref.py rZ2 FLAGSHIP dt=.0125 f=.7 out=R_rZ2_FLAGSHIP_m
r11jb-ca-rb2-f-ra	mkdir -p out ; timeout 3400 python ref.py rB2 FLAGSHIP dt=.0125 out=R_rB2_FLAGSHIP_a
r11jb-ca-rb2-f-rb	mkdir -p out ; timeout 3400 python ref.py rB2 FLAGSHIP dt=.00625 out=R_rB2_FLAGSHIP_b
r11jb-ca-rb2-f-rm	mkdir -p out ; timeout 3400 python ref.py rB2 FLAGSHIP dt=.0125 f=.7 out=R_rB2_FLAGSHIP_m
