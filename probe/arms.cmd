r11rac-3-a	mkdir -p out ; timeout 3540 python ref.py meet-off HARD c=.2 dt=.0125 f=1.4 gmin=3e-7
r11rac-3-b	mkdir -p out ; timeout 3540 python ref.py meet-off HARD c=.1 dt=.0125 f=1.4 gmin=3e-7
r11rac-3-c	mkdir -p out ; timeout 3540 python ref.py meet-off HARD c=.2 dt=.0125 f=1 gmin=3e-7
r11rac-3-d	mkdir -p out ; timeout 3540 python ref.py meet-off FLAGSHIP c=.2 dt=.0125 f=1.4 gmin=3e-5
r11rac-3-e	mkdir -p out ; timeout 3540 python ref.py meet-off HARD c=.2 dt=.00625 f=1.4 gmin=3e-7
