r11rac-gna-a	mkdir -p out ; timeout 3500 python run11.py f-three HARD .025 out/new_f-three_HARD_.025.json who=new limit=54 prog=new soft=newsoft
r11rac-gna-b	mkdir -p out ; timeout 3500 python run11.py f-three FLAGSHIP .025 out/new_f-three_FLAGSHIP_.025.json who=new limit=54 prog=new soft=newsoft
r11rac-gna-c	mkdir -p out ; timeout 3500 python run11.py f-three HARD .05 out/new_f-three_HARD_.05.json who=new limit=54 prog=new soft=newsoft
r11rac-gna-d	mkdir -p out ; timeout 3500 python run11.py f-boxes HARD .025 out/new_f-boxes_HARD_.025.json who=new limit=54 prog=new soft=newsoft
r11rac-gna-e	mkdir -p out ; timeout 3500 python run11.py f-boxes FLAGSHIP .025 out/new_f-boxes_FLAGSHIP_.025.json who=new limit=54 prog=new soft=newsoft
r11rac-gna-f	mkdir -p out ; timeout 3500 python run11.py f-strand HARD .025 out/new_f-strand_HARD_.025.json who=new limit=54 prog=new soft=newsoft ; timeout 3500 python run11.py f-strand HARD .05 out/new_f-strand_HARD_.05.json who=new limit=54 prog=new soft=newsoft
r11rac-gna-g	mkdir -p out ; timeout 3500 python run11.py f-corner HARD .025 out/new_f-corner_HARD_.025.json who=new limit=54 prog=new soft=newsoft ; timeout 3500 python run11.py f-corner HARD .05 out/new_f-corner_HARD_.05.json who=new limit=54 prog=new soft=newsoft
