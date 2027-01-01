a0	mkdir -p out ; timeout 3500 python run11.py pair HARD .0125 out/new_pair_HARD_.0125_3.json who=new lie=3 limit=50 prog=new soft=newsoft
b1	mkdir -p out ; timeout 3500 python run11.py pair FLAGSHIP .0125 out/new_pair_FLAGSHIP_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
c2	mkdir -p out ; timeout 3500 python run11.py pair HARD .0125 out/new_pair_HARD_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
d3	mkdir -p out ; timeout 3500 python run11.py pair FLAGSHIP .0125 out/new_pair_FLAGSHIP_.0125_1.json who=new lie=1 limit=50 prog=new soft=newsoft
e4	mkdir -p out ; timeout 3500 python run11.py pair HARD .0125 out/new_pair_HARD_.0125_1.json who=new lie=1 limit=50 prog=new soft=newsoft
