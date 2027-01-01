a0	mkdir -p out ; timeout 3500 python run11.py corner HARD .0125 out/new_corner_HARD_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
b1	mkdir -p out ; timeout 3500 python run11.py strand FLAGSHIP .0125 out/new_strand_FLAGSHIP_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
c2	mkdir -p out ; timeout 3500 python run11.py strand HARD .0125 out/new_strand_HARD_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
d3	mkdir -p out ; timeout 3500 python run11.py faces FLAGSHIP .0125 out/new_faces_FLAGSHIP_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
e4	mkdir -p out ; timeout 3500 python run11.py faces HARD .0125 out/new_faces_HARD_.0125_0.json who=new lie=0 limit=50 prog=new soft=newsoft
f5	mkdir -p out ; timeout 3500 python run11.py pair FLAGSHIP .0125 out/new_pair_FLAGSHIP_.0125_3.json who=new lie=3 limit=50 prog=new soft=newsoft
