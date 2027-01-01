a	mkdir -p out ; timeout 3500 python run11.py pair HARD .05 out/b_pair_H_l3.json who=new prog=new soft=newsoft limit=55 lie=3 ahead=2 ; true
b	mkdir -p out ; timeout 3500 python run11.py pair HARD .05 out/b_pair_H_l0.json who=new prog=new soft=newsoft limit=55 ahead=2 ; timeout 3500 python run11.py pair FLAGSHIP .05 out/b_pair_F_l3.json who=new prog=new soft=newsoft limit=55 lie=3 ahead=2 ; true
c	mkdir -p out ; timeout 3500 python run11.py strand HARD .05 out/b_strand_H.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
d	mkdir -p out ; timeout 3500 python run11.py disc-glide HARD .05 out/b_disc_H.json who=new prog=new soft=newsoft limit=55 ahead=2 ; timeout 3500 python run11.py corner HARD .05 out/b_corner_H.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
e	mkdir -p out ; timeout 3500 python run11.py three HARD .05 out/b_three_H.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
f	mkdir -p out ; timeout 3500 python run11.py meet-off FLAGSHIP .05 out/b_meetoff_F.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
g	mkdir -p out ; timeout 3500 python run11.py meet-off FLAGSHIP .025 out/b_meetoff_F25.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
h	mkdir -p out ; timeout 3500 python run11.py meet-off HARD .05 out/b_meetoff_H.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
i	mkdir -p out ; timeout 3500 python run11.py faces HARD .05 out/b_faces_H.json who=new prog=new soft=newsoft limit=55 ahead=2 ; true
j	mkdir -p out ; timeout 3500 python run11.py three HARD .05 out/k_three_H.json who=new prog=new soft=newsoft limit=55  ; true
