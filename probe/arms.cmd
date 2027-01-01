a	mkdir -p out ; timeout 3500 python run11.py strand HARD .05 out/strand_H_a0.json who=new prog=new soft=newsoft limit=55 ahead=0 ; true
b	mkdir -p out ; timeout 3500 python run11.py strand HARD .05 out/strand_H_a1.json who=new prog=new soft=newsoft limit=55  ; true
c	mkdir -p out ; timeout 3500 python run11.py strand HARD .05 out/strand_H_a0_cells.json who=new prog=new soft=newsoft limit=55 ahead=0 level=.5 steps=16 ; true
d	mkdir -p out ; timeout 3500 python run11.py disc-glide HARD .05 out/disc_H_a1.json who=new prog=new soft=newsoft limit=55  ; timeout 3500 python run11.py disc-glide HARD .05 out/disc_H_a0.json who=new prog=new soft=newsoft limit=55 ahead=0 ; true
e	mkdir -p out ; timeout 3500 python run11.py pair HARD .05 out/pair_H_a1_l0.json who=new prog=new soft=newsoft limit=55 lie=0 ; timeout 3500 python run11.py pair HARD .05 out/pair_H_a1_l1.json who=new prog=new soft=newsoft limit=55 lie=1 ; true
f	mkdir -p out ; timeout 3500 python run11.py pair HARD .05 out/pair_H_a1_l3.json who=new prog=new soft=newsoft limit=55 lie=3 ; true
g	mkdir -p out ; timeout 3500 python run11.py pair HARD .05 out/pair_H_a1_l4.json who=new prog=new soft=newsoft limit=55 lie=4 ; timeout 3500 python run11.py pair HARD .05 out/pair_H_a1_l2.json who=new prog=new soft=newsoft limit=55 lie=2 ; true
h	mkdir -p out ; timeout 3500 python run11.py corner HARD .05 out/corner_H_a1.json who=new prog=new soft=newsoft limit=55  ; true
i	mkdir -p out ; timeout 3500 python run11.py stop-in FLAGSHIP .05 out/stopin_F.json who=new prog=new soft=newsoft limit=55  ; timeout 3500 python run11.py stop-on FLAGSHIP .05 out/stopon_F.json who=new prog=new soft=newsoft limit=55  ; true
j	mkdir -p out ; timeout 3500 python run11.py glide_soft_G10000_FLAGSHIP FLAGSHIP .05 out/gli_F.json who=new prog=new soft=newsoft limit=55  ; true
k	mkdir -p out ; timeout 3500 python run11.py pair HARD .05 out/pair_H_line_l3.json who=new prog=new soft=newsoft limit=55 lie=3 wind=line mean=0 ; true
l	mkdir -p out ; timeout 3500 python run11.py strand FLAGSHIP .05 out/strand_F_a1.json who=new prog=new soft=newsoft limit=55  ; true
