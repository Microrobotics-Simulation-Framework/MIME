r11tie-7-a	python run11.py faces HARD .05 out/lay_new_faces_H_.05_0.json prog=new who=new lie=0 limit=50 law=.025 lay=1 side=1 nr=64 ; python run11.py corner HARD .05 out/lay_new_corner_H_.05_0.json prog=new who=new lie=0 limit=50 law=.025 lay=1 side=1 nr=64
r11tie-7-b	python run11.py three HARD .05 out/lay_new_three_H_.05_0.json prog=new who=new lie=0 limit=50 law=.025 lay=1 side=1 nr=64
r11tie-7-c	python run11.py three HARD .05 out/lay_rad_three_H_.05_0.json prog=rad who=rad lie=0 limit=50 law=.025 lay=1 side=1 nr=64 ; python run11.py pair HARD .05 out/lay_new_pair_H_.05_1.json prog=new who=new lie=1 limit=50 law=.025 lay=1 side=1 nr=64
r11tie-7-d	python run11.py strand HARD .025 out/lay_new_strand_H_.025_1.json prog=new who=new lie=1 limit=50 law=.025 lay=1 side=1 nr=64
