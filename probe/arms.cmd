r11lin-q23-a	mkdir -p out ; timeout 3540 python run11.py three HARD .0125 out/two_three_HARD_.0125_0.json who=two lie=0 limit=52 prog=plain two=1
r11lin-q23-b	mkdir -p out ; timeout 3540 python run11.py three FLAGSHIP .0125 out/two_three_FLAGSHIP_.0125_0.json who=two lie=0 limit=52 prog=plain two=1
r11lin-q23-c	mkdir -p out ; timeout 3540 python run11.py strand HARD .0125 out/two_strand_HARD_.0125_0.json who=two lie=0 limit=52 prog=plain two=1 ; timeout 3540 python run11.py faces HARD .0125 out/two_faces_HARD_.0125_0.json who=two lie=0 limit=52 prog=plain two=1
