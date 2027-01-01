r11lin-q35-a	mkdir -p out ; timeout 3540 python run11.py corner HARD .0083333333 out/two_corner_HARD_.0083333333_0.json who=two lie=0 limit=52 prog=plain two=1
r11lin-q35-b	mkdir -p out ; timeout 3540 python run11.py faces FLAGSHIP .0083333333 out/two_faces_FLAGSHIP_.0083333333_0.json who=two lie=0 limit=52 prog=plain two=1
r11lin-q35-c	mkdir -p out ; timeout 3540 python run11.py pair HARD .0083333333 out/two_pair_HARD_.0083333333_3.json who=two lie=3 limit=52 prog=plain two=1
r11lin-q35-d	mkdir -p out ; timeout 3540 python run11.py faces HARD .0083333333 out/two_faces_HARD_.0083333333_0.json who=two lie=0 limit=52 prog=plain two=1
r11lin-q35-e	mkdir -p out ; timeout 3540 python run11.py strand HARD .0083333333 out/two_strand_HARD_.0083333333_0.json who=two lie=0 limit=52 prog=plain two=1
r11lin-q35-f	mkdir -p out ; timeout 3540 python run11.py three FLAGSHIP .0083333333 out/two_three_FLAGSHIP_.0083333333_0.json who=two lie=0 limit=52 prog=plain two=1
