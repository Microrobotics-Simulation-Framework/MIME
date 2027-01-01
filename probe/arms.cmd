r11lin-q22-a	mkdir -p out ; timeout 3540 python run11.py faces HARD .0083333333 out/plain_faces_HARD_.0083333333_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q22-b	mkdir -p out ; timeout 3540 python run11.py strand HARD .0083333333 out/plain_strand_HARD_.0083333333_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q22-c	mkdir -p out ; timeout 3540 python run11.py three FLAGSHIP .0083333333 out/plain_three_FLAGSHIP_.0083333333_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q22-d	mkdir -p out ; timeout 3540 python run11.py three HARD .0083333333 out/plain_three_HARD_.0083333333_0.json who=plain lie=0 limit=52 prog=plain
