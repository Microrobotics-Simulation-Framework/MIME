r11rad-race2-a	mkdir -p out ; timeout 3500 python run11.py three HARD .0125 out/rad_three_HARD_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft
r11rad-race2-b	mkdir -p out ; timeout 3500 python run11.py three FLAGSHIP .0125 out/rad_three_FLAGSHIP_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft
r11rad-race2-c	mkdir -p out ; timeout 3500 python run11.py strand HARD .0125 out/rad_strand_HARD_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft ; timeout 3500 python run11.py pair FLAGSHIP .0125 out/rad_pair_FLAGSHIP_.0125_3.json who=rad lie=3 limit=55 prog=rad soft=rsoft
