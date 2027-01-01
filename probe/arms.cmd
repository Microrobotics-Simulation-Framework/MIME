r11rad-race6-a	mkdir -p out ; timeout 3500 python run11.py pushed_FLAGSHIP FLAGSHIP .0125 out/rad_pushed_FLAGSHIP_FLAGSHIP_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft
r11rad-race6-b	mkdir -p out ; timeout 3500 python run11.py pushed_HARD HARD .0125 out/rad_pushed_HARD_HARD_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft
r11rad-race6-c	mkdir -p out ; timeout 3500 python run11.py glide_soft_G10000_FLAGSHIP FLAGSHIP .0125 out/rad_glide_soft_G10000_FLAGSHIP_FLAGSHIP_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft
r11rad-race6-d	mkdir -p out ; timeout 3500 python run11.py meet-off FLAGSHIP .0125 out/rad_meet-off_FLAGSHIP_.0125_0.json who=rad lie=0 limit=55 prog=rad soft=rsoft
