r11rad-8-a	mkdir -p out ; python run11.py meet-off HARD .05 out/meet-off_H_.05.json who=rad prog=rad limit=55
r11rad-8-b	mkdir -p out ; python run11.py pushed_HARD HARD .05 out/pushed_H_.05.json who=rad prog=rad soft=rsoft limit=55
r11rad-8-c	mkdir -p out ; python run11.py meet-off FLAGSHIP .05 out/meet-off_F_.05.json who=rad prog=rad
r11rad-8-d	mkdir -p out ; python run11.py glide_soft_G10000_HARD HARD .05 out/glide_H_.05.json who=rad prog=rad soft=rsoft limit=55
