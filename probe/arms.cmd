r11lin-q2-a	mkdir -p out ; timeout 3540 python run11.py meet-off HARD .025 out/plain_meet-off_HARD_.025_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q2-b	mkdir -p out ; timeout 3540 python run11.py glide_soft_G10000_HARD HARD .025 out/plain_glide_soft_G10000_HARD_HARD_.025_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q2-c	mkdir -p out ; timeout 3540 python run11.py meet-off HARD .05 out/plain_meet-off_HARD_.05_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q2-d	mkdir -p out ; timeout 3540 python run11.py pushed_HARD HARD .025 out/plain_pushed_HARD_HARD_.025_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q2-e	mkdir -p out ; timeout 3540 python run11.py glide_soft_G10000_HARD HARD .05 out/plain_glide_soft_G10000_HARD_HARD_.05_0.json who=plain lie=0 limit=52 prog=plain
r11lin-q2-f	mkdir -p out ; timeout 3540 python run11.py three HARD .025 out/plain_three_HARD_.025_0.json who=plain lie=0 limit=52 prog=plain
