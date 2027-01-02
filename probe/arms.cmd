r11cat-4-a	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_cut2.json who=cat prog=rad scenes=cat.json limit=54 cut=2
r11cat-4-b	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_cut16.json who=cat prog=rad scenes=cat.json limit=54 cut=16
r11cat-4-c	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_cutfilm.json who=cat prog=rad scenes=cat.json limit=54 cut=4 way=film
r11cat-4-d	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .025 out/meet-off_H_.025_cut.json who=cat prog=rad scenes=cat.json limit=50 cut=4
r11cat-4-e	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .05 out/meet-off_H_.05_push.json who=cat prog=rad scenes=cat.json limit=45 way=push
