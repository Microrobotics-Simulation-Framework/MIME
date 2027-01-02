r11cat-13-a	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_after.json who=cat prog=rad scenes=cat.json limit=50 cut=4 foresight=0
r11cat-13-b	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .025 out/meet-off_F_.025_after.json who=cat prog=rad scenes=cat.json limit=50 cut=4 foresight=0
r11cat-13-c	mkdir -p out ; timeout 3540 python runc.py box-disc FLAGSHIP .05 out/box-disc_F_.05_even.json who=cat prog=rad scenes=cat.json limit=50
r11cat-13-d	mkdir -p out ; timeout 3540 python runc.py box-disc FLAGSHIP .05 out/box-disc_F_.05_after.json who=cat prog=rad scenes=cat.json limit=50 cut=4 foresight=0
r11cat-13-e	mkdir -p out ; timeout 3540 python runc.py box-disc FLAGSHIP .025 out/box-disc_F_.025_after.json who=cat prog=rad scenes=cat.json limit=50 cut=4 foresight=0
