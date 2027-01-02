r11cat-6-h	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .05 out/meet-off_H_.05_cut.json who=cat prog=rad scenes=cat.json limit=52 cut=4 resume=h05.state
r11cat-6-b1	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .025 out/meet-off_H_.025_first1.json who=cat prog=rad1 scenes=cat.json limit=50 lie=1 steps=13
r11cat-6-b2	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .025 out/meet-off_H_.025_first2.json who=cat prog=rad1 scenes=cat.json limit=50 lie=2 steps=13
r11cat-6-b5	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .025 out/meet-off_H_.025_first5.json who=cat prog=rad1 scenes=cat.json limit=50 lie=5 steps=13
