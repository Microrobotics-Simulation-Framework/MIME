r11cat-1-a	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_even.json who=cat prog=rad scenes=cat.json limit=54
r11cat-1-b	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_film.json who=cat prog=rad scenes=cat.json limit=54 way=film
r11cat-1-c	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .025 out/meet-off_F_.025_film.json who=cat prog=rad scenes=cat.json limit=54 way=film
r11cat-1-d	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_cut.json who=cat prog=rad scenes=cat.json limit=54 cut=4
r11cat-1-e	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .025 out/meet-off_F_.025_cut.json who=cat prog=rad scenes=cat.json limit=54 cut=4
r11cat-1-f	mkdir -p out ; timeout 3540 python runc.py meet-off FLAGSHIP .05 out/meet-off_F_.05_rev.json who=cat prog=rad scenes=cat.json limit=54 way=rev
r11cat-1-g	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .05 out/meet-off_H_.05_film.json who=cat prog=rad scenes=cat.json limit=45 way=film
r11cat-1-h	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .05 out/meet-off_H_.05_cut.json who=cat prog=rad scenes=cat.json limit=52 cut=4
r11cat-1-i	mkdir -p out ; timeout 3540 python runc.py meet-off HARD .025 out/meet-off_H_.025_first.json who=cat prog=rad1 scenes=cat.json limit=50
r11cat-1-j	mkdir -p out ; timeout 3540 python runc.py meet FLAGSHIP .05 out/meet_F_.05_film.json who=cat prog=rad scenes=cat.json limit=25 way=film ; timeout 3540 python runc.py meet FLAGSHIP .05 out/meet_F_.05_cut.json who=cat prog=rad scenes=cat.json limit=28 cut=4
r11cat-1-k	mkdir -p out ; timeout 3540 python runc.py pair FLAGSHIP .05 out/pair_F_.05_off.json who=cat prog=rad scenes=cat.json limit=20  ; timeout 3540 python runc.py pair FLAGSHIP .05 out/pair_F_.05_off2.json who=cat prog=rad scenes=cat.json limit=20 way=film cut=4 ; timeout 3540 python runc.py pair FLAGSHIP .05 out/pair_F_.05_told-even.json who=cat prog=rad scenes=cat.json limit=20 film1=1 ; timeout 3540 python runc.py pair FLAGSHIP .05 out/pair_F_.05_told-film.json who=cat prog=rad scenes=cat.json limit=20 film1=1 way=film
