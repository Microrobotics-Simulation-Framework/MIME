r10aps-5-a	mkdir -p out ; python run.py scenes.json cradle HARD .05 out/cradle_H_.05_own3_11.json rule=own3 way=1 con=1 alarm=0 n=32 ; python run.py scenes.json cradle HARD .05 out/cradle_H_.05_page_00.json rule=page way=0 con=0 alarm=0
r10aps-5-b	mkdir -p out ; python run.py scenes.json cradle HARD .05 out/cradle_H_.05_own5_11.json rule=own5 way=1 con=1 alarm=0 n=32
r10aps-5-c	mkdir -p out ; python run.py scenes.json cradle HARD .0125 out/cradle_H_.0125_own5_11.json rule=own5 way=1 con=1 alarm=0 n=32 steps=12
r10aps-5-d	mkdir -p out ; python run.py scenes.json tri HARD .05 out/tri_H_.05_own3_11.json rule=own3 way=1 con=1 alarm=0 n=32 steps=9
r10aps-5-e	mkdir -p out ; python run.py scenes.json tri HARD .05 out/tri_H_.05_own5_11.json rule=own5 way=1 con=1 alarm=0 n=32 steps=9
r10aps-5-f	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_straight3_11.json rule=straight3 way=1 con=1 steps=14 alarm=0 n=32 ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_noT_11.json rule=noT way=1 con=1 steps=14 alarm=0
r10aps-5-g	mkdir -p out ; python run.py scenes.json flat FLAGSHIP .025 out/flat_F_.025_own3_11.json rule=own3 way=1 con=1 alarm=0 n=32
