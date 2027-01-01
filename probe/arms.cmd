r10aps-2-a	mkdir -p out ; python run.py scenes.json meet-off HARD .05 out/meet-off_H_.05_own3_11_n32.json rule=own3 way=1 con=1 steps=14 alarm=0 n=32
r10aps-2-b	mkdir -p out ; python run.py scenes.json meet-off HARD .025 out/meet-off_H_.025_own3_11_n32.json rule=own3 way=1 con=1 steps=22 alarm=0 n=32
r10aps-2-c	mkdir -p out ; python run.py scenes.json obl HARD .05 out/obl_H_.05_own3_11_n32.json rule=own3 way=1 con=1 alarm=0 n=32
r10aps-2-d	mkdir -p out ; python run.py scenes.json obl HARD .025 out/obl_H_.025_own3_11_n32.json rule=own3 way=1 con=1 alarm=0 n=32
r10aps-2-e	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_end_11.json rule=end way=1 con=1 steps=14 ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_page_11.json rule=page way=1 con=1 steps=14
r10aps-2-f	mkdir -p out ; python run.py scenes.json flat FLAGSHIP .05 out/flat_F_.05_own3_11.json rule=own3 way=1 con=1 ; python run.py scenes.json flat FLAGSHIP .05 out/flat_F_.05_page_00.json rule=page way=0 con=0
r10aps-2-g	mkdir -p out ; python run.py scenes.json tip FLAGSHIP .05 out/tip_F_.05_own3_11.json rule=own3 way=1 con=1 ; python run.py scenes.json tip FLAGSHIP .05 out/tip_F_.05_page_00.json rule=page way=0 con=0
r10aps-2-h	mkdir -p out ; python run.py scenes.json press FLAGSHIP .05 out/press_F_.05_own3_11.json rule=own3 way=1 con=1 ; python run.py scenes.json press FLAGSHIP .05 out/press_F_.05_page_00.json rule=page way=0 con=0
