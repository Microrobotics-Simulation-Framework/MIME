r10aps-7-a	mkdir -p out ; python run.py scenes.json meet-off HARD .05 out/meet-off_H_.05_own3_13_n32.json rule=own3 way=1 con=3 steps=14 alarm=0 n=32 ; python run.py scenes.json obl HARD .05 out/obl_H_.05_own3_13_n32.json rule=own3 way=1 con=3 alarm=0 n=32
r10aps-7-b	mkdir -p out ; python run.py scenes.json meet-off HARD .025 out/meet-off_H_.025_own3_13_n32.json rule=own3 way=1 con=3 steps=24 alarm=0 n=32
r10aps-7-c	mkdir -p out ; python run.py scenes.json meet-off HARD .0125 out/meet-off_H_.0125_own3_13_n32.json rule=own3 way=1 con=3 steps=46 alarm=0 n=32
r10aps-7-d	mkdir -p out ; python run.py scenes.json obl HARD .025 out/obl_H_.025_own3_13_n32.json rule=own3 way=1 con=3 alarm=0 n=32
r10aps-7-e	mkdir -p out ; python run.py scenes.json obl HARD .0125 out/obl_H_.0125_own3_13_n32.json rule=own3 way=1 con=3 alarm=0 n=32
