r10aps-11-a	mkdir -p out ; python run.py scenes.json meet-off HARD .05 out/meet-off_H_.05_own3_13_n32_tol1e-3_gtol1e-2.json rule=own3 way=1 con=3 steps=14 alarm=0 n=32 tol=1e-3 gtol=1e-2
r10aps-11-b	mkdir -p out ; python run.py scenes.json meet-off HARD .025 out/meet-off_H_.025_own3_13_n32_tol1e-3_gtol1e-2.json rule=own3 way=1 con=3 steps=24 alarm=0 n=32 tol=1e-3 gtol=1e-2
r10aps-11-c	mkdir -p out ; python run.py scenes.json meet-off HARD .0125 out/meet-off_H_.0125_own3_13_n32_tol1e-3_gtol1e-2.json rule=own3 way=1 con=3 steps=46 alarm=0 n=32 tol=1e-3 gtol=1e-2
r10aps-11-d	mkdir -p out ; python run.py scenes.json obl HARD .05 out/obl_H_.05_own3_13_n32_tol1e-3_gtol1e-2.json rule=own3 way=1 con=3 alarm=0 n=32 tol=1e-3 gtol=1e-2
r10aps-11-e	mkdir -p out ; python run.py scenes.json meet-off FLAGSHIP .05 out/meet-off_F_.05_own5_13.json rule=own5 way=1 con=3 steps=14 alarm=0 ; python run.py scenes.json meet FLAGSHIP .05 out/meet_F_.05_own5_13.json rule=own5 way=1 con=3 steps=14 alarm=0
