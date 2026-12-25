r08a	mkdir -p out && RS=1 CG=.35 python mfs.py 1 1 .85 out/mfs_1_1_.85_r1_c.35_rad.08.json .08 3.4
r08b	mkdir -p out && RS=2 CG=.35 python mfs.py 1 1 .85 out/mfs_1_1_.85_r2_c.35_rad.08.json .08 3.4
r08c	mkdir -p out && RS=3 CG=.35 python mfs.py 1 1 1 out/mfs_1_1_1_r3_c.35_rad.08.json .08 3.4
s2q2	mkdir -p out && python run.py 2 1 2 --bq 8
s2q4	mkdir -p out && python run.py 2 1 4 --bq 8 && python run.py 2 1 5.657
s2u	mkdir -p out && python run.py 2 1 4 --unseen
