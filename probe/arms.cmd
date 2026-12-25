A1	mkdir -p out && python run.py 1 1 16 && python run.py 1 1 5.657 && python run.py 1 1 8 --bq 2
A2	mkdir -p out && python run.py 1 1 4 --bq 8 && python run.py 1 1 2.828
A3	mkdir -p out && python run.py 1 1 2 --bq 8
B1	mkdir -p out && python run.py 1 3 16 && python run.py 1 3 8 && python run.py 1 3 5.657
B2	mkdir -p out && python run.py 1 3 4 --bq 8
B3	mkdir -p out && python run.py 1 3 4
C1	mkdir -p out && python run.py 1 6 16 && python run.py 1 6 8
C2	mkdir -p out && python run.py 1 6 5.657
D1	mkdir -p out && python run.py 1 4 16 && python run.py 1 4 8 && python run.py 1 5 8
U1	mkdir -p out && for n in 1 3 6; do python run.py 1 $n 4 --unseen && python run.py 1 $n 16 --unseen; done
E1	mkdir -p out && python run.py 2 1 16 && python run.py 2 1 8 && python run.py 2 1 4 && python run.py 2 3 4 --unseen
E2	mkdir -p out && python run.py 2 3 16 && python run.py 2 3 8 && python run.py 2 3 5.657
E3	mkdir -p out && python run.py 2 3 4 --bq 8
F1	mkdir -p out && python run.py 1 1 16 --r .08 && python run.py 1 1 8 --r .08 && python run.py 1 1 4 --r .08 --bq 8
Mb	mkdir -p out && python mfs.py ball 1 out/mfs_ball_1.json && python mfs.py ball 0.7 out/mfs_ball_0.7.json
M1	mkdir -p out && python mfs.py 1 1 1 out/mfs_1_1_1.json && python mfs.py 1 1 .75 out/mfs_1_1_.75.json
M2	mkdir -p out && python mfs.py 1 1 .62 out/mfs_1_1_.62.json
M3	mkdir -p out && python mfs.py 1 3 1.2 out/mfs_1_3_1.2.json && python mfs.py 1 3 .85 out/mfs_1_3_.85.json
M4	mkdir -p out && python mfs.py 1 6 1.2 out/mfs_1_6_1.2.json && python mfs.py 1 6 1 out/mfs_1_6_1.json
M5	mkdir -p out && python mfs.py 2 3 1.2 out/mfs_2_3_1.2.json && python mfs.py 2 3 .85 out/mfs_2_3_.85.json
