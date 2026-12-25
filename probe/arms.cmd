m0	mkdir -p out && python run.py capsule_01_0 6:2/3:1 8:2/3:1 && python run.py capsule_01_1 6:2/3:1 8:2/3:1 && python run.py ellipsoid_003_0 6:2/3:1 8:2/3:1
m1	mkdir -p out && python run.py two_01_0 6:2/3:1 8:2/3:1 && python run.py two_01_1 6:2/3:1 8:2/3:1 && python run.py z_two 6:2/3:1 8:2/3:1 && python run.py z_ell_film 6:2/3:1 8:2/3:1
m2	mkdir -p out && python run.py box_01_0 6:2/3:1 8:2/3:1 && python run.py box_01_1 6:2/3:1 8:2/3:1
m3	mkdir -p out && python run.py plate_01_0 6:2/3:1 8:2/3:1 && python run.py mixed_01_0 6:2/3:1 8:2/3:1
m4	mkdir -p out && python run.py c_2ball_01 6:2/3:1 8:2/3:1 && python run.py c_2ball_003 6:2/3:1 8:2/3:1 && python run.py c_2ball_001 6:2/3:1 8:2/3:1 && python run.py c_2cap_cross_01 6:2/3:1 8:2/3:1 && python run.py c_2cap_cross_003 6:2/3:1 8:2/3:1
m5	mkdir -p out && python run.py c_ball_01 6:2/3:1 8:2/3:1 && python run.py c_ball_003 6:2/3:1 8:2/3:1 && python run.py tube,rc=.9 6:2/3:1 8:2/3:1
m6	mkdir -p out && python run.py c_2cap_par_01 6:2/3:1 8:3/5:1 && python run.py c_2cap_par_001 5:3/5:1 6:3/5:1
t	mkdir -p out && python run.py t_ball_01 6:2/3:1 8:2/3:1 && PASSES=1 python run.py t_ball_01 4:2:1 6:2:1 8:2:1 && python run.py t_ball_003 6:2/3:1 8:2/3:1 && PASSES=1 python run.py t_ball_003 4:2:1 6:2:1 8:2:1 && python run.py t_ball_001 6:2/3:1 8:2/3:1 && PASSES=1 python run.py t_ball_001 4:2:1 6:2:1 8:2:1
