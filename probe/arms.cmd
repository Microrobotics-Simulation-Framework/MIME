b1	mkdir -p out && python run.py c_cube_free 4:2:1 6:2:1 8:2:1 5:2:2 7:2:2 6:2:3 8:2:3 && python run.py c_box_ball 4:2:1 6:2:1 8:2:1 5:2:2 7:2:2 8:2:2
b2	mkdir -p out && python run.py c_ball_03 6:2:1 8:2:1 8:1.4:1 && python run.py c_ball_01 6:2:1 8:2:1 8:1.4:1 && python run.py c_ball_003 6:2:1 8:2:1 8:1.4:1
b3	mkdir -p out && python run.py c_ball_001 6:2:1 8:2:1 8:1.4:1 9:1.4:1 && python run.py c_ball_0003 6:2:1 8:2:1 8:1.4:1 9:1.4:1
two1	mkdir -p out && python run.py two_03_1 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1 && python run.py two_01_1 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1 && python run.py two_003_1 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1 && python run.py two_001_1 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1
pla	mkdir -p out && python run.py plate_03_0 4:2:1 6:2:1 8:2:1 6:1.4:1 && python run.py plate_01_0 4:2:1 6:2:1 8:2:1 6:1.4:1
plb	mkdir -p out && python run.py plate_003_0 4:2:1 6:2:1 8:2:1 6:1.4:1 && python run.py plate_001_0 4:2:1 6:2:1 8:2:1 6:1.4:1
mix	mkdir -p out && python run.py mixed_03_0 4:2:1 6:2:1 8:2:1 6:1.4:1 && python run.py mixed_01_0 4:2:1 6:2:1 8:2:1 6:1.4:1 && python run.py mixed_003_0 4:2:1 6:2:1 8:2:1 6:1.4:1 && python run.py mixed_001_0 4:2:1 6:2:1 8:2:1 6:1.4:1
cc01	mkdir -p out && python run.py c_2ball_01 6:2:1 8:2:1 8:1.4:1 && python run.py c_2cap_cross_01 6:2:1 8:2:1 6:1.4:1 6:2:2 && python run.py c_2cap_par_01 4:2:1 6:2:1 8:3:1 6:1.4:1
cc003	mkdir -p out && python run.py c_2ball_003 6:2:1 8:2:1 8:1.4:1 && python run.py c_2cap_cross_003 6:2:1 8:2:1 6:1.4:1 6:2:2 && python run.py c_2cap_par_003 4:2:1 6:2:1 8:3:1 6:1.4:1
cc001	mkdir -p out && python run.py c_2ball_001 6:2:1 8:2:1 8:1.4:1 && python run.py c_2cap_cross_001 6:2:1 8:2:1 6:1.4:1 6:2:2 && python run.py c_2cap_par_001 4:2:1 6:2:1 8:3:1 6:1.4:1
tube	mkdir -p out && python run.py tube 4:2:1 6:2:1 8:2:1 6:2:2 && python run.py tube,rc=.9 6:2:1 8:2:1
