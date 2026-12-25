k1	mkdir -p out && python run.py box_001_0 6:2/3:1 8:1.4/3:1 && python run.py box_003_0 6:2/3:1 8:1.4/3:1 && python run.py mixed_001_0 6:2/3:1 8:1.4/3:1 && python run.py mixed_003_0 6:2/3:1 8:1.4/3:1
k2	mkdir -p out && python run.py plate_001_0 6:2/3:1 7:1.4/3:1 && python run.py plate_003_0 6:2/3:1 8:1.4/3:1 && python run.py two_003_1 6:2/3:1 8:1.4/3:1
k3	mkdir -p out && python run.py c_2cap_cross_001 6:2/3:1 8:1.4/3:1 && python run.py c_2cap_par_003 6:3/5:1 6:2/3:1 8:3/5:1
k4	mkdir -p out && python run.py rods_1_1_r016 6:2/3:1 8:3/5:1 7:1.4/3:1 && python run.py rods_1_1_r008 6:2/3:1 8:3/5:1 && python run.py rods_2_1_r016 6:2/3:1 8:3/5:1
k5	mkdir -p out && python run.py fin,rf=.9,tz=.1 3:5:2 4:5:2 && python run.py fin,rf=.9,tz=.03 3:5:2 4:5:2
k6	mkdir -p out && python run.py fin,rf=.97,tz=.1 3:5:2 4:5:2 && python run.py fin,rf=.97,tz=.03 3:5:2 4:5:2
k7	mkdir -p out && python run.py ellipsoid_001_0 8:3/5:1 6:2/3:1 && python run.py ellipsoid_001_1 8:3/5:1 6:2/3:1
