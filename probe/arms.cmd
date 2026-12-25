cap0	mkdir -p out && python run.py capsule_03_0 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py capsule_01_0 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py capsule_003_0 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py capsule_001_0 4:2:1 6:2:1 6:1.4:1 8:2:1
cap1	mkdir -p out && python run.py capsule_03_1 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py capsule_01_1 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py capsule_003_1 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py capsule_001_1 4:2:1 6:2:1 6:1.4:1 8:2:1
ell0	mkdir -p out && python run.py ellipsoid_03_0 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py ellipsoid_01_0 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py ellipsoid_003_0 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py ellipsoid_001_0 4:2:1 6:2:1 6:1.4:1 8:2:1
ell1	mkdir -p out && python run.py ellipsoid_03_1 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py ellipsoid_01_1 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py ellipsoid_003_1 4:2:1 6:2:1 6:1.4:1 8:2:1 && python run.py ellipsoid_001_1 4:2:1 6:2:1 6:1.4:1 8:2:1
boxa0	mkdir -p out && python run.py box_03_0 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2 && python run.py box_01_0 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2
boxb0	mkdir -p out && python run.py box_003_0 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2 && python run.py box_001_0 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2
two0	mkdir -p out && python run.py two_03_0 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1 && python run.py two_01_0 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1 && python run.py two_003_0 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1 && python run.py two_001_0 4:2:1 6:2:1 6:1.4:1 8:2:1 8:1.4:1
boxa1	mkdir -p out && python run.py box_03_1 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2 && python run.py box_01_1 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2
boxb1	mkdir -p out && python run.py box_003_1 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2 && python run.py box_001_1 4:2:1 6:2:1 6:1.4:1 8:2:1 5:2:2 7:2:2
ctl	mkdir -p out && python run.py capsule_01_0 6:2:1:0.001 && python run.py two_01_0 6:2:1:0.001 && python run.py ellipsoid_01_0 6:2:1:0.001 && python run.py c_ball_01 8:2:1:0.001 && python run.py box_01_0 6:2:1:0.001 && python run.py rods_1_1_r016 6:3:1:0.001
r11	mkdir -p out && python run.py rods_1_1_r016 4:2:1 6:2:1 5:1.4:1 6:3:1 8:3:1 && python run.py rods_2_1_r016 4:2:1 6:2:1 6:3:1 8:3:1 && python run.py rods_1_1_r008 4:2:1 6:2:1 6:3:1 8:3:1
tube	mkdir -p out && python run.py tube 6:2:1 8:2:1 6:2:2 8:2:2 && python run.py tube,rc=.9 6:2:1 8:2:1
