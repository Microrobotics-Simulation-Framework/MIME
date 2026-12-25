a	mkdir -p out && python run.py rods_1_3_r016 7:3/5:1 6:2/3:1
b	mkdir -p out && python run.py rods_2_3_r016 7:3/5:1 6:2/3:1
c	mkdir -p out && python run.py rods_1_6_r016 5:3/5:1 4:2/3:1 5:4/6:1 6:5/8:1
d	mkdir -p out && TAG=turn_ CAVTURN=1 python run.py capsule_001_1 8:2/3:1 && TAG=turn_ CAVTURN=1 python run.py box_001_1 8:2/3:1 && TAG=turn_ CAVTURN=1 python run.py two_001_0 8:2/3:1
e	mkdir -p out && TAG=turn_ CAVTURN=1 python run.py ellipsoid_001_1 7:2/3:1 && TAG=turn_ CAVTURN=1 python run.py mixed_001_0 8:1.4/3:1 && TAG=turn_ CAVTURN=1 python run.py ellipsoid_003_0 7:2/3:1
g	mkdir -p out && TAG=turn_ CAVTURN=1 python run.py plate_001_0 7:1.4/3:1 && TAG=turn_ CAVTURN=1 python run.py capsule_01_1 8:2/3:1 && python run.py tube,rc=.9 5:2/3:1 7:3/5:1 7:2/3:1
