a_rod0	python scase.py a_rod0 case=rod0 h=1 H=0.5 dt=0.02,case=rod0 h=0.5 H=0.25 dt=0.04,case=rod0 h=0.5 H=0.25 dt=0.02,case=rod0 h=0.5 H=0.25 dt=0.01
q_rod0	python scase.py q_rod0 case=rod0 h=.25 H=.125 dt=.02
r_rod0	python sref.py cases.json r2_rod0.json rod0 0.15 0.12 0.02 && python sref.py cases.json r3_rod0.json rod0 0.1 0.06 0.01
a_rod1	python scase.py a_rod1 case=rod1 h=1 H=0.5 dt=0.02,case=rod1 h=0.5 H=0.25 dt=0.04,case=rod1 h=0.5 H=0.25 dt=0.02,case=rod1 h=0.5 H=0.25 dt=0.01
q_rod1	python scase.py q_rod1 case=rod1 h=.25 H=.125 dt=.02
r_rod1	python sref.py cases.json r2_rod1.json rod1 0.15 0.12 0.02 && python sref.py cases.json r3_rod1.json rod1 0.1 0.06 0.01
a_rod2	python scase.py a_rod2 case=rod2 h=1 H=0.5 dt=0.02,case=rod2 h=0.5 H=0.25 dt=0.04,case=rod2 h=0.5 H=0.25 dt=0.02,case=rod2 h=0.5 H=0.25 dt=0.01
q_rod2	python scase.py q_rod2 case=rod2 h=.25 H=.125 dt=.02
r_rod2	python sref.py cases.json r2_rod2.json rod2 0.15 0.12 0.02 && python sref.py cases.json r3_rod2.json rod2 0.1 0.06 0.01
a_L0	python scase.py a_L0 case=L0 h=1 H=0.5 dt=0.02,case=L0 h=0.5 H=0.25 dt=0.04,case=L0 h=0.5 H=0.25 dt=0.02,case=L0 h=0.5 H=0.25 dt=0.01
q_L0	python scase.py q_L0 case=L0 h=.25 H=.125 dt=.02
r_L0	python sref.py cases.json r2_L0.json L0 0.15 0.12 0.02 && python sref.py cases.json r3_L0.json L0 0.1 0.06 0.01
a_L1	python scase.py a_L1 case=L1 h=1 H=0.5 dt=0.02,case=L1 h=0.5 H=0.25 dt=0.04,case=L1 h=0.5 H=0.25 dt=0.02,case=L1 h=0.5 H=0.25 dt=0.01
q_L1	python scase.py q_L1 case=L1 h=.25 H=.125 dt=.02
r_L1	python sref.py cases.json r2_L1.json L1 0.15 0.12 0.02 && python sref.py cases.json r3_L1.json L1 0.1 0.06 0.01
a_L2	python scase.py a_L2 case=L2 h=1 H=0.5 dt=0.02,case=L2 h=0.5 H=0.25 dt=0.04,case=L2 h=0.5 H=0.25 dt=0.02,case=L2 h=0.5 H=0.25 dt=0.01
q_L2	python scase.py q_L2 case=L2 h=.25 H=.125 dt=.02
r_L2	python sref.py cases.json r2_L2.json L2 0.15 0.12 0.02 && python sref.py cases.json r3_L2.json L2 0.1 0.06 0.01
a_cross0	python scase.py a_cross0 case=cross0 h=1 H=0.5 dt=0.02,case=cross0 h=0.5 H=0.25 dt=0.04,case=cross0 h=0.5 H=0.25 dt=0.02,case=cross0 h=0.5 H=0.25 dt=0.01
q_cross0	python scase.py q_cross0 case=cross0 h=.25 H=.125 dt=.02
r_cross0	python sref.py cases.json r2_cross0.json cross0 0.15 0.12 0.02 && python sref.py cases.json r3_cross0.json cross0 0.1 0.06 0.01
a_cross1	python scase.py a_cross1 case=cross1 h=1 H=0.5 dt=0.02,case=cross1 h=0.5 H=0.25 dt=0.04,case=cross1 h=0.5 H=0.25 dt=0.02,case=cross1 h=0.5 H=0.25 dt=0.01
q_cross1	python scase.py q_cross1 case=cross1 h=.25 H=.125 dt=.02
r_cross1	python sref.py cases.json r2_cross1.json cross1 0.15 0.12 0.02 && python sref.py cases.json r3_cross1.json cross1 0.1 0.06 0.01
a_cross2	python scase.py a_cross2 case=cross2 h=1 H=0.5 dt=0.02,case=cross2 h=0.5 H=0.25 dt=0.04,case=cross2 h=0.5 H=0.25 dt=0.02,case=cross2 h=0.5 H=0.25 dt=0.01
q_cross2	python scase.py q_cross2 case=cross2 h=.25 H=.125 dt=.02
r_cross2	python sref.py cases.json r2_cross2.json cross2 0.15 0.12 0.02 && python sref.py cases.json r3_cross2.json cross2 0.1 0.06 0.01
a_near0	python scase.py a_near0 case=near0 h=1 H=0.5 dt=0.02,case=near0 h=0.5 H=0.25 dt=0.04,case=near0 h=0.5 H=0.25 dt=0.02,case=near0 h=0.5 H=0.25 dt=0.01,case=near0 h=0.5 H=0.25 dt=0.005
q_near0	python scase.py q_near0 case=near0 h=.25 H=.125 dt=.02
r_near0	python sref.py cases.json r2_near0.json near0 0.1 0.06 0.01 && python sref.py cases.json r3_near0.json near0 0.07 0.06 0.005
a_near1	python scase.py a_near1 case=near1 h=1 H=0.5 dt=0.02,case=near1 h=0.5 H=0.25 dt=0.04,case=near1 h=0.5 H=0.25 dt=0.02,case=near1 h=0.5 H=0.25 dt=0.01,case=near1 h=0.5 H=0.25 dt=0.005
q_near1	python scase.py q_near1 case=near1 h=.25 H=.125 dt=.02
r_near1	python sref.py cases.json r2_near1.json near1 0.1 0.06 0.01 && python sref.py cases.json r3_near1.json near1 0.07 0.06 0.005
a_near2	python scase.py a_near2 case=near2 h=1 H=0.5 dt=0.02,case=near2 h=0.5 H=0.25 dt=0.04,case=near2 h=0.5 H=0.25 dt=0.02,case=near2 h=0.5 H=0.25 dt=0.01,case=near2 h=0.5 H=0.25 dt=0.005
q_near2	python scase.py q_near2 case=near2 h=.25 H=.125 dt=.02
r_near2	python sref.py cases.json r2_near2.json near2 0.1 0.06 0.01 && python sref.py cases.json r3_near2.json near2 0.07 0.06 0.005
a_blob0	python scase.py a_blob0 case=blob0 h=1 H=0.5 dt=0.02,case=blob0 h=0.5 H=0.25 dt=0.04,case=blob0 h=0.5 H=0.25 dt=0.02,case=blob0 h=0.5 H=0.25 dt=0.01,case=blob0 h=0.5 H=0.25 dt=0.005
q_blob0	python scase.py q_blob0 case=blob0 h=.25 H=.125 dt=.02
r_blob0	python sref.py cases.json r2_blob0.json blob0 0.1 0.06 0.01 && python sref.py cases.json r3_blob0.json blob0 0.07 0.06 0.005
a_blob1	python scase.py a_blob1 case=blob1 h=1 H=0.5 dt=0.02,case=blob1 h=0.5 H=0.25 dt=0.04,case=blob1 h=0.5 H=0.25 dt=0.02,case=blob1 h=0.5 H=0.25 dt=0.01,case=blob1 h=0.5 H=0.25 dt=0.005
q_blob1	python scase.py q_blob1 case=blob1 h=.25 H=.125 dt=.02
r_blob1	python sref.py cases.json r2_blob1.json blob1 0.1 0.06 0.01 && python sref.py cases.json r3_blob1.json blob1 0.07 0.06 0.005
a_blob2	python scase.py a_blob2 case=blob2 h=1 H=0.5 dt=0.02,case=blob2 h=0.5 H=0.25 dt=0.04,case=blob2 h=0.5 H=0.25 dt=0.02,case=blob2 h=0.5 H=0.25 dt=0.01,case=blob2 h=0.5 H=0.25 dt=0.005
q_blob2	python scase.py q_blob2 case=blob2 h=.25 H=.125 dt=.02
r_blob2	python sref.py cases.json r2_blob2.json blob2 0.1 0.06 0.01 && python sref.py cases.json r3_blob2.json blob2 0.07 0.06 0.005
a_blob3	python scase.py a_blob3 case=blob3 h=1 H=0.5 dt=0.02,case=blob3 h=0.5 H=0.25 dt=0.04,case=blob3 h=0.5 H=0.25 dt=0.02,case=blob3 h=0.5 H=0.25 dt=0.01,case=blob3 h=0.5 H=0.25 dt=0.005
q_blob3	python scase.py q_blob3 case=blob3 h=.25 H=.125 dt=.02
r_blob3	python sref.py cases.json r2_blob3.json blob3 0.1 0.06 0.01 && python sref.py cases.json r3_blob3.json blob3 0.07 0.06 0.005
a_blob4	python scase.py a_blob4 case=blob4 h=1 H=0.5 dt=0.02,case=blob4 h=0.5 H=0.25 dt=0.04,case=blob4 h=0.5 H=0.25 dt=0.02,case=blob4 h=0.5 H=0.25 dt=0.01,case=blob4 h=0.5 H=0.25 dt=0.005
q_blob4	python scase.py q_blob4 case=blob4 h=.25 H=.125 dt=.02
r_blob4	python sref.py cases.json r2_blob4.json blob4 0.1 0.06 0.01 && python sref.py cases.json r3_blob4.json blob4 0.07 0.06 0.005
a_blob5	python scase.py a_blob5 case=blob5 h=1 H=0.5 dt=0.02,case=blob5 h=0.5 H=0.25 dt=0.04,case=blob5 h=0.5 H=0.25 dt=0.02,case=blob5 h=0.5 H=0.25 dt=0.01,case=blob5 h=0.5 H=0.25 dt=0.005
q_blob5	python scase.py q_blob5 case=blob5 h=.25 H=.125 dt=.02
r_blob5	python sref.py cases.json r2_blob5.json blob5 0.1 0.06 0.01 && python sref.py cases.json r3_blob5.json blob5 0.07 0.06 0.005
