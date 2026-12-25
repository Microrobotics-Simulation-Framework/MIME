r_rod2	python sref.py cases.json r2_rod2.json rod2 0.15 0.12 0.02 && python sref.py cases.json r3_rod2.json rod2 0.1 0.06 0.01
r_L2	python sref.py cases.json r2_L2.json L2 0.15 0.12 0.02 && python sref.py cases.json r3_L2.json L2 0.1 0.06 0.01
r_cross2	python sref.py cases.json r2_cross2.json cross2 0.15 0.12 0.02 && python sref.py cases.json r3_cross2.json cross2 0.1 0.06 0.01
r_near2	python sref.py cases.json r2_near2.json near2 0.1 0.06 0.01 && python sref.py cases.json r3_near2.json near2 0.07 0.06 0.005
r_blob2	python sref.py cases.json r2_blob2.json blob2 0.1 0.06 0.01 && python sref.py cases.json r3_blob2.json blob2 0.07 0.06 0.005
r_near0_f	python sref.py cases.json r4_near0.json near0 .045 .04 .0025
r_near1_f	python sref.py cases.json r4_near1.json near1 .045 .04 .0025
pr_2	python sref.py plate.json pr0_2.json plate2 .1 .1 .02 && python sref.py plate.json pr1_2.json plate2 .05 .05 .01
