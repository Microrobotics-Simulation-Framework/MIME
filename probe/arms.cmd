r10spd-b2-a	for s in disc-glide box-glide faces ; do python prof.py out_${s}_4.json $s FLAGSHIP .05 4 ; NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 python prof.py out_${s}_1.json $s FLAGSHIP .05 3 ; done
r10spd-b2-b	python prof.py out_three_4.json three FLAGSHIP .05 23 ; NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 python prof.py out_three_1.json three FLAGSHIP .05 3
r10spd-b2-c	python prof.py out_meet_4.json meet FLAGSHIP .05 20
r10spd-b2-d	python prof.py out_soft_4.json glide_soft_G1000_FLAGSHIP FLAGSHIP .05 5 ; NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 python prof.py out_soft_1.json glide_soft_G1000_FLAGSHIP FLAGSHIP .05 2
