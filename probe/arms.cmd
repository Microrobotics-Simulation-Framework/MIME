r10spd-f-a	for s in disc-glide box-glide ; do python fast.py out_${s}_F.json $s FLAGSHIP .05 20 old,quiet,quiet+share,quiet+share+d6,quiet+share+d4 ; done
r10spd-f-b	python fast.py out_faces_F.json faces FLAGSHIP .05 13 old,quiet,quiet+share,quiet+share+d6,quiet+share+d4
r10spd-f-c	python fast.py out_three_F.json three FLAGSHIP .05 23 old,quiet+share,quiet+share+d6,quiet+share+d4
r10spd-f-d	python fast.py out_pair_F.json pair FLAGSHIP .05 18 old,quiet,quiet+share,quiet+share+d6,quiet+share+d4 ; python fast.py out_strand_F.json strand FLAGSHIP .05 22 old,quiet,quiet+share,quiet+share+d6,quiet+share+d4
r10spd-f-e	for s in box-glide faces pair ; do python fast.py out_${s}_H.json $s HARD .05 12 old,quiet+share+d6,quiet+share+d4 ; done
