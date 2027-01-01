r10spd-s-a	for a in "FLAGSHIP 1" "REST 1" "HARD 1" "FLAGSHIP .5" ; do set -- $a ; python lab3.py out_box_$1_$2.json box-glide $1 $2 ; done
r10spd-s-b	for a in "FLAGSHIP 1" "FLAGSHIP .5" ; do set -- $a ; python lab3.py out_faces_$1_$2.json faces $1 $2 ; done
r10spd-s-c	for g in .1 .005 .001 ; do python lab3.py out_faces_gap$g.json faces FLAGSHIP 1 $g ; done ; for p in REST HARD ; do python lab3.py out_faces_${p}_1.json faces $p 1 ; done
r10spd-s-d	for s in strand pair ; do for l in 1 .5 ; do python lab3.py out_${s}_FLAGSHIP_$l.json $s FLAGSHIP $l ; done ; done
r10spd-s-e	for g in .08 .008 .00008 ; do python lab3.py out_pair_gap$g.json pair FLAGSHIP 1 $g ; done ; for p in REST HARD ; do python lab3.py out_pair_${p}_1.json pair $p 1 ; done
r10spd-s-f	for g in .2 .02 .002 ; do python lab3.py out_floor_gap$g.json box-glide FLAGSHIP 1 $g ; done ; for l in 1 .5 ; do python lab3.py out_three_FLAGSHIP_$l.json three FLAGSHIP $l ; done
