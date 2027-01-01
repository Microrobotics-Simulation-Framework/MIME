r10spd-g-a	for a in "box-glide FLAGSHIP 1" "box-glide HARD 1" "faces FLAGSHIP 1" "faces HARD 1" ; do set -- $a ; python stage1.py out_$1_$2_$3.json $1 $2 $3 11 ; done
r10spd-g-b	for a in "pair FLAGSHIP 1" "pair HARD 1" "pair FLAGSHIP .5" "box-glide FLAGSHIP .5" ; do set -- $a ; python stage1.py out_$1_$2_$3.json $1 $2 $3 11 ; done
r10spd-g-c	python stage1.py out_faces_FLAGSHIP_.5.json faces FLAGSHIP .5 11 ; python stage1.py out_three_FLAGSHIP_1.json three FLAGSHIP 1 16
