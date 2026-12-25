m4v1a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 4 out/m4_1_$n.json 1 2 none 1 $n fixed,one,snap,fade,fadeK,smoothK; done
m4v1b	mkdir -p out && python -B motion2d.py 4 out/m4_1_320.json 1 2 none 1 320 fixed,snap,fade,fadeK,smoothK
m4v001a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 4 out/m4_001_$n.json 1 2 none 0.01 $n fixed,one,snap,fade,fadeK,smoothK; done
m4v001b	mkdir -p out && python -B motion2d.py 4 out/m4_001_320.json 1 2 none 0.01 320 fixed,snap,fade,fadeK,smoothK
