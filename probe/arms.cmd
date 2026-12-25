m1v1a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 1 out/m1_1_$n.json 1 2 none 1 $n fixed,one,snap,fade,fadeK,smoothK; done
m1v1b	mkdir -p out && python -B motion2d.py 1 out/m1_1_320.json 1 2 none 1 320 fixed,snap,fade,fadeK,smoothK
m1v001a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 1 out/m1_001_$n.json 1 2 none 0.01 $n fixed,one,snap,fade,fadeK,smoothK; done
m1v001b	mkdir -p out && python -B motion2d.py 1 out/m1_001_320.json 1 2 none 0.01 320 fixed,snap,fade,fadeK,smoothK
m2v1a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 2 out/m2_1_$n.json 1 2 none 1 $n fixed,one,snap,fade,fadeK,smoothK; done
m2v1b	mkdir -p out && python -B motion2d.py 2 out/m2_1_320.json 1 2 none 1 320 fixed,snap,fade,fadeK,smoothK
m2v001a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 2 out/m2_001_$n.json 1 2 none 0.01 $n fixed,one,snap,fade,fadeK,smoothK; done
m2v001b	mkdir -p out && python -B motion2d.py 2 out/m2_001_320.json 1 2 none 0.01 320 fixed,snap,fade,fadeK,smoothK
