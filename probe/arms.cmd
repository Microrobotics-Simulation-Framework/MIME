m1v0001a	mkdir -p out && for n in 20 40 80 160; do python -B motion2d.py 1 out/m1_0001_$n.json 1 2 none 0.001 $n fixed,snap,fade,fadeK,smoothK; done
m1v0001b	mkdir -p out && python -B motion2d.py 1 out/m1_0001_320.json 1 2 none 0.001 320 fixed,snap,fade,fadeK,smoothK
