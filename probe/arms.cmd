r11lie-3-a	mkdir -p out ; python lie.py out/k6_H_g0p2.json S1 HARD guess=0
r11lie-3-b	mkdir -p out ; python lie.py out/k6_H_g0p5.json S1 HARD guess=0 passes=5
r11lie-3-c	mkdir -p out ; python lie.py out/k6_H_lawp5.json S1 HARD law=1 cd=.01 cl=.25 passes=5
r11lie-3-d	mkdir -p out ; python lie.py out/k6_H_S64p5.json S1 HARD S.n=64 passes=5
r11lie-3-e	mkdir -p out ; python lie.py out/k6_F_p3.json S1 FLAGSHIP passes=3
r11lie-3-f	mkdir -p out ; python lie.py out/k6_F_p5.json S1 FLAGSHIP passes=5
r11lie-3-g	mkdir -p out ; python lie.py out/full_H_p2.json S1 HARD K=0 at=1.6 "lies=0:0;0:.5;1:.5;0:.25;1:1"
r11lie-3-h	mkdir -p out ; python lie.py out/full_H_p3.json S1 HARD K=0 at=1.6 passes=3 "lies=0:0;0:.5;1:.5;0:.25;1:1"
r11lie-3-i	mkdir -p out ; python lie.py out/full_H_p5.json S1 HARD K=0 at=1.6 passes=5 "lies=0:0;0:.5;1:.5;0:.25;1:1"
