r11lie-9-s64p2	mkdir -p out ; python lie.py out/full_H_S64_p2.json S1 HARD K=0 at=1.6 S.n=64 "lies=0:0;0:.5;1:.5;0:.25;1:1"
r11lie-9-s64p3	mkdir -p out ; python lie.py out/full_H_S64_p3.json S1 HARD K=0 at=1.6 S.n=64 passes=3 "lies=0:0;0:.5;1:.5;0:.25;1:1"
r11lie-9-lawp2	mkdir -p out ; python lie.py out/full_H_law_p2.json S1 HARD K=0 at=1.6 law=1 cd=.01 cl=.25 "lies=0:0;0:.5;1:.5;0:.25;1:1"
r11lie-9-lawp3	mkdir -p out ; python lie.py out/full_H_law_p3.json S1 HARD K=0 at=1.6 law=1 cd=.01 cl=.25 passes=3 "lies=0:0;0:.5;1:.5;0:.25;1:1"
