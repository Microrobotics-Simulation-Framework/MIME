g0	mkdir -p out && python gates.py out/g0.json b=p0_0.1 b=g4 b=p1_0.01 b=b:0:3 a=p3_0.1 a=xe_z a=p14_0.01
g1	mkdir -p out && python gates.py out/g1.json b=p3_0.1 b=xe_z b=p14_0.01 b=c:1:4 a=p9_0.1 a=xe_m9 a=n8
g2	mkdir -p out && python gates.py out/g2.json b=p9_0.1 b=xe_m9 b=n8 b=c:6:7 a=q1 a=xe_m6 a=n21
g3	mkdir -p out && python gates.py out/g3.json b=q1 b=xe_m6 b=n21 b=d1:5:3 a=q3 a=xe_p9 a=n11
g4	mkdir -p out && python gates.py out/g4.json b=q3 b=xe_p9 b=n9 b=d1:5:7 a=q5 a=xa_z a=n17
g5	mkdir -p out && python gates.py out/g5.json b=q5 b=xa_z b=n11 b=d2:5:4 a=g1 a=p7_0.03
g6	mkdir -p out && python gates.py out/g6.json b=g1 b=p7_0.03 b=n17 b=d2:5:7 a=g2 a=p6_0.03
g7	mkdir -p out && python gates.py out/g7.json b=g2 b=p6_0.03 b=n19 a=p0_0.1 a=g4 a=p1_0.01
