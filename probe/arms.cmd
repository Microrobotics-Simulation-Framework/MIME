k00	mkdir -p out && python arm.py out -z x:n8 x:n17 x:n19
k01	mkdir -p out && python arm.py out -z x:n21 x:p7_0.03 x:xa_z
k02	mkdir -p out && python arm.py out -z x:xe_m9 x:xe_m6 x:xa_p3
k03	mkdir -p out && python arm.py out -z x:p12_0.03 x:p14_0.01 x:xe_m3
k04	mkdir -p out && python arm.py out -z x:xe_z x:xe_p9 x:xe_p6
k05	mkdir -p out && python arm.py out -z x:xe_p3 m:b:0:3 m:b:12:3
k06	mkdir -p out && python arm.py out -z m:d1:5:3 m:d2:5:4 m:d1:5:5
k07	mkdir -p out && python arm.py out -z m:c:1:4 s:d3s1:3 s:d5s1:3
k08	mkdir -p out && python arm.py out -z s:d5s3:3 s:d3s1:5 m:b:20:3
k09	mkdir -p out && python arm.py out -z m:b:3:3
kc6	mkdir -p out && python arm.py out -z m:c:6:7
kf6	mkdir -p out && python arm.py out -z m:f2:6:6
b0	mkdir -p out && python arm.py out -z b:vo:0:1e-3 b:vo:0:1e-6 b:vo:0:1e-9 b:vo:0:-1e-6
b1	mkdir -p out && python arm.py out -z b:vo:1:1e-10 b:vi:0:1e-3 b:vi:0:1e-6 b:vi:0:1e-9
b2	mkdir -p out && python arm.py out -z b:vi:0:-1e-6 b:vi:1:1e-10 b:ed:0:1e-3 b:ed:0:1e-6
b3	mkdir -p out && python arm.py out -z b:ed:0:1e-9 b:ed:0:-1e-6 b:ed:1:1e-10 b:po:0:1e-3
b4	mkdir -p out && python arm.py out -z b:po:0:1e-6 b:po:0:1e-9 b:po:0:-1e-6 b:po:1:1e-10
w4	mkdir -p out && python arm.py out -z w:4:1
w0a	mkdir -p out && python arm.py out -z w:0:0.5:0
w0b	mkdir -p out && python arm.py out -z w:0:0.5:1
