r00	mkdir -p out && python arm.py out free x:n8 b:vo:1:1e-10
r01	mkdir -p out && python arm.py out free x:n11 f:48
r02	mkdir -p out && python arm.py out free x:n17 b:vo:3:1e-9
r03	mkdir -p out && python arm.py out free x:n21 b:ed:2:1e-6
r04	mkdir -p out && python arm.py out free x:p7_0.03 a:0
r05	mkdir -p out && python arm.py out free x:xa_z a:1
r06	mkdir -p out && python arm.py out free x:xe_m9 a:2
r07	mkdir -p out && python arm.py out free m:c:1:4 a:3
r08	mkdir -p out && python arm.py out free m:d1:5:5 a:4
r09	mkdir -p out && python arm.py out free b:ed:0:1e-9 a:5
r10	mkdir -p out && python arm.py out free b:vi:0:1e-9 m:f1:6:5
r11	mkdir -p out && python arm.py out free b:vo:0:1e-9 m:f2:6:5
o00	mkdir -p out && python arm.py out out a:0 a:5 x:n21 b:vo:2:1e-6
o01	mkdir -p out && python arm.py out out a:3 x:n17 m:d1:5:5 m:f1:6:5
