y0	mkdir -p out && python spec2.py out/y0.json chainE,chainX,chainV/flat:4:1e-4:p1 chainE,chainX,chainV/box:4:1e-4:p1 chainE,chainX,chainV/cap:4:1e-4:p1:R300 chainE,chainX,chainV/film:4:1e-4:p1:m1
y1	mkdir -p out && python spec2.py out/y1.json chainE,chainX,chainV/flat:4:1e-4:L1:p0 chainE,chainX,chainV/flat:4:1e-6:L1:p1 chainE,chainX,chainV/flat:4:1e-2:L1:p1
y2	mkdir -p out && python spec2.py out/y2.json chainE,chainX,chainV/flat:4:1e-4:L2:p1
y2e	mkdir -p out && python spec2.py out/y2e.json chainE,chainX,chainV/flat:4:1e-6:L2:p1
yr	mkdir -p out && python spec2.py out/yr.json chainE,chainX,chainV/flat:4:1e-4:L1:p1:r1.5,1.5
y6	mkdir -p out && python spec2.py out/y6.json chainX,chainV/flat:6:1e-4:L1:p1
y3	mkdir -p out && python spec2.py out/y3.json chainX,chainV/flat:4:1e-4:L3:p1
yb	mkdir -p out && python spec2.py out/yb.json chainX,chainV/box:4:1e-4:L1:p1
yc	mkdir -p out && python spec2.py out/yc.json chainX,chainV/cap:4:1e-4:p1:L1:R300 chainX,chainV/film:4:1e-4:p1:m1:L1
yn	mkdir -p out && python spec2.py out/yn.json plain,chainV/rand:4:1:L1 plain,chainV/rand:4:2:L1 plain,chainV/rand:4:4:L1 plain,chainV/ball:4:1:L1
zg	mkdir -p out && python lay.py out/zg.json plain,chainE,chainX,chainV=flat:4:.5:L1:p1 plain,chainE,chainX,chainV=flat:4:1e-2:L1:p1 plain,chainE,chainX,chainV=flat:4:1e-4:L1:p1 plain,chainE,chainX,chainV=flat:4:1e-6:L1:p1 plain,chainE,chainX,chainV=flat:4:.5:L2:p1 plain,chainE,chainX,chainV=flat:4:1e-4:L2:p1 plain,chainE,chainX,chainV=flat:4:1e-6:L2:p1
zr5	mkdir -p out && python lay.py out/zr5.json chainE,chainX,chainV=R/flat:.1:.5:A
zr4	mkdir -p out && python lay.py out/zr4.json chainE,chainX,chainV=R/flat:.1:1e-4:A
zr6	mkdir -p out && python lay.py out/zr6.json chainE,chainX,chainV=R/flat:.1:1e-6:A
