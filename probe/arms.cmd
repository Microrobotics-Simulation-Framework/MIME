g1	mkdir -p out && python spec2.py out/g1.json plain,chain,chainB/flat:4:1e-2:L1:p0 plain,chain,chainB/flat:4:1e-2:L1:p1 plain,chain,chainB/flat:4:1e-7:L1:p0 plain,chain,chainB/flat:4:1e-7:L1:p1 plain,chain,chainB/flat:4:.5:L1:p0 plain,chain,chainB/flat:4:.5:L1:p1
g1r	mkdir -p out && python spec2.py out/g1r.json plain,chain,chainB/flat:4:1e-4:L1:p1:r1.5,1.5 plain,chain,chainB/flat:4:1e-4:L1:p0:r1.5,2.5 plain,chain,chainB/flat:4:-.3:L1:p1
g6a	mkdir -p out && python spec2.py out/g6a.json plain,chain,chainB/flat:6:1e-4:L1:p1
g6b	mkdir -p out && python spec2.py out/g6b.json plain,chain,chainB,tubeS/flat:6:1e-4:L1:p0
g2a	mkdir -p out && python spec2.py out/g2a.json plain,chain,chainB/flat:4:1e-4:L2:p1
g2b	mkdir -p out && python spec2.py out/g2b.json plain,chain,chainB/flat:4:1e-4:L2:p0
g2c	mkdir -p out && python spec2.py out/g2c.json plain,chain,chainB,tubeS/flat:4:1e-6:L2:p1
g3	mkdir -p out && python spec2.py out/g3.json plain,chain,chainB/flat:4:1e-4:L3:p1
n8a	mkdir -p out && python spec2.py out/n8a.json chain,chainB/flat:8:1e-4:p1
n8b	mkdir -p out && python spec2.py out/n8b.json chain,chainB/flat:8:1e-6:p0
b1	mkdir -p out && python spec2.py out/b1.json plain,chain,chainB/box:4:1e-4:L1:p0
b2	mkdir -p out && python spec2.py out/b2.json plain,chain,chainB/box:4:1e-4:L1:p1
c1R1e4	mkdir -p out && python spec2.py out/c1R1e4.json plain,chain,chainB,tubeS/cap:4:1e-4:p1:L1:R1e4
c1R300	mkdir -p out && python spec2.py out/c1R300.json plain,chain,chainB,tubeS/cap:4:1e-4:p1:L1:R300
c1R30	mkdir -p out && python spec2.py out/c1R30.json plain,chain,chainB,tubeS/cap:4:1e-4:p1:L1:R30
fi1	mkdir -p out && python spec2.py out/fi1.json plain,chain,chainB/film:4:1e-4:p1:m1:L1
fi2	mkdir -p out && python spec2.py out/fi2.json plain,chain,chainB/film:4:1e-4:p0:m2:L1
rn	mkdir -p out && python spec2.py out/rn.json plain,chainB/rand:4:1:L1 plain,chainB/rand:4:2:L1 plain,chainB/rand:4:3:L1 plain,chainB/rand:4:4:L1 plain,chainB/ball:4:1:L1 plain,chainB/ball:4:2:L1
