f4	mkdir -p out && python spec2.py out/f4.json plain,chain,run,pair,tube/flat:4:1e-2:p1 plain,chain,run,pair,tube/flat:4:1e-4:p1 plain,chain,run,pair,tube/flat:4:1e-9:p1 plain,chain,run,pair,tube/flat:4:-.3:p1
f6	mkdir -p out && python spec2.py out/f6.json plain,chain,run,pair,tube/flat:6:1e-4:p1 plain,chain/flat:6:1e-4:p0 plain,chain/flat:6:1e-7:p1
b4p0	mkdir -p out && python spec2.py out/b4p0.json plain,chain,run,pair,tube/box:4:1e-4:p0
b4p1	mkdir -p out && python spec2.py out/b4p1.json plain,chain,run,pair,tube/box:4:1e-4:p1
g4p0	mkdir -p out && python spec2.py out/g4p0.json plain,chain,run,strip,pairS,tubeS/flat:4:1e-4:L1:p0
g4p1	mkdir -p out && python spec2.py out/g4p1.json plain,chain,run,strip,pairS,tubeS/flat:4:1e-4:L1:p1
g4n	mkdir -p out && python spec2.py out/g4n.json plain,chain,run,strip,pairS,tubeS/flat:4:-.3:L1:p1
g6	mkdir -p out && python spec2.py out/g6.json plain,chain,run,strip,pairS,tubeS/flat:6:1e-4:L1:p1
g4o	mkdir -p out && python spec2.py out/g4o.json plain,chain,run,strip,pairS,tubeS/flat:4:1e-3:L1:p1:r1.5,1.5
c4R1e4	mkdir -p out && python spec2.py out/c4R1e4.json plain,chain,run,pair,tube/cap:4:1e-4:p1:R1e4
c4R300	mkdir -p out && python spec2.py out/c4R300.json plain,chain,run,pair,tube/cap:4:1e-4:p1:R300
c4R30	mkdir -p out && python spec2.py out/c4R30.json plain,chain,run,pair,tube/cap:4:1e-4:p1:R30
fi	mkdir -p out && python spec2.py out/fi.json plain,chain,run,pair,tube/film:4:1e-4:p1:m1 plain,chain,run,pair,tube/film:4:1e-4:p0:m2
rn	mkdir -p out && python spec2.py out/rn.json plain,chain,pair/rand:4:1 plain,chain,pair/rand:4:2 plain,chain,pair/rand:4:3 plain,chain,pair/rand:4:4
bl	mkdir -p out && python spec2.py out/bl.json plain,chain,pair/ball:4:1 plain,chain,pair/ball:4:2 plain,chain,pair/ball:4:3
