w1	mkdir -p out && python spec2.py out/w1.json chainB,chainwB,chainvB,chainv/flat:4:1e-4:L1:p0 chainB,chainwB,chainvB,chainv/flat:4:1e-6:L1:p1
w0	mkdir -p out && python spec2.py out/w0.json chain,chainv/flat:4:1e-4:p1 chain,chainv/box:4:1e-4:p1
w2	mkdir -p out && python spec2.py out/w2.json chainB,chainwB,chainvB,chainv/flat:4:1e-4:L2:p1
w2e	mkdir -p out && python spec2.py out/w2e.json chainB,chainwB,chainvB,chainv/flat:4:1e-6:L2:p1
wr	mkdir -p out && python spec2.py out/wr.json chainB,chainwB,chainvB,chainv/flat:4:1e-4:L1:p1:r1.5,1.5
w6	mkdir -p out && python spec2.py out/w6.json chainwB,chainvB/flat:6:1e-4:L1:p1
wb	mkdir -p out && python spec2.py out/wb.json chainwB,chainvB/box:4:1e-4:L1:p0
sf4	mkdir -p out && python lay.py out/sf4.json plain,chain,tubeS=flat:4:.5:p1 plain,chain,tubeS=flat:4:1e-1:p1 plain,chain,tubeS=flat:4:1e-2:p1 plain,chain,tubeS=flat:4:1e-4:p1 plain,chain,tubeS=flat:4:1e-6:p1
sb4	mkdir -p out && python lay.py out/sb4.json plain,chain,tubeS=box:4:.5:p1 plain,chain,tubeS=box:4:1e-1:p1 plain,chain,tubeS=box:4:1e-2:p1 plain,chain,tubeS=box:4:1e-4:p1 plain,chain,tubeS=box:4:1e-6:p1
sfi	mkdir -p out && python lay.py out/sfi.json plain,chain,tubeS=film:4:.5:p1:m1 plain,chain,tubeS=film:4:1e-1:p1:m1 plain,chain,tubeS=film:4:1e-2:p1:m1 plain,chain,tubeS=film:4:1e-4:p1:m1 plain,chain,tubeS=film:4:1e-6:p1:m1
sca	mkdir -p out && python lay.py out/sca.json plain,chain,tubeS=cap:4:.5:p1:R300 plain,chain,tubeS=cap:4:1e-1:p1:R300 plain,chain,tubeS=cap:4:1e-2:p1:R300 plain,chain,tubeS=cap:4:1e-4:p1:R300 plain,chain,tubeS=cap:4:1e-6:p1:R300
sg	mkdir -p out && python lay.py out/sg.json plain,chainB,chainvB,tubeS=flat:4:.5:L1:p1 plain,chainB,chainvB,tubeS=flat:4:1e-2:L1:p1 plain,chainB,chainvB,tubeS=flat:4:1e-4:L1:p1 plain,chainB,chainvB,tubeS=flat:4:1e-6:L1:p1
sg2	mkdir -p out && python lay.py out/sg2.json plain,chainvB,tubeS=flat:4:.5:L2:p1 plain,chainvB,tubeS=flat:4:1e-4:L2:p1
