r5	mkdir -p out && python lay.py out/r5.json plain,chain,chainB,chainwB=R/flat:.1:.5:A
r1	mkdir -p out && python lay.py out/r1.json plain,chain,chainB,chainwB=R/flat:.1:1e-1:A
r2	mkdir -p out && python lay.py out/r2.json plain,chain,chainB,chainwB=R/flat:.1:1e-2:A
r4	mkdir -p out && python lay.py out/r4.json plain,chain,chainB,chainwB=R/flat:.1:1e-4:A
r6	mkdir -p out && python lay.py out/r6.json plain,chain,chainB,chainwB=R/flat:.1:1e-6:A
r4m	mkdir -p out && python lay.py out/r4m.json plain,chain,chainB,chainwB=R/flat:.1:-1e-4:A
n8	mkdir -p out && python lay.py out/n8.json plain,chain,big=flat:8:.5:p1 plain,chain,big=flat:8:1e-4:p1
n8b	mkdir -p out && python lay.py out/n8b.json plain,chain,big=flat:8:1e-6:p1
n12	mkdir -p out && python lay.py out/n12.json plain,chain=flat:12:1e-4:p1
n12r	mkdir -p out && python lay.py out/n12r.json plain,chain=flat:12:.5:p1
n16	mkdir -p out && python lay.py out/n16.json plain,chain=flat:16:1e-4:p1
p1	mkdir -p out && python lay.py out/p1.json plain,chain,chainB=rand:4:1 plain,chain,chainB=rand:4:2 plain,chain,chainB=rand:4:3 plain,chain,chainB=rand:4:4 plain,chain,chainB=rand:4:5 plain,chain,chainB=rand:4:6 plain,chain,chainB=rand:4:7 plain,chain,chainB=rand:4:8 plain,chain,chainB=rand:4:9 plain,chain,chainB=rand:4:10
p2	mkdir -p out && python lay.py out/p2.json plain,chain,chainB=rand:4:11 plain,chain,chainB=rand:4:12 plain,chain,chainB=rand:4:13 plain,chain,chainB=rand:4:14 plain,chain,chainB=rand:4:15 plain,chain,chainB=rand:4:16 plain,chain,chainB=rand:4:17 plain,chain,chainB=rand:4:18 plain,chain,chainB=rand:4:19 plain,chain,chainB=rand:4:20
p3	mkdir -p out && python lay.py out/p3.json plain,chainB=ball:4:1:L1 plain,chainB=ball:4:2:L1 plain,chainB=ball:4:3:L1 plain,chainB=ball:4:4:L1
m	mkdir -p out && python lay.py out/m.json plain,chain=flat:4:.5:p1:M1e1 plain,chain=flat:4:.5:p1:M1e3 plain,chain=flat:4:.5:p1:M1e5 plain,chain=flat:4:1e-4:p1:M1e1 plain,chain=flat:4:1e-4:p1:M1e3 plain,chain=flat:4:1e-4:p1:M1e5
e9	mkdir -p out && python lay.py out/e9.json plain,chain,tubeS=flat:4:1e-7:p1 plain,chain,tubeS=flat:4:1e-9:p1 plain,chain,tubeS=film:4:1e-7:p1:m2 plain,chain,tubeS=film:4:1e-9:p1:m2 plain,chain,tubeS=box:4:1e-7:p0 plain,chain,tubeS=box:4:1e-9:p0
f2	mkdir -p out && python lay.py out/f2.json plain,chain,tubeS=film:4:.5:p1:m2 plain,chain,tubeS=film:4:1e-2:p1:m2 plain,chain,tubeS=film:4:1e-4:p1:m2 plain,chain,tubeS=film:4:1e-6:p1:m2
