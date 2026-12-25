g4_0	mkdir -p out && python spec4.py out/g4_0.json h,ht4,ht8/flat:4:1e-2:p0:nz2:L1 h,ht4,ht8/flat:4:1e-2:p1:nz2:L1 h,ht4,ht8/flat:4:1e-2:p1:nz2:L1:r1.5,1.5
g6_0	mkdir -p out && python spec4.py out/g6_0.json h,ht8/flat:6:1e-2:p0:nz2:L1
g4_1	mkdir -p out && python spec4.py out/g4_1.json h,ht4,ht8/flat:4:1e-4:p0:nz2:L1 h,ht4,ht8/flat:4:1e-4:p1:nz2:L1 h,ht4,ht8/flat:4:1e-4:p1:nz2:L1:r1.5,1.5
g6_1	mkdir -p out && python spec4.py out/g6_1.json h,ht8/flat:6:1e-4:p1:nz2:L1
g4_2	mkdir -p out && python spec4.py out/g4_2.json h,ht4,ht8/flat:4:1e-5:p0:nz2:L1 h,ht4,ht8/flat:4:1e-5:p1:nz2:L1 h,ht4,ht8/flat:4:1e-5:p1:nz2:L1:r1.5,1.5
g6_2	mkdir -p out && python spec4.py out/g6_2.json h,ht8/flat:6:1e-5:p0:nz2:L1
g42	mkdir -p out && python spec4.py out/g42.json h,ht8/flat:4:1e-2:p1:nz2:L2 h,ht8/flat:4:1e-4:p1:nz2:L2
gc	mkdir -p out && python spec4.py out/gc.json h,ht8/cap:4:1e-4:p1:L1:R30 h,ht8/cap:4:1e-4:p1:L1:R1e4
gf	mkdir -p out && python spec4.py out/gf.json h,ht8/film:4:1e-4:p1:m1:L1
gr	mkdir -p out && python spec4.py out/gr.json h,ht8/rand:4:1:L1 h,ht8/rand:4:4:L1 h,ht8/ball:4:1:L1 h,ht8/ball:4:2:L1
n4p0	mkdir -p out && python run4.py out/n4p0.json plain,ht8/flat:4:.5:p0:nz2 plain,ht8/flat:4:1e-2:p0:nz2 plain,ht8/flat:4:1e-4:p0:nz2
n4p1	mkdir -p out && python run4.py out/n4p1.json plain,ht8/flat:4:.5:p1:nz2 plain,ht8/flat:4:1e-2:p1:nz2 plain,ht8/flat:4:1e-4:p1:nz2
n8p0	mkdir -p out && python run4.py out/n8p0.json plain,ht8/flat:8:.5:p0:nz2 plain,ht8/flat:8:1e-2:p0:nz2 plain,ht8/flat:8:1e-4:p0:nz2
n8p1	mkdir -p out && python run4.py out/n8p1.json plain,ht8/flat:8:.5:p1:nz2 plain,ht8/flat:8:1e-2:p1:nz2 plain,ht8/flat:8:1e-4:p1:nz2
n12p0	mkdir -p out && python run4.py out/n12p0.json plain,ht8/flat:12:.5:p0:nz2 plain,ht8/flat:12:1e-2:p0:nz2 plain,ht8/flat:12:1e-4:p0:nz2
n12p1	mkdir -p out && python run4.py out/n12p1.json plain,ht8/flat:12:.5:p1:nz2 plain,ht8/flat:12:1e-2:p1:nz2 plain,ht8/flat:12:1e-4:p1:nz2
n16p0	mkdir -p out && python run4.py out/n16p0.json plain,ht8/flat:16:.5:p0:nz2 plain,ht8/flat:16:1e-2:p0:nz2 plain,ht8/flat:16:1e-4:p0:nz2
n16p1	mkdir -p out && python run4.py out/n16p1.json plain,ht8/flat:16:.5:p1:nz2 plain,ht8/flat:16:1e-2:p1:nz2 plain,ht8/flat:16:1e-4:p1:nz2
n8L1	mkdir -p out && python run4.py out/n8L1.json plain,ht8/flat:8:.5:p0:nz2:L1 plain,ht8/flat:8:1e-2:p0:nz2:L1 plain,ht8/flat:8:1e-4:p0:nz2:L1
mv0	mkdir -p out && python run4.py out/mv0.json plain,ht2,ht8/film:5:0.3:p1 plain,ht2,ht8/film:5:0.274545:p1 plain,ht2,ht8/film:5:0.249091:p1 plain,ht2,ht8/film:5:0.223636:p1
mv1	mkdir -p out && python run4.py out/mv1.json plain,ht2,ht8/film:5:0.198182:p1 plain,ht2,ht8/film:5:0.172727:p1 plain,ht2,ht8/film:5:0.147273:p1 plain,ht2,ht8/film:5:0.121818:p1
mv2	mkdir -p out && python run4.py out/mv2.json plain,ht2,ht8/film:5:0.0963636:p1 plain,ht2,ht8/film:5:0.0709091:p1 plain,ht2,ht8/film:5:0.0454545:p1 plain,ht2,ht8/film:5:0.02:p1
mv3	mkdir -p out && python run4.py out/mv3.json plain,ht2,ht8/film:5:0.012:p1 plain,ht2,ht8/film:5:0.00460622:p1 plain,ht2,ht8/film:5:0.00176811:p1 plain,ht2,ht8/film:5:0.000678692:p1
mv4	mkdir -p out && python run4.py out/mv4.json plain,ht2,ht8/film:5:0.000260517:p1 plain,ht2,ht8/film:5:0.0001:p1 plain,ht2,ht8/film:5:-0.01:p1 plain,ht2,ht8/film:5:-0.038:p1
mv5	mkdir -p out && python run4.py out/mv5.json plain,ht2,ht8/film:5:-0.066:p1 plain,ht2,ht8/film:5:-0.094:p1 plain,ht2,ht8/film:5:-0.122:p1 plain,ht2,ht8/film:5:-0.15:p1
rr0	mkdir -p out && python run4.py out/rr0.json plain,ht4,ht8/rand:5:1 plain,ht4,ht8/rand:5:2 plain,ht4,ht8/rand:5:3 plain,ht4,ht8/rand:5:4 plain,ht4,ht8/rand:5:5 plain,ht4,ht8/rand:5:6 plain,ht4,ht8/rand:5:7
rr1	mkdir -p out && python run4.py out/rr1.json plain,ht4,ht8/rand:5:8 plain,ht4,ht8/rand:5:9 plain,ht4,ht8/rand:5:10 plain,ht4,ht8/rand:5:11 plain,ht4,ht8/rand:5:12 plain,ht4,ht8/rand:5:13 plain,ht4,ht8/rand:5:14
rr2	mkdir -p out && python run4.py out/rr2.json plain,ht4,ht8/rand:5:15 plain,ht4,ht8/rand:5:16 plain,ht4,ht8/rand:5:17 plain,ht4,ht8/rand:5:18 plain,ht4,ht8/rand:5:19 plain,ht4,ht8/rand:5:20
c0	mkdir -p out && python spec4.py out/c0.json hc4,hc8,hc16,hc30,hcn8,htn8/flat:4:1e-4:p1:nz2 hc4,hc8,hc16,hc30,hcn8,htn8/rand:5:1 hc4,hc8,hc16,hc30,hcn8,htn8/rand:5:6 hc4,hc8,hc16,hc30,hcn8,htn8/rand:5:18
c1	mkdir -p out && python spec4.py out/c1.json hc4,hc8,hc16,hc30,hcn8,htn8/film:6:1e-2:p0
c2	mkdir -p out && python spec4.py out/c2.json hc4,hc8,hc16,hc30,hcn8,htn8/flat:4:1e-3:p0:nz2:L1
c3	mkdir -p out && python spec4.py out/c3.json hc4,hc8,hc16,hc30,hcn8,htn8/flat:6:1e-4:p0:nz2 hc4,hc8,hc16,hc30,hcn8,htn8/flat:6:1e-1:p1:nz2
