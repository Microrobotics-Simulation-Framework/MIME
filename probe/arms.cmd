v8birth	python ev.py out/v8birth.json 8 birth 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16birth	python ev.py out/v16birth.json 16 birth 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8flat	python ev.py out/v8flat.json 8 flat 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16flat	python ev.py out/v16flat.json 16 flat 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8cut1	python ev.py out/v8cut1.json 8 cut1 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16cut1	python ev.py out/v16cut1.json 16 cut1 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8plate1	python ev.py out/v8plate1.json 8 plate1 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16plate1	python ev.py out/v16plate1.json 16 plate1 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8plate0	python ev.py out/v8plate0.json 8 plate0 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16plate0	python ev.py out/v16plate0.json 16 plate0 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8comb2	python ev.py out/v8comb2.json 8 comb2 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16comb2	python ev.py out/v16comb2.json 16 comb2 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8comb3	python ev.py out/v8comb3.json 8 comb3 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16comb3	python ev.py out/v16comb3.json 16 comb3 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8rods2	python ev.py out/v8rods2.json 8 rods2 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16rods2	python ev.py out/v16rods2.json 16 rods2 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8starn	python ev.py out/v8starn.json 8 starn 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16starn	python ev.py out/v16starn.json 16 starn 100:104 Ps,V .01 1e-3,1e-5,1e-6
v8tippt	python ev.py out/v8tippt.json 8 tippt 100:120 Ps,Ba,Pv,V .01 1e-3,1e-5,1e-6
v16tippt	python ev.py out/v16tippt.json 16 tippt 100:104 Ps,V .01 1e-3,1e-5,1e-6
wdisc20	python acc.py out/wdisc20.json disc 20:26 8,16,32 Ps,Ba,Pv,V
wdisc26	python acc.py out/wdisc26.json disc 26:32 8,16,32 Ps,Ba,Pv,V
well20	python acc.py out/well20.json ell 20:26 8,16,32 Ps,Ba,Pv,V
well26	python acc.py out/well26.json ell 26:32 8,16,32 Ps,Ba,Pv,V
wbox20	python acc.py out/wbox20.json box 20:26 8,16,32,64 Ps,Ba,Pv,V
wbox26	python acc.py out/wbox26.json box 26:32 8,16,32,64 Ps,Ba,Pv,V
wplate20	python acc.py out/wplate20.json plate 20:26 8,16,32,64 Ps,Ba,Pv,V
wplate26	python acc.py out/wplate26.json plate 26:32 8,16,32,64 Ps,Ba,Pv,V
c8layer0	python cyc.py out/c8layer0.json 8 layer .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 0 Ps,Ba,V star2,star3,poly2,poly3
c8layer1e-4	python cyc.py out/c8layer1e-4.json 8 layer .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 1e-4 Ps,Ba,V star2,star3,poly2,poly3
c8layer1e-2	python cyc.py out/c8layer1e-2.json 8 layer .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 1e-2 Ps,Ba,V star2,star3,poly2,poly3
c8layerodd0	python cyc.py out/c8layerodd0.json 8 layerodd .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 0 Ps,Ba,V star2,star3,poly2,poly3
c8layerodd1e-4	python cyc.py out/c8layerodd1e-4.json 8 layerodd .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 1e-4 Ps,Ba,V star2,star3,poly2,poly3
c8layerodd1e-2	python cyc.py out/c8layerodd1e-2.json 8 layerodd .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 1e-2 Ps,Ba,V star2,star3,poly2,poly3
c8throat	python cyc.py out/c8throat.json 8 throat .3,.1,.03,.01,1e-3,1e-4,1e-5,1e-6 0 Ps,V star2,star3,poly3
c8wedge	python cyc.py out/c8wedge.json 8 wedge .3,.1,.03,.01,1e-3,1e-4,1e-5,1e-6 0 Ps,V star2,star3,poly3
c8block	python cyc.py out/c8block.json 8 block .5,.1,.01,1e-3,1e-5,1e-7 0 Ps,V star2,star3,poly3
c8film	python cyc.py out/c8film.json 8 film 1,.3,.1,.03,.01,1e-3 0 Ps,V star2,star3,poly3
c8cut	python cyc.py out/c8cut.json 8 cut .5,.1,.01,1e-3,1e-5 0,1,2 Ps,V star2,star3,poly3
c8pose	python cyc.py out/c8pose.json 8 pose 1 0,1,2,3,4,5,6,7,8 Ps,V star2,star3,poly3
c16layer0	python cyc.py out/c16layer0.json 16 layer .5,.03,1e-3,1e-6,1e-9 0 Ps,V star2,star3,poly3
c16layer1e-4	python cyc.py out/c16layer1e-4.json 16 layer .5,.03,1e-3,1e-6,1e-9 1e-4 Ps,V star2,star3,poly3
c16layer1e-2	python cyc.py out/c16layer1e-2.json 16 layer .5,.03,1e-3,1e-6,1e-9 1e-2 Ps,V star2,star3,poly3
c16layerodd0	python cyc.py out/c16layerodd0.json 16 layerodd .5,.03,1e-3,1e-6,1e-9 0 Ps,V star2,star3,poly3
c16layerodd1e-4	python cyc.py out/c16layerodd1e-4.json 16 layerodd .5,.03,1e-3,1e-6,1e-9 1e-4 Ps,V star2,star3,poly3
c16layerodd1e-2	python cyc.py out/c16layerodd1e-2.json 16 layerodd .5,.03,1e-3,1e-6,1e-9 1e-2 Ps,V star2,star3,poly3
c16throat	python cyc.py out/c16throat.json 16 throat .3,.01,1e-4,1e-6 0 Ps,V star2,star3,poly3
c16wedge	python cyc.py out/c16wedge.json 16 wedge .3,.01,1e-4,1e-6 0 Ps,V star2,star3,poly3
c16block	python cyc.py out/c16block.json 16 block .5,.01,1e-5 0 Ps,V star2,star3,poly3
c16film	python cyc.py out/c16film.json 16 film 1,.1,.01 0 Ps,V star2,star3,poly3
c16cut	python cyc.py out/c16cut.json 16 cut .5,.01 0,1,2 Ps,V star2,star3,poly3
c16pose	python cyc.py out/c16pose.json 16 pose 1 0,1,2 Ps,V star2,star3,poly3
film	python film.py out/film.json 8,16 Ps,Ba,Pv,V
slot	python slot.py out/slot.json 8,16 Ps,Pv,V
seal	python seal.py out/seal.json 8,16,32 P,Ps,F,Ba,V
mbox0n256	python mot.py out/mbox0n256.json 8 box 0:1 16,64,256 Ps,Ba,Pv,V 10 0.75
mbox0n1024	python mot.py out/mbox0n1024.json 8 box 0:1 1024 Ps,Ba,Pv,V 10 0.75
mbox0n4096	python mot.py out/mbox0n4096.json 8 box 0:1 4096 Ps,Ba,Pv,V 10 0.75
mbox1n256	python mot.py out/mbox1n256.json 8 box 1:2 16,64,256 Ps,Ba,Pv,V 10 0.75
mbox1n1024	python mot.py out/mbox1n1024.json 8 box 1:2 1024 Ps,Ba,Pv,V 10 0.75
mbox1n4096	python mot.py out/mbox1n4096.json 8 box 1:2 4096 Ps,Ba,Pv,V 10 0.75
mplate0n256	python mot.py out/mplate0n256.json 8 plate 0:1 16,64,256 Ps,Ba,Pv,V 10 0.75
mplate0n1024	python mot.py out/mplate0n1024.json 8 plate 0:1 1024 Ps,Ba,Pv,V 10 0.75
mplate0n4096	python mot.py out/mplate0n4096.json 8 plate 0:1 4096 Ps,Ba,Pv,V 10 0.75
mplate1n256	python mot.py out/mplate1n256.json 8 plate 1:2 16,64,256 Ps,Ba,Pv,V 10 0.75
mplate1n1024	python mot.py out/mplate1n1024.json 8 plate 1:2 1024 Ps,Ba,Pv,V 10 0.75
mplate1n4096	python mot.py out/mplate1n4096.json 8 plate 1:2 4096 Ps,Ba,Pv,V 10 0.75
mcomb0n256	python mot.py out/mcomb0n256.json 8 comb 0:1 16,64,256 Ps,Ba,Pv,V 10 0.75
mcomb0n1024	python mot.py out/mcomb0n1024.json 8 comb 0:1 1024 Ps,Ba,Pv,V 10 0.75
mcomb0n4096	python mot.py out/mcomb0n4096.json 8 comb 0:1 4096 Ps,Ba,Pv,V 10 0.75
mcomb1n256	python mot.py out/mcomb1n256.json 8 comb 1:2 16,64,256 Ps,Ba,Pv,V 10 0.75
mcomb1n1024	python mot.py out/mcomb1n1024.json 8 comb 1:2 1024 Ps,Ba,Pv,V 10 0.75
mcomb1n4096	python mot.py out/mcomb1n4096.json 8 comb 1:2 4096 Ps,Ba,Pv,V 10 0.75
mflat0n256	python mot.py out/mflat0n256.json 8 flat 0:1 16,64,256 Ps,Ba,Pv,V 10 0.75
mflat0n1024	python mot.py out/mflat0n1024.json 8 flat 0:1 1024 Ps,Ba,Pv,V 10 0.75
mflat0n4096	python mot.py out/mflat0n4096.json 8 flat 0:1 4096 Ps,Ba,Pv,V 10 0.75
mflat1n256	python mot.py out/mflat1n256.json 8 flat 1:2 16,64,256 Ps,Ba,Pv,V 10 0.75
mflat1n1024	python mot.py out/mflat1n1024.json 8 flat 1:2 1024 Ps,Ba,Pv,V 10 0.75
mflat1n4096	python mot.py out/mflat1n4096.json 8 flat 1:2 4096 Ps,Ba,Pv,V 10 0.75
mdisc0n256	python mot.py out/mdisc0n256.json 8 disc 0:1 16,64,256 Ps,Ba,Pv,V 10 0.75
mdisc0n1024	python mot.py out/mdisc0n1024.json 8 disc 0:1 1024 Ps,Ba,Pv,V 10 0.75
mdisc0n4096	python mot.py out/mdisc0n4096.json 8 disc 0:1 4096 Ps,Ba,Pv,V 10 0.75
mdisc1n256	python mot.py out/mdisc1n256.json 8 disc 1:2 16,64,256 Ps,Ba,Pv,V 10 0.75
mdisc1n1024	python mot.py out/mdisc1n1024.json 8 disc 1:2 1024 Ps,Ba,Pv,V 10 0.75
mdisc1n4096	python mot.py out/mdisc1n4096.json 8 disc 1:2 4096 Ps,Ba,Pv,V 10 0.75
