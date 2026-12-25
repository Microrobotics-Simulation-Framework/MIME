v8plate0	python ev.py out/v8plate0.json 8 plate0 100:130 Ps,Ba,V .01 1e-3,1e-5,1e-6
q8layer	python cyc.py out/q8layer.json 8 layer .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 0,1e-2 V star3,qoly2,qoly3
q8layerodd	python cyc.py out/q8layerodd.json 8 layerodd .5,.3,.1,.03,.01,1e-3,1e-5,1e-7,1e-9 0,1e-2 V star3,qoly2,qoly3
q8throat	python cyc.py out/q8throat.json 8 throat .3,.1,.03,.01,1e-3,1e-4,1e-5,1e-6 0 V star3,qoly2,qoly3
q8wedge	python cyc.py out/q8wedge.json 8 wedge .3,.1,.03,.01,1e-3,1e-4,1e-5,1e-6 0 V star3,qoly2,qoly3
q8film	python cyc.py out/q8film.json 8 film 1,.3,.1,.03,.01,1e-3 0 V star3,qoly2,qoly3
q8cut	python cyc.py out/q8cut.json 8 cut .5,.1,.01,1e-3,1e-5,1e-7 0,1,2,3,4 V star3,qoly2,qoly3
q8pose	python cyc.py out/q8pose.json 8 pose 1 0,1,2,3,4,5,6,7,8,9,10,11 V star3,qoly2,qoly3
q16layer	python cyc.py out/q16layer.json 16 layer .5,.03,1e-3,1e-6,1e-9 0,1e-2 V qoly2,qoly3
q16layerodd	python cyc.py out/q16layerodd.json 16 layerodd .5,.03,1e-3,1e-6,1e-9 0,1e-2 V qoly2,qoly3
q16throat	python cyc.py out/q16throat.json 16 throat .3,.01,1e-4,1e-6 0 V qoly2,qoly3
q16wedge	python cyc.py out/q16wedge.json 16 wedge .3,.01,1e-4,1e-6 0 V qoly2,qoly3
q16film	python cyc.py out/q16film.json 16 film 1,.1,.01 0 V qoly2,qoly3
q16cut	python cyc.py out/q16cut.json 16 cut .5,.01,1e-5 0,1 V qoly2,qoly3
q16pose	python cyc.py out/q16pose.json 16 pose 1 0,1,2,5 V qoly2,qoly3
dbox1n256	python mot.py out/dbox1n256.json 8 box 1:2 64,256 Ps,V,V0,Vs 10 .75
dbox1n1024	python mot.py out/dbox1n1024.json 8 box 1:2 1024 Ps,V,V0,Vs 10 .75
dbox1n4096	python mot.py out/dbox1n4096.json 8 box 1:2 4096 Ps,V,V0,Vs 10 .75
d16box1	python mot.py out/d16box1.json 16 box 1:2 64,256 Ps,V,Vs 10 .75
dplate0n256	python mot.py out/dplate0n256.json 8 plate 0:1 64,256 Ps,V,V0,Vs 10 .75
dplate0n1024	python mot.py out/dplate0n1024.json 8 plate 0:1 1024 Ps,V,V0,Vs 10 .75
d16plate0	python mot.py out/d16plate0.json 16 plate 0:1 64,256 Ps,V,Vs 10 .75
dcomb0n256	python mot.py out/dcomb0n256.json 8 comb 0:1 64,256 Ps,V,V0,Vs 10 .75
dcomb0n1024	python mot.py out/dcomb0n1024.json 8 comb 0:1 1024 Ps,V,V0,Vs 10 .75
d16comb0	python mot.py out/d16comb0.json 16 comb 0:1 64,256 Ps,V,Vs 10 .75
dcomb1n256	python mot.py out/dcomb1n256.json 8 comb 1:2 64,256 Ps,V,V0,Vs 10 .75
dcomb1n1024	python mot.py out/dcomb1n1024.json 8 comb 1:2 1024 Ps,V,V0,Vs 10 .75
d16comb1	python mot.py out/d16comb1.json 16 comb 1:2 64,256 Ps,V,Vs 10 .75
dflat0n256	python mot.py out/dflat0n256.json 8 flat 0:1 64,256 Ps,V,V0,Vs 10 .75
dflat0n1024	python mot.py out/dflat0n1024.json 8 flat 0:1 1024 Ps,V,V0,Vs 10 .75
dflat0n4096	python mot.py out/dflat0n4096.json 8 flat 0:1 4096 Ps,V,V0,Vs 10 .75
d16flat0	python mot.py out/d16flat0.json 16 flat 0:1 64,256 Ps,V,Vs 10 .75
dflat1n256	python mot.py out/dflat1n256.json 8 flat 1:2 64,256 Ps,V,V0,Vs 10 .75
dflat1n1024	python mot.py out/dflat1n1024.json 8 flat 1:2 1024 Ps,V,V0,Vs 10 .75
dflat1n4096	python mot.py out/dflat1n4096.json 8 flat 1:2 4096 Ps,V,V0,Vs 10 .75
d16flat1	python mot.py out/d16flat1.json 16 flat 1:2 64,256 Ps,V,Vs 10 .75
