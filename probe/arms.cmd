r10ju3-s7a-gs1-f	mkdir -p out ; python run.py fresh.json S1 FLAGSHIP 0.05 out/G__S1__FLAGSHIP__.25_0.json turn=.25,0 alarm=0 ; python run.py fresh.json S1 FLAGSHIP 0.05 out/G__S1__FLAGSHIP__.5_0.json turn=.5,0 alarm=0 ; python run.py fresh.json S1 FLAGSHIP 0.05 out/G__S1__FLAGSHIP__0_.5.json turn=0,.5 alarm=0 ; true
r10ju3-s7a-gc1-f	mkdir -p out ; python run.py fresh.json C1 FLAGSHIP 0.05 out/G__C1__FLAGSHIP__.25.json turn=.25 alarm=0 ; python run.py fresh.json C1 FLAGSHIP 0.05 out/G__C1__FLAGSHIP__.5.json turn=.5 alarm=0 ; true
r10ju3-s7a-hs1-f	mkdir -p out ; python run.py fresh.json S1 FLAGSHIP 0.0125 out/S1__FLAGSHIP__dt.0125__plain.json alarm=0 ; true
r10ju3-s7a-hc1-f	mkdir -p out ; python run.py fresh.json C1 FLAGSHIP 0.0125 out/C1__FLAGSHIP__dt.0125__plain.json alarm=0 ; true
r10ju3-s7a-s2-f	mkdir -p out ; python run.py fresh.json S2 FLAGSHIP 0.05 out/S2__FLAGSHIP__dt.05__plain.json ; python run.py fresh.json S2 FLAGSHIP 0.025 out/S2__FLAGSHIP__dt.025__plain.json ; true
r10ju3-s7a-c2-f	mkdir -p out ; python run.py fresh.json C2 FLAGSHIP 0.05 out/C2__FLAGSHIP__dt.05__plain.json ; python run.py fresh.json C2 FLAGSHIP 0.025 out/C2__FLAGSHIP__dt.025__plain.json ; true
