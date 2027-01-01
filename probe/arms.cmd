r10ju3-q2a-js1-fc-0	mkdir -p out ; python jump3.py fresh.json S1 FLAGSHIP 0.05 out/J__S1__FLAGSHIP__2__0.json march=6,12 level=2 lines=0-20 ; true
r10ju3-q2a-js1-fm-0	mkdir -p out ; python jump3.py fresh.json S1 FLAGSHIP 0.05 out/J__S1__FLAGSHIP__1__0.json march=6,12 level=1 lines=0-20 ; true
r10ju3-q2a-sg-f	mkdir -p out ; python run.py fresh_soft.json SG_FLAGSHIP FLAGSHIP 0.05 out/SG__FLAGSHIP__dt.05__plain.json ; python run.py fresh_soft.json SG_FLAGSHIP FLAGSHIP 0.025 out/SG__FLAGSHIP__dt.025__plain.json ; true
r10ju3-q2a-r1-f	mkdir -p out ; python run.py fresh.json R1 FLAGSHIP 0.05 out/R1__FLAGSHIP__dt.05__plain.json   ; python run.py fresh.json R1 FLAGSHIP 0.025 out/R1__FLAGSHIP__dt.025__plain.json   ; true
r10ju3-q2a-r2-f	mkdir -p out ; python run.py fresh.json R2 FLAGSHIP 0.05 out/R2__FLAGSHIP__dt.05__plain.json   ; python run.py fresh.json R2 FLAGSHIP 0.025 out/R2__FLAGSHIP__dt.025__plain.json   ; true
r10ju3-q2a-m1-f	mkdir -p out ; python run.py fresh.json M1 FLAGSHIP 0.05 out/M1__FLAGSHIP__dt.05__plain.json   ; python run.py fresh.json M1 FLAGSHIP 0.025 out/M1__FLAGSHIP__dt.025__plain.json   ; true
r10ju3-q2a-m3-f	mkdir -p out ; python run.py fresh.json M3 FLAGSHIP 0.05 out/M3__FLAGSHIP__dt.05__plain.json   ; python run.py fresh.json M3 FLAGSHIP 0.025 out/M3__FLAGSHIP__dt.025__plain.json   ; true
