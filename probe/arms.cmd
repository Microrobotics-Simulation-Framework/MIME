g03_t03_s1_L1_q	mkdir -p out && python arm.py out/g03_t03_s1_L1_q.json set=rows only=settled lift=1 kind=hel rf=0.97 tz=0.03 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 beta=1 fix=2
g03_t03_s1_L2_q	mkdir -p out && python arm.py out/g03_t03_s1_L2_q.json set=rows only=settled lift=1 kind=hel rf=0.97 tz=0.03 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2
g03_t03_rim3_q	mkdir -p out && python arm.py out/g03_t03_rim3_q.json set=rows only=settled lift=1 kind=hel rf=0.97 tz=0.03 L=3 sr=0.03125 sf=.125 sc=.25 beta=2 fix=2
g03_t03_half_L1_r	mkdir -p out && python arm.py out/g03_t03_half_L1_r.json set=rows kind=hel rf=0.97 tz=0.03 h0=0.125 L=1 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2
g03_t03_s1_L3_r	mkdir -p out && python arm.py out/g03_t03_s1_L3_r.json set=rows kind=hel rf=0.97 tz=0.03 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1 fix=2
g03_t10_half_L0_r	mkdir -p out && python arm.py out/g03_t10_half_L0_r.json set=rows kind=hel rf=0.97 tz=0.1 h0=0.125 L=0 sr=0.125 sf=0.25 sc=0.25 beta=1 fix=2
g03_t10_half_L2_r	mkdir -p out && python arm.py out/g03_t10_half_L2_r.json set=rows kind=hel rf=0.97 tz=0.1 h0=0.125 L=2 sr=0.03125 sf=0.0625 sc=0.0625 beta=1 fix=2
g03_t10_s1_L1_r	mkdir -p out && python arm.py out/g03_t10_s1_L1_r.json set=rows kind=hel rf=0.97 tz=0.1 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 beta=1 fix=2
g10_t03_half_L2_r	mkdir -p out && python arm.py out/g10_t03_half_L2_r.json set=rows kind=hel rf=0.9 tz=0.03 h0=0.125 L=2 sr=0.03125 sf=0.0625 sc=0.0625 beta=1 fix=2
g10_t10_half_L1_r	mkdir -p out && python arm.py out/g10_t10_half_L1_r.json set=rows kind=hel rf=0.9 tz=0.1 h0=0.125 L=1 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2
