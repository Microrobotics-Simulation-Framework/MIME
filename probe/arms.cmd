g03_t03_rim3_r	mkdir -p out && python arm.py out/g03_t03_rim3_r.json set=rows kind=hel rf=0.97 tz=0.03 L=3 sr=0.03125 sf=.125 sc=.25 beta=2 fix=2
g03_t03_s1_L2_r	mkdir -p out && python arm.py out/g03_t03_s1_L2_r.json set=rows kind=hel rf=0.97 tz=0.03 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2
g03_t03_s1o3_L2_r	mkdir -p out && python arm.py out/g03_t03_s1o3_L2_r.json set=rows kind=hel rf=0.97 tz=0.03 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2 seed=3
g03_t10_rim3o2_r	mkdir -p out && python arm.py out/g03_t10_rim3o2_r.json set=rows kind=hel rf=.97 tz=.1 L=3 sr=.03125 sf=.125 sc=.25 beta=2 fix=2 seed=2
g03_t10_rim4o2_r	mkdir -p out && python arm.py out/g03_t10_rim4o2_r.json set=rows kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=.125 sc=.25 beta=2 fix=2 seed=2
g03_t10_rim4o3_r	mkdir -p out && python arm.py out/g03_t10_rim4o3_r.json set=rows kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=.125 sc=.25 beta=2 fix=2 seed=3
g10_t03_rim3_r	mkdir -p out && python arm.py out/g10_t03_rim3_r.json set=rows kind=hel rf=0.9 tz=0.03 L=3 sr=0.03125 sf=.125 sc=.25 beta=2 fix=2
g03_t03_s1_L2_w	mkdir -p out && python arm.py out/g03_t03_s1_L2_w.json set=whole kind=hel rf=0.97 tz=0.03 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2
g03_t03_s1o3_L2_w	mkdir -p out && python arm.py out/g03_t03_s1o3_L2_w.json set=whole kind=hel rf=0.97 tz=0.03 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2 seed=3
g03_t03_rim3_q	mkdir -p out && python arm.py out/g03_t03_rim3_q.json set=rows only=settled lift=1 kind=hel rf=0.97 tz=0.03 L=3 sr=0.03125 sf=.125 sc=.25 beta=2 fix=2
g03_t03_s1_L2_q	mkdir -p out && python arm.py out/g03_t03_s1_L2_q.json set=rows only=settled lift=1 kind=hel rf=0.97 tz=0.03 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 fix=2
g03_t10_rim3o2_q	mkdir -p out && python arm.py out/g03_t10_rim3o2_q.json set=rows only=settled lift=1 kind=hel rf=.97 tz=.1 L=3 sr=.03125 sf=.125 sc=.25 beta=2 fix=2 seed=2
g03_t10_rim4o3_q	mkdir -p out && python arm.py out/g03_t10_rim4o3_q.json set=rows only=settled lift=1 kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=.125 sc=.25 beta=2 fix=2 seed=3
g10_t03_rim3_q	mkdir -p out && python arm.py out/g10_t03_rim3_q.json set=rows only=settled lift=1 kind=hel rf=0.9 tz=0.03 L=3 sr=0.03125 sf=.125 sc=.25 beta=2 fix=2
