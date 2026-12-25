ref_axi	mkdir -p out && python refaxi.py out/ref_axi.json 0.35 0.3 1.4 0.3
hel_g10_t10_L1	mkdir -p out && python run.py out/hel_g10_t10_L1.json kind=hel rf=0.9 tz=0.1 L=1 sr=0.125 sf=0.25 sc=0.5 fix=1 direct=1
count_g10_t10_L2_b5	mkdir -p out && python run.py out/count_g10_t10_L2_b5.json kind=hel rf=0.9 tz=0.1 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=0.5 solve=0
count_g10_t10_L3_b5	mkdir -p out && python run.py out/count_g10_t10_L3_b5.json kind=hel rf=0.9 tz=0.1 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=0.5 solve=0
count_g10_t10_L3_b10	mkdir -p out && python run.py out/count_g10_t10_L3_b10.json kind=hel rf=0.9 tz=0.1 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1.0 solve=0
count_g10_t10_L4_b10	mkdir -p out && python run.py out/count_g10_t10_L4_b10.json kind=hel rf=0.9 tz=0.1 L=4 sr=0.015625 sf=0.03125 sc=0.03125 beta=1.0 solve=0
count_g10_t03_L2_b5	mkdir -p out && python run.py out/count_g10_t03_L2_b5.json kind=hel rf=0.9 tz=0.03 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=0.5 solve=0
count_g10_t03_L3_b5	mkdir -p out && python run.py out/count_g10_t03_L3_b5.json kind=hel rf=0.9 tz=0.03 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=0.5 solve=0
count_g10_t03_L3_b10	mkdir -p out && python run.py out/count_g10_t03_L3_b10.json kind=hel rf=0.9 tz=0.03 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1.0 solve=0
count_g10_t03_L4_b10	mkdir -p out && python run.py out/count_g10_t03_L4_b10.json kind=hel rf=0.9 tz=0.03 L=4 sr=0.015625 sf=0.03125 sc=0.03125 beta=1.0 solve=0
count_g03_t10_L2_b5	mkdir -p out && python run.py out/count_g03_t10_L2_b5.json kind=hel rf=0.97 tz=0.1 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=0.5 solve=0
count_g03_t10_L3_b5	mkdir -p out && python run.py out/count_g03_t10_L3_b5.json kind=hel rf=0.97 tz=0.1 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=0.5 solve=0
count_g03_t10_L3_b10	mkdir -p out && python run.py out/count_g03_t10_L3_b10.json kind=hel rf=0.97 tz=0.1 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1.0 solve=0
count_g03_t10_L4_b10	mkdir -p out && python run.py out/count_g03_t10_L4_b10.json kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=0.03125 sc=0.03125 beta=1.0 solve=0
count_g03_t03_L2_b5	mkdir -p out && python run.py out/count_g03_t03_L2_b5.json kind=hel rf=0.97 tz=0.03 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=0.5 solve=0
count_g03_t03_L3_b5	mkdir -p out && python run.py out/count_g03_t03_L3_b5.json kind=hel rf=0.97 tz=0.03 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=0.5 solve=0
count_g03_t03_L3_b10	mkdir -p out && python run.py out/count_g03_t03_L3_b10.json kind=hel rf=0.97 tz=0.03 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1.0 solve=0
count_g03_t03_L4_b10	mkdir -p out && python run.py out/count_g03_t03_L4_b10.json kind=hel rf=0.97 tz=0.03 L=4 sr=0.015625 sf=0.03125 sc=0.03125 beta=1.0 solve=0
