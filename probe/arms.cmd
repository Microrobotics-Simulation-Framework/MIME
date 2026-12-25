leak_s0_f8_mid	mkdir -p out && python run.py out/leak_s0_f8_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.125 sc=.125 split=0 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s0_f16_mid	mkdir -p out && python run.py out/leak_s0_f16_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.0625 sc=.125 split=0 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s0_f32_mid	mkdir -p out && python run.py out/leak_s0_f32_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.03125 sc=.125 split=0 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s0_f64_mid	mkdir -p out && python run.py out/leak_s0_f64_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=4 sr=0.015625 sf=0.015625 sc=.125 split=0 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s1_f8_mid	mkdir -p out && python run.py out/leak_s1_f8_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.125 sc=.125 split=1 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s1_f16_mid	mkdir -p out && python run.py out/leak_s1_f16_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.0625 sc=.125 split=1 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s1_f32_mid	mkdir -p out && python run.py out/leak_s1_f32_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.03125 sc=.125 split=1 fix=2 cutjoin=1e-3 offy=0.3333333333
leak_s1_f64_mid	mkdir -p out && python run.py out/leak_s1_f64_mid.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=4 sr=0.015625 sf=0.015625 sc=.125 split=1 fix=2 cutjoin=1e-3 offy=0.3333333333
g03_t10_rim4o2	mkdir -p out && python run.py out/g03_t10_rim4o2.json kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=.125 sc=.25 beta=2 fix=2 cutjoin=1e-3 seed=2
g03_t10_rim4o3	mkdir -p out && python run.py out/g03_t10_rim4o3.json kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=.125 sc=.25 beta=2 fix=2 cutjoin=1e-3 seed=3
g03_t10_rim4o4	mkdir -p out && python run.py out/g03_t10_rim4o4.json kind=hel rf=0.97 tz=0.1 L=4 sr=0.015625 sf=.125 sc=.25 beta=2 fix=2 cutjoin=1e-3 seed=4
