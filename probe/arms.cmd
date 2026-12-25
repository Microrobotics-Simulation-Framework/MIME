leak_s0_f8	mkdir -p out && python run.py out/leak_s0_f8.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.125 sc=.125 split=0 fix=2 cutjoin=1e-3
leak_s0_f16	mkdir -p out && python run.py out/leak_s0_f16.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.0625 sc=.125 split=0 fix=2 cutjoin=1e-3
leak_s0_f32	mkdir -p out && python run.py out/leak_s0_f32.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.03125 sc=.125 split=0 fix=2 cutjoin=1e-3
leak_s0_f64	mkdir -p out && python run.py out/leak_s0_f64.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=4 sr=0.015625 sf=0.015625 sc=.125 split=0 fix=2 cutjoin=1e-3
hel_s0_L1	mkdir -p out && python run.py out/hel_s0_L1.json kind=hel rf=.9 tz=.03 L=1 sr=0.125 sf=0.25 sc=0.25 beta=1 split=0 fix=2 cutjoin=1e-3
hel_s0_L2	mkdir -p out && python run.py out/hel_s0_L2.json kind=hel rf=.9 tz=.03 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 split=0 fix=2 cutjoin=1e-3
hel_s0_L3	mkdir -p out && python run.py out/hel_s0_L3.json kind=hel rf=.9 tz=.03 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1 split=0 fix=2 cutjoin=1e-3
leak_s1_f8	mkdir -p out && python run.py out/leak_s1_f8.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.125 sc=.125 split=1 fix=2 cutjoin=1e-3
leak_s1_f16	mkdir -p out && python run.py out/leak_s1_f16.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.0625 sc=.125 split=1 fix=2 cutjoin=1e-3
leak_s1_f32	mkdir -p out && python run.py out/leak_s1_f32.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=3 sr=0.03125 sf=0.03125 sc=.125 split=1 fix=2 cutjoin=1e-3
leak_s1_f64	mkdir -p out && python run.py out/leak_s1_f64.json rc=.35 rf=.9 nf=1 dl=.02 nz=2 L=4 sr=0.015625 sf=0.015625 sc=.125 split=1 fix=2 cutjoin=1e-3
hel_s1_L1	mkdir -p out && python run.py out/hel_s1_L1.json kind=hel rf=.9 tz=.03 L=1 sr=0.125 sf=0.25 sc=0.25 beta=1 split=1 fix=2 cutjoin=1e-3
hel_s1_L2	mkdir -p out && python run.py out/hel_s1_L2.json kind=hel rf=.9 tz=.03 L=2 sr=0.0625 sf=0.125 sc=0.125 beta=1 split=1 fix=2 cutjoin=1e-3
hel_s1_L3	mkdir -p out && python run.py out/hel_s1_L3.json kind=hel rf=.9 tz=.03 L=3 sr=0.03125 sf=0.0625 sc=0.0625 beta=1 split=1 fix=2 cutjoin=1e-3
ref_leak	mkdir -p out && python ref2d.py out/ref_leak.json 0.35 0.9 1 0.02
