ref_bare	mkdir -p out && python ref2d.py out/ref_bare.json 0.35 0.9 0 0.05
ref_fin	mkdir -p out && python ref2d.py out/ref_fin.json 0.35 0.9 1 0.05
fin_s0_L1	mkdir -p out && python run.py out/fin_s0_L1.json rc=0.35 nf=1 dl=0.05 nz=2 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 split=0 direct=1
fin_s1_L1	mkdir -p out && python run.py out/fin_s1_L1.json rc=0.35 nf=1 dl=0.05 nz=2 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 split=1 direct=1
fin_s0_L2	mkdir -p out && python run.py out/fin_s0_L2.json rc=0.35 nf=1 dl=0.05 nz=2 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 split=0 direct=1
fin_s1_L2	mkdir -p out && python run.py out/fin_s1_L2.json rc=0.35 nf=1 dl=0.05 nz=2 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 split=1 direct=1
fin_s0_L3	mkdir -p out && python run.py out/fin_s0_L3.json rc=0.35 nf=1 dl=0.05 nz=2 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 split=0 direct=0
fin_s1_L3	mkdir -p out && python run.py out/fin_s1_L3.json rc=0.35 nf=1 dl=0.05 nz=2 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 split=1 direct=0
ref_plate	mkdir -p out && python ref2d.py out/ref_plate.json 0.1 0.9 2 0.05
plate_s0_L1	mkdir -p out && python run.py out/plate_s0_L1.json rc=0.1 nf=2 dl=0.05 nz=2 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 split=0 direct=1
plate_s1_L1	mkdir -p out && python run.py out/plate_s1_L1.json rc=0.1 nf=2 dl=0.05 nz=2 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 split=1 direct=1
plate_s0_L2	mkdir -p out && python run.py out/plate_s0_L2.json rc=0.1 nf=2 dl=0.05 nz=2 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 split=0 direct=1
plate_s1_L2	mkdir -p out && python run.py out/plate_s1_L2.json rc=0.1 nf=2 dl=0.05 nz=2 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 split=1 direct=1
plate_s0_L3	mkdir -p out && python run.py out/plate_s0_L3.json rc=0.1 nf=2 dl=0.05 nz=2 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 split=0 direct=0
plate_s1_L3	mkdir -p out && python run.py out/plate_s1_L3.json rc=0.1 nf=2 dl=0.05 nz=2 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 split=1 direct=0
ref_fint	mkdir -p out && python ref2d.py out/ref_fint.json 0.35 0.9 1 0.005
fint_s0_L0	mkdir -p out && python run.py out/fint_s0_L0.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=0 sr=0.25 sf=0.5 sc=0.5 split=0 direct=1
fint_s1_L0	mkdir -p out && python run.py out/fint_s1_L0.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=0 sr=0.25 sf=0.5 sc=0.5 split=1 direct=1
fint_s0_L1	mkdir -p out && python run.py out/fint_s0_L1.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 split=0 direct=1
fint_s1_L1	mkdir -p out && python run.py out/fint_s1_L1.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=1 sr=0.125 sf=0.25 sc=0.25 split=1 direct=1
fint_s0_L2	mkdir -p out && python run.py out/fint_s0_L2.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 split=0 direct=1
fint_s1_L2	mkdir -p out && python run.py out/fint_s1_L2.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=2 sr=0.0625 sf=0.125 sc=0.125 split=1 direct=1
fint_s0_L3	mkdir -p out && python run.py out/fint_s0_L3.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 split=0 direct=0
fint_s1_L3	mkdir -p out && python run.py out/fint_s1_L3.json rc=0.35 nf=1 dl=0.005 nz=2 h0=0.25 L=3 sr=0.03125 sf=0.0625 sc=0.0625 split=1 direct=0
bare_L0	mkdir -p out && python run.py out/bare_L0.json nf=0 nz=2 L=0 sc=0.25 direct=1
bare_L1	mkdir -p out && python run.py out/bare_L1.json nf=0 nz=2 L=1 sc=0.125 direct=1
