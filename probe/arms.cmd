fin_rim4_s1	mkdir -p out && python run.py out/fin_rim4_s1.json rc=0.35 nf=1 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=1 fix=2
plate_rim4_s1	mkdir -p out && python run.py out/plate_rim4_s1.json rc=0.1 nf=2 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=1 fix=2
fin_rim5_s1	mkdir -p out && python run.py out/fin_rim5_s1.json rc=0.35 nf=1 dl=0.05 nz=2 L=5 sr=0.0078125 sf=0.0625 sc=0.125 seed=1 fix=2
fin_rim4_s2	mkdir -p out && python run.py out/fin_rim4_s2.json rc=0.35 nf=1 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=2 fix=2
plate_rim4_s2	mkdir -p out && python run.py out/plate_rim4_s2.json rc=0.1 nf=2 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=2 fix=2
fin_rim5_s2	mkdir -p out && python run.py out/fin_rim5_s2.json rc=0.35 nf=1 dl=0.05 nz=2 L=5 sr=0.0078125 sf=0.0625 sc=0.125 seed=2 fix=2
fin_rim4_s3	mkdir -p out && python run.py out/fin_rim4_s3.json rc=0.35 nf=1 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=3 fix=2
plate_rim4_s3	mkdir -p out && python run.py out/plate_rim4_s3.json rc=0.1 nf=2 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=3 fix=2
fin_rim5_s3	mkdir -p out && python run.py out/fin_rim5_s3.json rc=0.35 nf=1 dl=0.05 nz=2 L=5 sr=0.0078125 sf=0.0625 sc=0.125 seed=3 fix=2
fin_rim4_s4	mkdir -p out && python run.py out/fin_rim4_s4.json rc=0.35 nf=1 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=4 fix=2
plate_rim4_s4	mkdir -p out && python run.py out/plate_rim4_s4.json rc=0.1 nf=2 dl=0.05 nz=2 L=4 sr=0.015625 sf=0.0625 sc=0.125 seed=4 fix=2
fin_rim5_s4	mkdir -p out && python run.py out/fin_rim5_s4.json rc=0.35 nf=1 dl=0.05 nz=2 L=5 sr=0.0078125 sf=0.0625 sc=0.125 seed=4 fix=2
plate_L3fix2	mkdir -p out && python run.py out/plate_L3fix2.json rc=0.1 nf=2 dl=0.05 nz=2 L=3 sr=0.03125 sf=0.0625 sc=0.125 fix=2 diag=1
plate_L3fix0	mkdir -p out && python run.py out/plate_L3fix0.json rc=0.1 nf=2 dl=0.05 nz=2 L=3 sr=0.03125 sf=0.0625 sc=0.125 fix=0 diag=1
plate_s0L2fix2	mkdir -p out && python run.py out/plate_s0L2fix2.json rc=0.1 nf=2 dl=0.05 nz=2 L=2 sr=0.0625 sf=0.125 sc=0.25 split=0 fix=2 diag=1
ref_fin	mkdir -p out && python ref2d.py out/ref_fin.json 0.35 0.9 1 0.05
ref_plate	mkdir -p out && python ref2d.py out/ref_plate.json 0.1 0.9 2 0.05
hel_g10_t10_L1	mkdir -p out && python run.py out/hel_g10_t10_L1.json kind=hel rf=0.9 tz=0.1 L=1 sr=0.125 sf=0.25 sc=0.5 fix=2 direct=1
