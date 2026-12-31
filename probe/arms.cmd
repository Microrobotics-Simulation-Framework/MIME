r10sph-5-g1L2all	mkdir -p out && python sweep.py out/g1L2all.json '{"h": 0.2, "nth": 10, "nrho": 5}' '{"eps": 0.1, "ng": 6, "nphi": 48, "nout": 12, "nsr": 6}' > out/g1L2all.txt
r10sph-5-g1L2n8	mkdir -p out && python sweep.py out/g1L2n8.json '{"h": 0.2, "nth": 10, "nrho": 5}' '{"eps": 0.1, "mots": [0], "ng": 8, "nphi": 48, "nout": 12, "nsr": 6}' > out/g1L2n8.txt
r10sph-5-g1L3	mkdir -p out && python sweep.py out/g1L3.json '{"h": 0.16667, "nth": 12, "nrho": 6}' '{"eps": 0.1, "mots": [0], "ng": 6, "nphi": 64, "nout": 16, "nsr": 8}' > out/g1L3.txt
r10sph-5-g01L2all	mkdir -p out && python sweep.py out/g01L2all.json '{"h": 0.2, "nth": 10, "nrho": 5}' '{"eps": 0.01, "ng": 6, "nphi": 48, "nout": 12, "nsr": 6}' > out/g01L2all.txt
r10sph-5-g01L2n8	mkdir -p out && python sweep.py out/g01L2n8.json '{"h": 0.2, "nth": 10, "nrho": 5}' '{"eps": 0.01, "mots": [0], "ng": 8, "nphi": 48, "nout": 12, "nsr": 6}' > out/g01L2n8.txt
r10sph-5-g01L3	mkdir -p out && python sweep.py out/g01L3.json '{"h": 0.16667, "nth": 12, "nrho": 6}' '{"eps": 0.01, "mots": [0], "ng": 6, "nphi": 64, "nout": 16, "nsr": 8}' > out/g01L3.txt
r10sph-5-g1L3f	mkdir -p out && python sweep.py out/g1L3f.json '{"h": 0.16667, "nth": 12, "nrho": 6}' '{"eps": 0.1, "mots": [0], "ng": 6, "nphi": 96, "nout": 24, "nsr": 12}' > out/g1L3f.txt
r10sph-5-L1chk	mkdir -p out && python sweep.py out/L1chk.json '{"h": 0.25, "nth": 8, "nrho": 4}' '{"eps": 0.1, "mots": [0], "ng": 8, "nphi": 48, "nout": 12, "nsr": 6}' '{"eps": 0.01, "mots": [0], "ng": 8, "nphi": 48, "nout": 12, "nsr": 6}' > out/L1chk.txt
