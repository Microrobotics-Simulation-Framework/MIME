r10sph-4-g1L1n10	mkdir -p out && python sweep.py out/g1L1n10.json '{"h": 0.25, "nth": 8, "nrho": 4}' '{"eps": 0.1, "ng": 10, "mots": [0], "nphi": 32, "nout": 8, "nsr": 4}' > out/g1L1n10.txt
r10sph-4-g1L2n8	mkdir -p out && python sweep.py out/g1L2n8.json '{"h": 0.2, "nth": 10, "nrho": 5}' '{"eps": 0.1, "ng": 8, "mots": [0], "nphi": 32, "nout": 8, "nsr": 4}' > out/g1L2n8.txt
r10sph-4-g01L1n10	mkdir -p out && python sweep.py out/g01L1n10.json '{"h": 0.25, "nth": 8, "nrho": 4}' '{"eps": 0.01, "ng": 10, "mots": [0], "nphi": 32, "nout": 8, "nsr": 4}' > out/g01L1n10.txt
r10sph-4-g01L2n8	mkdir -p out && python sweep.py out/g01L2n8.json '{"h": 0.2, "nth": 10, "nrho": 5}' '{"eps": 0.01, "ng": 8, "mots": [0], "nphi": 32, "nout": 8, "nsr": 4}' > out/g01L2n8.txt
r10sph-4-spec	mkdir -p out && python sweep.py out/spec.json '{"h": 0.5, "nth": 4, "nrho": 2}' '{"eps": 0.01, "clamp": 0, "eig": 1, "eigmax": 12000, "ng": 6, "keepspec": 1}' > out/spec.txt
