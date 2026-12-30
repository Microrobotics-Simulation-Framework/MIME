r9spl-5-s1	mkdir -p out && PCUT=1e-9 python sweep.py slide pfin .001 1 40 .001 .03 > out/s.txt
r9spl-5-s2	mkdir -p out && PCUT=1e-9 python sweep.py slide ptri .001 1 40 .001 .03 > out/s.txt
r9spl-5-s3	mkdir -p out && PCUT=1e-9 python sweep.py slide pfin .001 0 100 .001 .1 > out/s.txt
