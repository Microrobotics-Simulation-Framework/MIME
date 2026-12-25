r0	mkdir -p out && python -W ignore run2.py rand 1000 1050 out/r0.json
r1	mkdir -p out && python -W ignore run2.py rand 1050 1100 out/r1.json
r2	mkdir -p out && python -W ignore run2.py rand 1100 1150 out/r2.json
r3	mkdir -p out && python -W ignore run2.py rand 1150 1200 out/r3.json
sw	mkdir -p out && python -W ignore run2.py sweep 1 0 out/sw.json
sw2	mkdir -p out && python -W ignore run2.py sweep 2 0 out/sw2.json
