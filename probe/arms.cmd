g0	mkdir -p out; python fine2.py a1 0 5 out/a1_p0_L5.json ; python fine2.py a1 0 7 out/a1_p0_L7.json direct ; python fine2.py a1 1 5 out/a1_p1_L5.json
g1	mkdir -p out; python fine2.py a1 1 7 out/a1_p1_L7.json ; python fine2.py a1 2 5 out/a1_p2_L5.json ; python fine2.py a1 2 7 out/a1_p2_L7.json
g2	mkdir -p out; python fine2.py a2 0 5 out/a2_p0_L5.json direct ; python fine2.py a2 0 7 out/a2_p0_L7.json ; python fine2.py a2 1 5 out/a2_p1_L5.json
g3	mkdir -p out; python fine2.py a2 1 7 out/a2_p1_L7.json ; python fine2.py a2 2 5 out/a2_p2_L5.json ; python fine2.py a2 2 7 out/a2_p2_L7.json
g4	mkdir -p out; python fine2.py b 1 3 out/b_p1_L3.json ; python fine2.py b 1 5 out/b_p1_L5.json direct ; python fine2.py b 1 7 out/b_p1_L7.json
g5	mkdir -p out; python fine2.py b 4 3 out/b_p4_L3.json ; python fine2.py b 4 5 out/b_p4_L5.json ; python fine2.py b 4 7 out/b_p4_L7.json
g6	mkdir -p out; python fine2.py c 7 3 out/c_p7_L3.json ; python fine2.py c 7 5 out/c_p7_L5.json ; python fine2.py c 7 7 out/c_p7_L7.json
