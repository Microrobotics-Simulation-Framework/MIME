rbo_n1_m0	python za.py gen '{"n": 1, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, -1.6500000000000001], "r": 1.6}, {"kind": "ball", "c": [0, 0, 1.6500000000000001], "r": 1.6}], "modes": [2, 0], "norm": 0, "L": 4, "both": 1, "maxit": 12000}' rbo_n1_m0
rbo_n1_m1	python za.py gen '{"n": 1, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, -1.6500000000000001], "r": 1.6}, {"kind": "ball", "c": [0, 0, 1.6500000000000001], "r": 1.6}], "modes": [2, 0], "norm": 1, "L": 4, "both": 1, "maxit": 12000}' rbo_n1_m1
rbo_n1p5_m0	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, -1.6500000000000001], "r": 1.6}, {"kind": "ball", "c": [0, 0, 1.6500000000000001], "r": 1.6}], "modes": [2, 0], "norm": 0, "L": 4, "both": 1, "maxit": 12000}' rbo_n1p5_m0
rbo_n1p5_m1	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, -1.6500000000000001], "r": 1.6}, {"kind": "ball", "c": [0, 0, 1.6500000000000001], "r": 1.6}], "modes": [2, 0], "norm": 1, "L": 4, "both": 1, "maxit": 12000}' rbo_n1p5_m1
c2v	python za.py sph '{"n":2,"gap":1.0,"dense":1,"velw":1}' c2v
c2r	python za.py sph '{"n":2,"gap":1.0,"dense":1}' c2r
