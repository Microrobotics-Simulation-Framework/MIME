ef3L2	python za.py ell '{"n": 3, "tilt": 0, "c": [0.95, 0, 0], "modes": [1], "L": 2, "maxit": 40000}' ef3L2
ef3L6	python za.py ell '{"n": 3, "tilt": 0, "c": [0.95, 0, 0], "modes": [1], "L": 6, "maxit": 40000}' ef3L6
ef3L8	python za.py ell '{"n": 3, "tilt": 0, "c": [0.95, 0, 0], "modes": [1], "L": 8, "maxit": 40000}' ef3L8
f3L4s3	python za.py sph '{"n": 3, "gap": 0.25, "off": [0.2, 0, 0], "modes": [1], "L": 4, "sub": 3, "maxit": 40000}' f3L4s3
f3L4s4	python za.py sph '{"n": 3, "gap": 0.25, "off": [0.2, 0, 0], "modes": [1], "L": 4, "sub": 4, "maxit": 40000}' f3L4s4
f3s4	python za.py sph '{"n": 3, "gap": 0.25, "off": [0.2, 0, 0], "modes": [1], "sub": 4}' f3s4
rb01_n1p5_L8	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, 3.9], "r": 3.0}], "modes": [2, 0], "L": 8}' rb01_n1p5_L8
rb003_n1p5_L0	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, 3.97], "r": 3.0}], "modes": [2, 0], "L": 0}' rb003_n1p5_L0
rb003_n1p5_L4	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, 3.97], "r": 3.0}], "modes": [2, 0], "L": 4}' rb003_n1p5_L4
rb003_n1p5_L8	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ball", "c": [0, 0, 3.97], "r": 3.0}], "modes": [2, 0], "L": 8}' rb003_n1p5_L8
rell_n1	python za.py gen '{"n": 1, "R": 7.0, "bodies": [{"kind": "ell", "c": [0, 0, 0], "ax": [3.0, 2.0, 1.4]}], "modes": [0, 1, 2]}' rell_n1
rcap_n1	python za.py gen '{"n": 1, "R": 7.0, "bodies": [{"kind": "cap", "p": [0, 0, -1.8], "q": [0, 0, 1.8], "r": 1.2}], "modes": [0, 2]}' rcap_n1
rbox_n1	python za.py gen '{"n": 1, "R": 7.0, "bodies": [{"kind": "box", "c": [0, 0, 0], "half": [2.2, 1.6, 1.1]}], "modes": [0, 1, 2]}' rbox_n1
rell_n1p5	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "ell", "c": [0, 0, 0], "ax": [3.0, 2.0, 1.4]}], "modes": [0, 1, 2]}' rell_n1p5
rcap_n1p5	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "cap", "p": [0, 0, -1.8], "q": [0, 0, 1.8], "r": 1.2}], "modes": [0, 2]}' rcap_n1p5
rbox_n1p5	python za.py gen '{"n": 1.5, "R": 7.0, "bodies": [{"kind": "box", "c": [0, 0, 0], "half": [2.2, 1.6, 1.1]}], "modes": [0, 1, 2]}' rbox_n1p5
rell_n2	python za.py gen '{"n": 2, "R": 7.0, "bodies": [{"kind": "ell", "c": [0, 0, 0], "ax": [3.0, 2.0, 1.4]}], "modes": [0, 1, 2]}' rell_n2
rcap_n2	python za.py gen '{"n": 2, "R": 7.0, "bodies": [{"kind": "cap", "p": [0, 0, -1.8], "q": [0, 0, 1.8], "r": 1.2}], "modes": [0, 2]}' rcap_n2
rbox_n2	python za.py gen '{"n": 2, "R": 7.0, "bodies": [{"kind": "box", "c": [0, 0, 0], "half": [2.2, 1.6, 1.1]}], "modes": [0, 1, 2]}' rbox_n2
