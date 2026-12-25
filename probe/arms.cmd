s6	python za.py sph '{"n": 6, "gap": 1.0, "nnz": 1}' s6
a4	python za.py sph '{"n": 4, "gap": 1.0, "wt": "alg"}' a4
g05n4	python za.py sph '{"n": 4, "gap": 0.05}' g05n4
o3	python za.py sph '{"n": 3, "gap": 1.0, "off": [0.5, 0, 0], "modes": [0, 1]}' o3
o6	python za.py sph '{"n": 6, "gap": 1.0, "off": [0.5, 0, 0], "modes": [0, 1]}' o6
f4	python za.py sph '{"n": 4, "gap": 0.25, "off": [0.2, 0, 0], "modes": [0, 1]}' f4
f4L4	python za.py sph '{"n": 4, "gap": 0.25, "off": [0.2, 0, 0], "modes": [0, 1], "L": 4}' f4L4
f3L6	python za.py sph '{"n": 3, "gap": 0.25, "off": [0.2, 0, 0], "modes": [0, 1], "L": 6}' f3L6
bf3	python za.py box '{"n": 3, "tilt": 0, "plane": -0.65, "modes": [2]}' bf3
bf3L4	python za.py box '{"n": 3, "tilt": 0, "plane": -0.65, "modes": [2], "L": 4}' bf3L4
ef4	python za.py ell '{"n": 4, "tilt": 0, "c": [0.95, 0, 0], "modes": [0, 1]}' ef4
ef4L4	python za.py ell '{"n": 4, "tilt": 0, "c": [0.95, 0, 0], "modes": [0, 1], "L": 4}' ef4L4
bf4	python za.py box '{"n": 4, "tilt": 0, "plane": -0.65, "modes": [2]}' bf4
bf4L4	python za.py box '{"n": 4, "tilt": 0, "plane": -0.65, "modes": [2], "L": 4}' bf4L4
wf14	python za.py ell '{"n": 3, "ax": [1, 1, 1], "tilt": 0, "plane": -1.1400000000000001, "modes": [2]}' wf14
wf20	python za.py ell '{"n": 3, "ax": [1, 1, 1], "tilt": 0, "plane": -1.2, "modes": [2]}' wf20
wf26	python za.py ell '{"n": 3, "ax": [1, 1, 1], "tilt": 0, "plane": -1.26, "modes": [2]}' wf26
wv3	python za.py ell '{"n": 3, "ax": [1, 1, 1], "tilt": 0, "plane": -1.2, "amp": 0.06, "k": 31.41592653589793, "modes": [2], "sub": 4, "msamp": 48}' wv3
wv3L4	python za.py ell '{"n": 3, "ax": [1, 1, 1], "tilt": 0, "plane": -1.2, "amp": 0.06, "k": 31.41592653589793, "modes": [2], "sub": 4, "msamp": 48, "L": 4}' wv3L4
