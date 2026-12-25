s3	python za.py sph '{"n": 3, "gap": 1.0, "sub": 3}' s3
s4	python za.py sph '{"n": 4, "gap": 1.0, "nnz": 1}' s4
o4	python za.py sph '{"n": 4, "gap": 1.0, "off": [0.5, 0, 0], "modes": [0, 1]}' o4
f3	python za.py sph '{"n": 3, "gap": 0.25, "off": [0.2, 0, 0], "modes": [0, 1]}' f3
f3L4	python za.py sph '{"n": 3, "gap": 0.25, "off": [0.2, 0, 0], "modes": [0, 1], "L": 4}' f3L4
ell2	python za.py ell '{"n": 2, "modes": [0, 1]}' ell2
ell3	python za.py ell '{"n": 3, "modes": [0, 1]}' ell3
cap3	python za.py cap '{"n": 3, "modes": [0, 1]}' cap3
box3	python za.py box '{"n": 3, "modes": [0, 1]}' box3
ell4	python za.py ell '{"n": 4, "modes": [0, 1]}' ell4
cap4	python za.py cap '{"n": 4, "modes": [0, 1]}' cap4
box4	python za.py box '{"n": 4, "modes": [0, 1]}' box4
ef3	python za.py ell '{"n": 3, "tilt": 0, "c": [0.95, 0, 0], "modes": [0, 1]}' ef3
ef3L4	python za.py ell '{"n": 3, "tilt": 0, "c": [0.95, 0, 0], "modes": [0, 1], "L": 4}' ef3L4
tw3	python za.py two '{"n": 3, "modes": [0, 1]}' tw3
tw3L4	python za.py two '{"n": 3, "modes": [0, 1], "L": 4}' tw3L4
