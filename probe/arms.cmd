g0	python -W ignore scat.py out d:g01_011
g1	python -W ignore scat.py out d:g01_036
g2	python -W ignore scat.py out d:g003_032
g3	python -W ignore scat.py out d:g003_028
g4	python -W ignore scat.py out y:111
g5	python -W ignore scat.py out th:C:104 --limit 120
p0	python -W ignore lpeak.py out y:2 lean --settle 0 --tag _f0 ; python -W ignore lpeak.py out y:2 lean --settle 0 --tag _f1 ; python -W ignore lpeak.py out y:2 lean --settle 0 --tag _f2 ; python -W ignore lpeak.py out y:2 lean --settle 0 --tag _f3 ; python -W ignore lpeak.py out y:2 lean --settle 0 --tag _f4
p1	python -W ignore lpeak.py out d:g003_028 lean --settle 0 --tag _f0 ; python -W ignore lpeak.py out d:g003_028 lean --settle 0 --tag _f1 ; python -W ignore lpeak.py out d:g003_028 lean --settle 0 --tag _f2 ; python -W ignore lpeak.py out d:g003_028 lean --settle 0 --tag _f3 ; python -W ignore lpeak.py out d:g003_028 lean --settle 0 --tag _f4
p2	python -W ignore lpeak.py out y:14 lean --settle 0 --tag _f0 ; python -W ignore lpeak.py out y:14 lean --settle 0 --tag _f1 ; python -W ignore lpeak.py out y:14 lean --settle 0 --tag _f2 ; python -W ignore lpeak.py out y:14 lean --settle 0 --tag _f3 ; python -W ignore lpeak.py out y:14 lean --settle 0 --tag _f4
q	python -W ignore twin.py out y:2 ; python -W ignore twin.py out th:r:v:4e-4
