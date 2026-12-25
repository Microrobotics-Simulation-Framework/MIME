a2	python -W ignore sf.py out y:0.01:2:0 --least 120 --limit 150 && python -W ignore sf.py out y:0.003:2:0 --least 120 --limit 150 && python -W ignore sf.py out y:0.001:2:0 --least 120 --limit 150
b1	python -W ignore sf.py out y:0.1:1:0 --least 120 --limit 150
b2	python -W ignore sf.py out y:0.03:1:0 --least 120 --limit 150
b3	python -W ignore sf.py out y:0.01:1:0 --least 120 --limit 150
b4	python -W ignore sf.py out y:0.003:1:0 --least 120 --limit 150
c1	python -W ignore sf.py out bx:0.1:1:2 --least 60 && python -W ignore sf.py out bx:0.003:1:2 --least 60 && python -W ignore sf.py out bx:0.003:1:4 --least 60
c2	python -W ignore sf.py out fl:0.1:1:6 --least 60 && python -W ignore sf.py out fl:0.003:1:6 --least 60
