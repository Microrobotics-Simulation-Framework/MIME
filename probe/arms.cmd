b0	python -W ignore t2.py 1 cold jump:.01 jump:100
b1	python -W ignore t2.py 1 jump:1e4 jump:100:1000 jump:1e4:1000
b2	python -W ignore t2.py 1 jump:.01:0:.01 jump:100:0:.01 flat:1e4:0:.01
b3	python -W ignore t2.py 1 tilt tilt:10 tilt:1:1000 even volt:100
b4	python -W ignore t2.py 1 touch:.01:100 touch:100:1e4 touch:.01:100:1000 near2:.01:100 near2:1e4:100
b5	python -W ignore t2.py 1 rigid:100 rigid:.01:1 soft:100 swell:5:1
b6	python -W ignore t2.py 1 march:32:100
b7	python -W ignore t2.py 1 marchx:4:100
