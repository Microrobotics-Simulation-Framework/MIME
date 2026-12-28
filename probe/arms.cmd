c0	python -W ignore t2.py .5 cold jump:.01 jump:100
c1	python -W ignore t2.py .5 jump:1e4 jump:100:1000 jump:1e4:1000
c2	python -W ignore t2.py .5 jump:.01:0:.01 jump:100:0:.01 flat:1e4:0:.01
c3	python -W ignore t2.py .5 tilt tilt:10 tilt:1:1000 even volt:100
c4	python -W ignore t2.py .5 touch:.01:100 touch:100:1e4 touch:.01:100:1000 near2:.01:100 near2:1e4:100
c5	python -W ignore t2.py .5 rigid:100 swell:5:1
c6	python -W ignore t2.py .5 march:6:100
