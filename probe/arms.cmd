r9ve2swda	python sweep.py disc-x FLAGSHIP cell=0.5 places=64 zoom=1 grad=1; python sweep.py disc-x REST cell=0.5 places=16 grad=1 zoom=1
r9ve2swdb	python sweep.py disc-x FLAGSHIP cell=0.25 places=16 zoom=1; python sweep.py disc-x FLAGSHIP cell=0.125 places=4; python sweep.py disc-x FLAGSHIP cell=1 places=16
r9ve2swba	python sweep.py box-x FLAGSHIP cell=0.5 places=64 zoom=1 grad=1
r9ve2swbb	python sweep.py box-x FLAGSHIP cell=0.25 places=16 zoom=1; python sweep.py box-x FLAGSHIP cell=0.125 places=2
r9ve2swbt	python sweep.py box-t FLAGSHIP cell=0.5 places=64 zoom=1 grad=1
r9ve2swbu	python sweep.py box-t FLAGSHIP cell=0.25 places=16 zoom=1; python sweep.py box-t REST cell=0.5 places=16 zoom=1 grad=1; python sweep.py box-x REST cell=0.5 places=16 zoom=1
