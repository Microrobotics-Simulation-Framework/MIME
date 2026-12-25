q6	python mot.py disc F .1 R3 8 80 1024,4096 .15 6 .6 .05
q14	python mot.py disc F .1 R3 8 80 1024,4096 .15 14 .6 .05
q20	python mot.py disc F .1 R3 8 80 1024,4096 .15 20 .6 .05
n0	python mot.py disc F 0.1 R3 8 80 16384 .14 10 .6 .05
n1	python mot.py disc F 1 R3 8 80 16384 .14 10 .6 .05
n2	python mot.py disc F 0.01 R3 8 80 16384 .14 10 .6 .05
n3	python mot.py disc F 0.1 - 8 80 16384 .14 10 .6 .05
n4	python mot.py disc P 0 - 8 80 16384 .14 10 .6 .05
v800	python mot.py disc F .1 R3 8 800 1024,4096,16384 .14 10 .6 .05
N16	python mot.py disc F .1 R3 16 80 1024,4096 .15 14 .33 .02
scanF	python lay.py 8 F 0.1 M=1e3 scan && python lay.py 8 F 0.1 M=1e4 scan && python lay.py 8 F 0.1 M=1e5 scan && python lay.py 8 F 0.1 M=1e6 scan && python lay.py 8 F 0.1 M=1e7 scan && python lay.py 8 F 0.1 M=1e8 scan && python lay.py 8 F 0.1 M=1e10 scan && python lay.py 16 F 0.1 M=4e3 scan && python lay.py 16 F 0.1 M=4e5 scan && python lay.py 16 F 0.1 M=4e6 scan && python lay.py 16 F 0.1 M=4e7 scan
scanP	python lay.py 8 P 0 M=1e3 scan && python lay.py 8 P 0 M=1e4 scan && python lay.py 8 P 0 M=1e5 scan && python lay.py 8 P 0 M=1e6 scan && python lay.py 8 P 0 M=1e7 scan && python lay.py 8 P 0 M=1e8 scan && python lay.py 8 P 0 M=1e10 scan && python lay.py 16 P 0 M=4e3 scan && python lay.py 16 P 0 M=4e5 scan && python lay.py 16 P 0 M=4e6 scan && python lay.py 16 P 0 M=4e7 scan
