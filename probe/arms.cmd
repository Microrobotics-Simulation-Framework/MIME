g1	python -W ignore versus.py fresh 3846232122 12 15 1.
g2	python -W ignore versus.py fresh 3846232122 15 18 1.
g3	python -W ignore versus.py fresh 3846232122 18 21 1.
g4	python -W ignore versus.py fresh 3846232122 21 24 1.
g5	python -W ignore versus.py fresh 3846232122 0 4 1.
g6	python -W ignore versus.py fresh 3846232122 5 6 1. && python -W ignore versus.py fresh 3846232122 8 12 1.
i1	python -W ignore versus.py fresh2 3846232122 12 15 1.
i2	python -W ignore versus.py fresh2 3846232122 15 18 1.
s1	python -W ignore run.py slot-.02-.8-1e4,other=0,hb=.5 slot-.02-.8-1e4,other=0,hb=.25 slot-.02-.8-1e4,other=0,hb=.125
s2	python -W ignore run.py slot-.1-.8-1e4,other=0,hb=.25 slot-.1-.8-1e4,other=0,hb=.125 solid-1e4,other=0
s3	python -W ignore run.py slot-.5-.8-1e4,other=0,hb=.5 slot-.5-.8-1e4,other=0,hb=.25 slot-.5-.8-1e4,other=0,hb=.125
s4	python -W ignore run.py cut-.02-1e4,other=0 slot-.1-.8-10,other=0 slot-.1-.8-1e6,other=0
t1	python -W ignore run.py dfloor-.3 dfloor-.1 dfloor-.03 dfloor-.003 bars-.02
t2	python -W ignore run.py bars-.006 bars-.002 discs-.03
t3	python -W ignore run.py rotor-1e6 rotor-100 rotor-1e4 rotor-1e4,nf=5
t4	python -W ignore run.py bent-2-.3-1e4-1 bent-4-.1-1e4-1 bent-5.6-.1-1e4-1 hair-.2-.2-1e4 hair-.2-.2-1e4,parts=3 hair-.4-.2-100,q=8
t5	python -W ignore run.py mid-.003-30 mid-.01-1000 discs-.003
