a1	python stuffrun.py out/a.json hc=.25 laws=quad,share,point && python stuffrun.py out/b.json hc=.25 low=.2 top=.6 laws=quad,share,point
a2	python stuffrun.py out/a.json hc=.25 laws=mix && python stuffrun.py out/b.json hc=.25 low=.2 top=.6 laws=mix
a3	python stuffrun.py out/a.json hc=.125 laws=quad,point && python stuffrun.py out/b.json hc=.125 low=.2 top=.6 laws=quad,point
a4	python stuffrun.py out/a.json hc=.125 laws=share && python stuffrun.py out/b.json hc=.125 low=.2 top=.6 laws=share
a5	python stuffrun.py out/a.json hc=.125 laws=mix n=25
l1	python stuffrun.py out/a.json test=layer scene=mov dt=.05 hc=.25 laws=quad,mix,share
l2	python stuffrun.py out/a.json test=layer scene=mov dt=.05 hc=.125 laws=quad,share
l3	python stuffrun.py out/a.json test=layer scene=st05 dt=.05 hc=.25 laws=quad,mix,share
l4	python stuffrun.py out/a.json test=layer scene=st05 dt=.05 hc=.125 laws=quad,share
