s3	python flow3.py out/f_path_st05h.json scene=st05 dt=.025
s4	python flow3.py out/f_mid_st05h.json scene=st05 dt=.025 map=mid
s5	python flow3.py out/f_path_st05.json scene=st05 dt=.05
b2	python flow3.py out/f_path_frba.json scene=frb dt=.05 place=again && python flow3.py out/f_mid_frba.json scene=frb dt=.05 place=again map=mid
l1	python layer.py out/a.json scene=st05 dt=.05 hc=.25 laws=quad,share
l2	python layer.py out/a.json scene=st05 dt=.05 hc=.125 laws=quad,share
