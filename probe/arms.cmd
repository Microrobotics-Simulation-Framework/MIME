s1	python flow3.py out/f_path_st05.json scene=st05 dt=.05
s2	python flow3.py out/f_mid_st05.json scene=st05 dt=.05 map=mid
w1	python flow3.py out/f_path_wa05.json scene=wa05 dt=.05
w2	python flow3.py out/f_mid_wa05.json scene=wa05 dt=.05 map=mid
m1	python flow3.py out/f_path_mov.json scene=mov dt=.05
m2	python flow3.py out/f_mid_mov.json scene=mov dt=.05 map=mid
b1	python flow3.py out/f_path_frb.json scene=frb dt=.05 && python flow3.py out/f_mid_frb.json scene=frb dt=.05 map=mid
l1	python layer.py out/a.json scene=st05 dt=.05 hc=.25 laws=quad,share
