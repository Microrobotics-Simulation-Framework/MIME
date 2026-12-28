i1	python flow2.py out.json scene=lea dt=.05 it=1
i2	python flow2.py out.json scene=lea dt=.05 it=2
i3	python flow2.py out.json scene=lea dt=.05 it=3
mtil	python flow2.py out.json scene=til dt=.05 && cp out.json out1.json && python flow2.py out.json scene=til dt=.025 it=4
ftil	python frul.py out.json scene=til dt=.05 && cp out.json out1.json && python frul.py out.json scene=til dt=.025
mwa05	python flow2.py out.json scene=wa05 dt=.05 && cp out.json out1.json && python flow2.py out.json scene=wa05 dt=.025 it=4
fwa05	python frul.py out.json scene=wa05 dt=.05 && cp out.json out1.json && python frul.py out.json scene=wa05 dt=.025
mst05	python flow2.py out.json scene=st05 dt=.05 && cp out.json out1.json && python flow2.py out.json scene=st05 dt=.025 it=4
fst05	python frul.py out.json scene=st05 dt=.05 && cp out.json out1.json && python frul.py out.json scene=st05 dt=.025
mfrb	python flow2.py out.json scene=frb dt=.05 && cp out.json out1.json && python flow2.py out.json scene=frb dt=.025 it=4
ffrb	python frul.py out.json scene=frb dt=.05 && cp out.json out1.json && python frul.py out.json scene=frb dt=.025
mfrp	python flow2.py out.json scene=frp dt=.05 && cp out.json out1.json && python flow2.py out.json scene=frp dt=.025 it=4
ffrp	python frul.py out.json scene=frp dt=.05 && cp out.json out1.json && python frul.py out.json scene=frp dt=.025
