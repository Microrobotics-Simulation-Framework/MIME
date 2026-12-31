rwh1	python run.py '{"g":0.1,"way":"z","n":1,"film":"all","layers":1,"half":2,"hr":0.25}'
rwh2	python run.py '{"g":0.1,"way":"z","n":2,"p":2,"film":"all","layers":2,"half":1,"hr":0.25}'
rwh3	python run.py '{"g":0.3,"way":"z","n":2,"p":2,"film":"all","layers":2,"half":1,"hr":0.25,"extra":false}'
rwh4	python run.py '{"g":0.1,"way":"x","n":1,"film":"all","const":false,"layers":1,"half":1,"hr":0.5}' '{"g":0.1,"way":"x","n":1,"film":"all","const":false,"layers":1,"half":2,"hr":0.25,"extra":false}'
rwh5	python run.py '{"g":0.03,"way":"z","n":1,"film":"all","layers":1,"half":1,"hr":0.5,"extra":false}' '{"g":0.03,"way":"z","n":1,"film":"all","layers":1,"half":2,"hr":0.25,"extra":false}'
rwh6	python run.py '{"g":0.03,"way":"x","n":1,"film":"all","const":false,"layers":1,"half":1,"hr":0.5,"extra":false}' '{"g":0.03,"way":"x","n":1,"film":"all","const":false,"layers":1,"half":2,"hr":0.25,"extra":false}'
rwh7	python ref.py .3,z,6,3,0 .3,z,10,3,0 .1,z,6,3,0 .1,z,10,3,0 .1,z,8,4,0 .3,z,8,4,0
rwh8	python ref.py .03,z,6,3,0 .03,z,8,3,0 .03,x,6,3,0 .03,x,8,3,0
rwh9	python ref.py .3,z,8,3,1000 .3,z,10,3,1000 .3,x,8,3,1000 .3,x,10,3,1000
rwh10	python helper.py '{"g":0.1,"way":"z","n":3,"nq":2,"nqf":4,"only":true,"film":true}'
rwh11	python helper.py '{"g":0.3,"way":"z","n":4,"nq":2,"nqf":4,"only":true,"film":true}'
rwh12	python helper.py '{"g":0.1,"way":"z","n":3,"nq":2,"nqf":4,"only":true,"film":"all"}'
