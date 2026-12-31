rwf1	python ref.py .3,z,6,3,0 .3,z,10,3,0 .1,z,6,3,0 .1,z,10,3,0 .1,z,8,4,0 .3,z,8,4,0 .03,z,8,3,0 .03,z,10,2.5,0 .01,z,8,3,0 .01,z,10,2.5,0 .03,x,8,3,0 .03,x,10,2.5,0 .01,x,8,3,0 .01,x,10,2.5,0 .3,z,8,3,1000 .3,z,10,3,1000 .3,x,8,3,1000 .3,x,10,3,1000
rwf2	python run.py '{"g":0.03,"way":"z","n":2,"film":true}' '{"g":0.03,"way":"x","n":2,"film":true}' '{"g":0.01,"way":"z","n":2,"film":true}' '{"g":0.01,"way":"x","n":2,"film":true}'
rwf3	python run.py '{"g":0.1,"way":"z","n":2,"film":true,"move":0.25,"extra":false}' '{"g":0.1,"way":"z","n":2,"film":true,"move":0.5,"extra":false}' '{"g":0.1,"way":"z","n":2,"film":true,"move":0.75,"extra":false}' '{"g":0.1,"way":"z","n":3,"film":true,"move":0.25,"extra":false}' '{"g":0.1,"way":"z","n":3,"film":true,"move":0.5,"extra":false}'
rwf4	python run.py '{"g":0.3,"way":"z","n":3,"a":1000,"first":0.03,"film":true}'
rwf5	python run.py '{"g":0.3,"way":"x","n":3,"a":1000,"first":0.03,"film":true}'
