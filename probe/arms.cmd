rwc1	python run.py '{"g":0.1,"way":"z","n":1}' '{"g":0.1,"way":"z","n":3}'
rwc2	python run.py '{"g":0.1,"way":"x","n":1}' '{"g":0.1,"way":"x","n":2}' '{"g":0.1,"way":"x","n":3}'
rwc3	python run.py '{"g":0.3,"way":"x","n":2}' '{"g":0.3,"way":"x","n":3}'
rwc4	python run.py '{"g":0.3,"way":"z","n":4}'
rwc5	python run.py '{"g":0.3,"way":"x","n":4}'
rwc6	python run.py '{"g":0.1,"way":"z","n":4}'
rwc7	python run.py '{"g":0.1,"way":"x","n":4}'
rwc8	python run.py '{"g":0.1,"way":"z","n":3,"p":2,"first":0.08}'
rwc9	python run.py '{"g":0.1,"way":"x","n":3,"p":2,"first":0.08}'
rwc10	python run.py '{"g":0.3,"way":"z","n":3,"p":2,"first":0.08}'
rwc11	python run.py '{"g":0.3,"way":"z","n":2,"planted":"nofloor"}' '{"g":0.3,"way":"z","n":2,"nq":1}' '{"g":0.3,"way":"z","n":2,"nq":4}' '{"g":0.1,"way":"x","n":2,"const":false}' '{"g":0.1,"way":"x","n":3,"const":false}'
rwc12	python ref.py .3,z,10,2,0 .1,z,8,2,0 .1,z,10,2,0
rwc13	python ref.py .3,x,10,2,0 .1,x,8,2,0 .1,x,10,2,0
rwc14	python ref.py .3,z,8,3,0 .1,z,8,3,0 .3,x,8,3,0 .1,x,8,3,0
