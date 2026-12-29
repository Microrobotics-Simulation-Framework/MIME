r7hlf-b1	python run.py spin-100-b b1.json T=1 start=soft
r7hlf-b2	python run.py spin-30-b b2.json T=1 start=soft
r7hlf-b3	python run.py spin-100-a b3.json T=1 start=soft
r7hlf-b4	timeout 300m python run.py lane-100-b b4.json T=3.4 start=soft
r7hlf-b5	timeout 300m python run.py lane-30-b b5.json T=3.4 start=soft
r7hlf-b6	python run.py lane-100-a b6.json T=3.4 start=soft
r7hlf-b7	python run.py lane-30-a b7.json T=3.4 start=soft
