h-r0.1-L0	python -B lm.py out/h-r0.1-L0.json case=disc.fall rhob=0.1 dt=0.04 mu=0.01 pc=1 n=90 light=0 secs=3000
h-r0.001-L0	python -B lm.py out/h-r0.001-L0.json case=disc.fall rhob=0.001 dt=0.04 mu=0.01 pc=1 n=90 light=0 secs=3000
h-r0.1-L2	python -B lm.py out/h-r0.1-L2.json case=disc.fall rhob=0.1 dt=0.04 mu=0.01 pc=1 n=90 light=2 band=1.9 secs=3000
h-r0.001-L2	python -B lm.py out/h-r0.001-L2.json case=disc.fall rhob=0.001 dt=0.04 mu=0.01 pc=1 n=90 light=2 band=1.9 secs=3000
h-r0-L2	python -B lm.py out/h-r0-L2.json case=disc.fall rhob=0 dt=0.04 mu=0.01 pc=1 n=90 light=2 band=1.9 secs=3000
