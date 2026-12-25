g-r-r0.1-L0	python -B lm.py out/g-r-r0.1-L0.json case=disc.fall rhob=0.1 dt=0.08 mu=0.01 pc=1 n=70 light=0 secs=3000
g-r-r0.001-L0	python -B lm.py out/g-r-r0.001-L0.json case=disc.fall rhob=0.001 dt=0.08 mu=0.01 pc=1 n=70 light=0 secs=3000
g-r-r0.1-L2	python -B lm.py out/g-r-r0.1-L2.json case=disc.fall rhob=0.1 dt=0.08 mu=0.01 pc=1 n=70 light=2 band=3 secs=3000
g-r-r0.001-L2	python -B lm.py out/g-r-r0.001-L2.json case=disc.fall rhob=0.001 dt=0.08 mu=0.01 pc=1 n=70 light=2 band=3 secs=3000
g-r-r0-L2	python -B lm.py out/g-r-r0-L2.json case=disc.fall rhob=0 dt=0.08 mu=0.01 pc=1 n=70 light=2 band=3 secs=3000
g-f-r3-b3-d0.08	python -B lm.py out/g-f-r3-b3-d0.08.json case=disc.free V=1.5 rhob=3 dt=0.08 mu=0.01 pc=1 n=40 light=2 band=3 secs=3000
g-f-r3-b3-d0.04	python -B lm.py out/g-f-r3-b3-d0.04.json case=disc.free V=1.5 rhob=3 dt=0.04 mu=0.01 pc=1 n=80 light=2 band=3 secs=3000
g-f-r0.1-b3-d0.08	python -B lm.py out/g-f-r0.1-b3-d0.08.json case=disc.free V=1.5 rhob=0.1 dt=0.08 mu=0.01 pc=1 n=40 light=2 band=3 secs=3000
g-f-r0.1-b3-d0.04	python -B lm.py out/g-f-r0.1-b3-d0.04.json case=disc.free V=1.5 rhob=0.1 dt=0.04 mu=0.01 pc=1 n=80 light=2 band=3 secs=3000
g-f-r0.001-b3-d0.08	python -B lm.py out/g-f-r0.001-b3-d0.08.json case=disc.free V=1.5 rhob=0.001 dt=0.08 mu=0.01 pc=1 n=40 light=2 band=3 secs=3000
g-f-r0.001-b3-d0.04	python -B lm.py out/g-f-r0.001-b3-d0.04.json case=disc.free V=1.5 rhob=0.001 dt=0.04 mu=0.01 pc=1 n=80 light=2 band=3 secs=3000
g-f-r0-b3-d0.08	python -B lm.py out/g-f-r0-b3-d0.08.json case=disc.free V=1.5 rhob=0 dt=0.08 mu=0.01 pc=1 n=40 light=2 band=3 secs=3000
g-f-r0-b3-d0.04	python -B lm.py out/g-f-r0-b3-d0.04.json case=disc.free V=1.5 rhob=0 dt=0.04 mu=0.01 pc=1 n=80 light=2 band=3 secs=3000
g-f-r3-b1.5	python -B lm.py out/g-f-r3-b1.5.json case=disc.free V=1.5 rhob=3 dt=0.08 mu=0.01 pc=1 n=40 light=2 band=1.5 secs=3000
g-f-r0.001-b1.5	python -B lm.py out/g-f-r0.001-b1.5.json case=disc.free V=1.5 rhob=0.001 dt=0.08 mu=0.01 pc=1 n=40 light=2 band=1.5 secs=3000
