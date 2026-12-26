N3_r0	python fit.py N3_r0.json N3:1:.01
N3_r1	python fit.py N3_r1.json N3:1:.005
N3_r2	python fit.py N3_r2.json N3:1.5:.0025
N3_t	python drv.py N3_t.gz N3:k=1,nk=0,rule=3,dt=.04 N3:k=1,nk=0,rule=0,dt=.04 N3:k=1,nk=0,rule=2,dt=.04
N3_u	python drv.py N3_u.gz N3:k=1,nk=0,rule=3,dt=.02 N3:k=1,nk=0,rule=0,dt=.02 N3:k=1,nk=0,rule=2,dt=.02
N4_r0	python fit.py N4_r0.json N4:1:.01
N4_r1	python fit.py N4_r1.json N4:1:.005
N4_r2	python fit.py N4_r2.json N4:1.5:.0025
N4_t	python drv.py N4_t.gz N4:k=1,nk=0,rule=3,dt=.04 N4:k=1,nk=0,rule=0,dt=.04 N4:k=1,nk=0,rule=2,dt=.04
N4_u	python drv.py N4_u.gz N4:k=1,nk=0,rule=3,dt=.02 N4:k=1,nk=0,rule=0,dt=.02 N4:k=1,nk=0,rule=2,dt=.02
N5_r0	python fit.py N5_r0.json N5:1:.01
N5_r1	python fit.py N5_r1.json N5:1:.005
N5_r2	python fit.py N5_r2.json N5:1.5:.0025
N5_t	python drv.py N5_t.gz N5:k=1,nk=0,rule=3,dt=.04 N5:k=1,nk=0,rule=0,dt=.04 N5:k=1,nk=0,rule=2,dt=.04
N5_u	python drv.py N5_u.gz N5:k=1,nk=0,rule=3,dt=.02 N5:k=1,nk=0,rule=0,dt=.02 N5:k=1,nk=0,rule=2,dt=.02
