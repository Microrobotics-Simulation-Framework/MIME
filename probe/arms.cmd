K0_r0	python fit.py K0_r0.json K0:1:.01
K0_r1	python fit.py K0_r1.json K0:.7:.005
K0_t0	python third.py K0_t0.json K0:0.12:.06:.005
K0_a	python drv.py K0_a.gz K0:nk=0,k=1 K0:nk=0,k=1,Gf=1.1
K0_b	python drv.py K0_b.gz K0:nk=0,k=2
K0_d	python drv.py K0_d.gz K0:nk=0,k=1,dt=.01
K0_f	python drv.py K0_f.gz K0:nk=0,k=1,el=3
K0_n	python drv.py K0_n.gz K0:nk=0,k=1,n=2
K1_r0	python fit.py K1_r0.json K1:1:.01
K1_d	python drv.py K1_d.gz K1:nk=0,k=1,dt=.01
K1_n	python drv.py K1_n.gz K1:nk=0,k=1,n=2
K2_r0	python fit.py K2_r0.json K2:1:.01
K2_d	python drv.py K2_d.gz K2:nk=0,k=1,dt=.01
K2_n	python drv.py K2_n.gz K2:nk=0,k=1,n=2
K3_r0	python fit.py K3_r0.json K3:1:.01
K3_d	python drv.py K3_d.gz K3:nk=0,k=1,dt=.01
K3_n	python drv.py K3_n.gz K3:nk=0,k=1,n=2
K4_r0	python fit.py K4_r0.json K4:1:.01
K4_r1	python fit.py K4_r1.json K4:.7:.005
K4_t0	python third.py K4_t0.json K4:0.04284:.06:.005
K4_a	python drv.py K4_a.gz K4:nk=0,k=1 K4:nk=0,k=1,Gf=1.1
K4_b	python drv.py K4_b.gz K4:nk=0,k=2
K4_d	python drv.py K4_d.gz K4:nk=0,k=1,dt=.01
K4_f	python drv.py K4_f.gz K4:nk=0,k=1,el=3
K4_n	python drv.py K4_n.gz K4:nk=0,k=1,n=2
C0_w0	python drv.py C0_w0.gz C0:nk=0,k=2,n=4,dt=.005
C0_w1	python drv.py C0_w1.gz C0:nk=0,k=2,n=4,dt=.0025
C0_w2	python drv.py C0_w2.gz C0:nk=0,k=2,n=8,dt=.01
