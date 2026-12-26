C0_ua	python drv.py C0_ua.gz C0:k=4,n=2,nk=0 C0:k=4,n=4,nk=0
C0_ub	python drv.py C0_ub.gz C0:k=4,n=2,nk=0,dt=.005
C0_uc	python drv.py C0_uc.gz C0:k=4,n=2,nk=0,ring=.05 C0:k=4,n=2,nk=0,ring=.4
C0_ud	python drv.py C0_ud.gz C0:k=4,n=2,nk=0,rule=0,rg=2 C0:k=8,n=2,nk=0
C3_ua	python drv.py C3_ua.gz C3:k=2,n=2,nk=0 C3:k=2,n=2,nk=0,dt=.01
C2_ua	python drv.py C2_ua.gz C2:k=2,n=2,nk=0 C2:k=2,n=2,nk=0,dt=.01
J2_ua	python drv.py J2_ua.gz J2:k=1,n=2,nk=0,dt=.01
J2_ub	python drv.py J2_ub.gz J2:k=1,nk=0,dt=.005
T0_ua	python drv.py T0_ua.gz T0:k=2,n=2,nk=0,dt=.01
S3_ua	python drv.py S3_ua.gz S3:k=1,nk=0,dt=.005
T5_ua	python drv.py T5_ua.gz T5:k=1,nk=0,dt=.005
T2_v0	python fit.py T2_v0.json T2:.5:.01
T3_v0	python fit.py T3_v0.json T3:.5:.01
C1_v0	python fit.py C1_v0.json C1:.5:.01
T2_t2	python third.py T2_t2.json T2:.02:.03:.01
T3_t0	python third.py T3_t0.json T3:.05:.08:.01 T3:.03:.04:.01
T1_t0	python third.py T1_t0.json T1:.07:.08:.01
S9_t0	python third.py S9_t0.json S9:.025:.04:.01 S9:.0167:.03:.01
T5_t0	python third.py T5_t0.json T5:.025:.04:.01 T5:.0167:.03:.005
S5_t0	python third.py S5_t0.json S5:.05:.08:.01 J3:.036:.05:.01
S1_t0	python third.py S1_t0.json S1:.1:.08:.01 S2:.07:.08:.01
