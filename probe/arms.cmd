b0	python -W ignore rig.py f0.json scene=rnd_r100_st rho=1000 dt=0.05 look=.785 && python -W ignore rig.py f1.json scene=rnd_r0_st rho=1000 dt=0.05  && python -W ignore rig.py f2.json scene=rnd_r0_st rho=1000 dt=0.05 look=.785
b1	python -W ignore rig.py f0.json scene=rnd_r100_tu rho=1000 dt=0.05 loff=0,0 && python -W ignore rig.py f1.json scene=rnd_r0_tu rho=1000 dt=0.05 loff=0,0 && python -W ignore rig.py f2.json scene=rnd_r0_tu rho=1000 dt=0.05
b2	python -W ignore rig.py f0.json scene=rnd_r0_tu rho=1000 dt=0.05 look=.785 && python -W ignore rig.py f1.json scene=rnd_r0_st rho=100 dt=0.05 loff=0,0 && python -W ignore rig.py f2.json scene=rnd_r100_st rho=100 dt=0.05 loff=0,0
b3	python -W ignore rig.py f0.json scene=rnd_r100_st rho=1000 dt=0.025 loff=0,0 && python -W ignore rig.py f1.json scene=rnd_r0_st rho=1000 dt=0.025 loff=0,0
b4	python -W ignore rig.py f0.json scene=rnd_r0_st rho=1000 dt=0.025  && python -W ignore rig.py f1.json scene=rnd_r0_st rho=1000 dt=0.025 look=.785
b5	python -W ignore rig.py f0.json scene=rnd_r0_tu rho=1000 dt=0.025 loff=0,0 && python -W ignore rig.py f1.json scene=rnd_r0_tu rho=1000 dt=0.025 look=.785
b6	python -W ignore rig.py f0.json scene=rnd_r0_st rho=100 dt=0.025 loff=0,0 && python -W ignore rig.py f1.json scene=rnd_r0_st rho=1000 dt=0.05 loff=0,0 trace=still
b7	python -W ignore rig.py f0.json scene=rnd_r100_st rho=1000 dt=0.0125 loff=0,0
b8	python -W ignore rig.py f0.json scene=rnd_r0_st rho=1000 dt=0.0125 loff=0,0
b9	python -W ignore rig.py f0.json scene=rnd_r0_st rho=1000 dt=0.0125 look=.785
b10	python -W ignore rig.py f0.json scene=rnd_r0_tu rho=1000 dt=0.0125 loff=0,0
b11	python -W ignore rig.py f0.json scene=rnd_r0_tu rho=1000 dt=0.0125 look=.785
