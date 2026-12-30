u1	python -W ignore sob.py release rel_a05.json say=0 cell=0.4 ; python -W ignore sob.py release rel_a025.json say=0 cell=0.4 dt=0.025
u2	python -W ignore sob.py release rel_a0125.json say=0 cell=0.4 dt=0.0125
u3	python -W ignore sob.py release rel_ah015_05.json say=0 cell=0.4 h0=0.015 ; python -W ignore sob.py release rel_ah015_025.json say=0 cell=0.4 h0=0.015 dt=0.025
u4	python -W ignore sob.py release rel_ac25_025.json say=0 cell=0.25 dt=0.025
u5	python -W ignore sob.py release rel_ac5_05.json say=0 cell=0.5 ; python -W ignore sob.py release rel_ac5_025.json say=0 cell=0.5 dt=0.025 ; python -W ignore sob.py release rel_ah1_05.json say=0 cell=0.4 h0=0.1 ; python -W ignore sob.py release rel_ah1_025.json say=0 cell=0.4 h0=0.1 dt=0.025
u6	python -W ignore sob.py release rel_ah1_0125.json say=0 cell=0.4 h0=0.1 dt=0.0125
u7	python -W ignore sob.py dense den_a05.json say=0 cell=0.4 ; python -W ignore sob.py dense den_a025.json say=0 cell=0.4 dt=0.025
u8	python -W ignore sob.py dense den_a0125.json say=0 cell=0.4 dt=0.0125
u9	python -W ignore sob.py dense den_ac25_05.json say=0 cell=0.25 ; python -W ignore sob.py dense den_ac25_025.json say=0 cell=0.25 dt=0.025
u10	python -W ignore sob.py hard har_a05.json say=0 cell=0.4 ; python -W ignore sob.py hard har_a025.json say=0 cell=0.4 dt=0.025
u11	python -W ignore sob.py softer sof_a05.json say=0 cell=0.4 ; python -W ignore sob.py softer sof_a025.json say=0 cell=0.4 dt=0.025 ; python -W ignore sob.py softer sof_ah1_05.json say=0 cell=0.4 h0=0.1
u12	python -W ignore sob.py stiff sti_a05.json say=0 cell=0.4 ; python -W ignore sob.py stiff sti_a025.json say=0 cell=0.4 dt=0.025
u13	python -W ignore sob.py release rel_abook_05.json say=0 cell=0.4 store=book ; python -W ignore sob.py release rel_agrid_05.json say=0 cell=0.4 store=grid ; python -W ignore sob.py release rel_asums_05.json say=0 cell=0.4 sums=1 ; python -W ignore sob.py release rel_ae0_05.json say=0 cell=0.4 e=0 ; python -W ignore sob.py release rel_ae1_05.json say=0 cell=0.4 e=1 ; python -W ignore sob.py release rel_aG_05.json say=0 cell=0.4 Gx=1.1 ; python -W ignore sob.py dense den_abook_05.json say=0 cell=0.4 store=book ; python -W ignore sob.py dense den_agrid_05.json say=0 cell=0.4 store=grid ; python -W ignore sob.py dense den_aG_05.json say=0 cell=0.4 Gx=1.1
