s1	python -W ignore sob.py release rel_05.json say=0 cell=0.4 ; python -W ignore sob.py release rel_025.json say=0 cell=0.4 dt=0.025
s2	python -W ignore sob.py release rel_0125.json say=0 cell=0.4 dt=0.0125
s3	python -W ignore sob.py release rel_c25_05.json say=0 cell=0.25 ; python -W ignore sob.py release rel_c25_025.json say=0 cell=0.25 dt=0.025
s4	python -W ignore sob.py release rel_c5_025.json say=0 cell=0.5 dt=0.025 ; python -W ignore sob.py release rel_h1_05.json say=0 cell=0.4 h0=0.1 ; python -W ignore sob.py release rel_h015_05.json say=0 cell=0.4 h0=0.015
s5	python -W ignore sob.py release rel_e0_05.json say=0 cell=0.4 e=0 ; python -W ignore sob.py release rel_e0_025.json say=0 cell=0.4 e=0 dt=0.025 ; python -W ignore sob.py release rel_e1_05.json say=0 cell=0.4 e=1
s6	python -W ignore sob.py release rel_mu_05.json say=0 cell=0.4 mub=1 ; python -W ignore sob.py release rel_mu_025.json say=0 cell=0.4 mub=1 dt=0.025
s7	python -W ignore sob.py release rel_book_05.json say=0 cell=0.4 store=book ; python -W ignore sob.py release rel_grid_05.json say=0 cell=0.4 store=grid ; python -W ignore sob.py release rel_sums_05.json say=0 cell=0.4 sums=1 ; python -W ignore sob.py release rel_book_025.json say=0 cell=0.4 store=book dt=0.025
s8	python -W ignore sob.py dense den_05.json say=0 cell=0.4 ; python -W ignore sob.py dense den_025.json say=0 cell=0.4 dt=0.025 ; python -W ignore sob.py dense den_0125.json say=0 cell=0.4 dt=0.0125
s9	python -W ignore sob.py dense den_c25_05.json say=0 cell=0.25 ; python -W ignore sob.py dense den_c25_025.json say=0 cell=0.25 dt=0.025
s10	python -W ignore sob.py dense den_book_05.json say=0 cell=0.4 store=book ; python -W ignore sob.py dense den_grid_05.json say=0 cell=0.4 store=grid ; python -W ignore sob.py dense den_G_05.json say=0 cell=0.4 Gx=1.1 ; python -W ignore sob.py dense den_e0_05.json say=0 cell=0.4 e=0
s11	python -W ignore sob.py stiff sti_05.json say=0 cell=0.4 ; python -W ignore sob.py stiff sti_025.json say=0 cell=0.4 dt=0.025 ; python -W ignore sob.py rigid rig_05.json cell=.4 ; python -W ignore sob.py rigid rig_025.json cell=.4 dt=.025 ; python -W ignore sob.py rigid rig_f.json cell=.4 h0=.003 g=.8
